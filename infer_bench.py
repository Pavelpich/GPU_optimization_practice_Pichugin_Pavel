"""Скорость и качество распознавания для разных вариантов исполнения модели.

Каждый вариант запускается отдельным процессом, чтобы пик памяти считался отдельно.
Пример: python infer_bench.py --stand mac --checkpoint models/mac/Q2_resnet18_s0/model.pt \
            --exports exports/mac/resnet18
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

import config
import models
from train import EnergyMeter, MemoryTracker, append_timeline, classification_metrics, load_split, normalize, prepare_on_device, rss_peak_mb, sync

VARIANTS = {
    "mac": ["torch_cpu_fp32", "torch_mps_fp32", "torch_mps_fp16", "torch_mps_fp16_cl", "torch_mps_compile",
            "ort_cpu_fp32", "ort_cpu_int8", "ort_coreml_ep", "coreml_fp16_cpu_gpu", "coreml_fp16_all",
            "coreml_w8_all"],
    "mac_light": ["torch_cpu_fp32", "torch_mps_fp32", "torch_mps_fp16", "ort_cpu_fp32", "ort_cpu_int8",
                  "coreml_fp16_all"],
    "cuda": ["torch_cpu_fp32", "torch_cuda_fp32", "torch_cuda_fp16", "torch_cuda_fp16_cl", "torch_cuda_compile",
             "ort_cpu_fp32", "ort_cpu_int8", "ort_cuda_fp32", "ort_trt_fp16"],
    "cpu": ["torch_cpu_fp32", "ort_cpu_fp32", "ort_cpu_int8"],
}

FIELDS = ["stand", "model", "variant", "engine", "device", "precision", "threads", "latency_p50_ms",
          "latency_p95_ms", "throughput_b64", "cv_throughput", "accuracy", "macro_f1", "agreement_fp32",
          "model_size_mb", "rss_peak_mb", "device_mem_peak_mb", "window_start", "window_end", "images_in_window",
          "gpu_energy_j", "j_per_1000_images", "active_providers", "status", "error"]


def file_size_mb(path):
    if os.path.isdir(path):
        return round(sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs) / 2**20, 2)
    return round(os.path.getsize(path) / 2**20, 2) if os.path.exists(path) else None


def to_input(x_u8):
    return normalize(torch.from_numpy(np.asarray(x_u8)).float().unsqueeze(1) / 255.0).numpy()


def pad_to(x_u8, size):
    if len(x_u8) == size:
        return x_u8
    pad = np.repeat(x_u8[-1:], size - len(x_u8), axis=0)
    return np.concatenate([x_u8, pad])


# ---------- исполнители: функция «пакет uint8 -> логиты numpy» ----------

def torch_runner(variant, checkpoint, exports, name):
    parts = variant.split("_")
    device = torch.device(parts[1])
    model, _ = models.load_model(checkpoint, "cpu")
    info = {"engine": "PyTorch eager", "device": device.type, "precision": "FP32"}
    half = "fp16" in parts
    channels_last = "cl" in parts
    if half:
        model = model.half()
        info["precision"] = "FP16"
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
        info["engine"] = "PyTorch eager, channels_last"
    model = model.to(device).eval()
    run_model = model
    if "compile" in parts:
        run_model = torch.compile(model)
        info["engine"] = "PyTorch torch.compile"
    info["model_size_mb"] = file_size_mb(os.path.join(exports, "%s_%s.pt" % (name, "fp16" if half else "fp32")))

    @torch.no_grad()
    def run(x_u8):
        x = prepare_on_device(torch.from_numpy(np.asarray(x_u8)), device, False)
        if half:
            x = x.half()
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        out = run_model(x).float().cpu().numpy()
        return out

    return run, info, device


def ort_runner(variant, exports, name, threads):
    import onnxruntime as ort
    options = ort.SessionOptions()
    if threads:
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
    info = {"engine": "ONNX Runtime", "device": "cpu", "precision": "FP32"}
    if variant == "ort_cpu_int8":
        path = os.path.join(exports, "%s_int8.onnx" % name)
        providers = ["CPUExecutionProvider"]
        info["precision"] = "INT8"
    elif variant == "ort_cpu_fp32":
        path = os.path.join(exports, "%s_fp32.onnx" % name)
        providers = ["CPUExecutionProvider"]
    elif variant == "ort_cuda_fp32":
        path = os.path.join(exports, "%s_fp32.onnx" % name)
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        info["device"] = "cuda"
    elif variant == "ort_coreml_ep":
        path = None
        providers = [("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}),
                     "CPUExecutionProvider"]
        info.update(engine="ONNX Runtime, CoreML EP", device="coreml (ALL)")
    elif variant == "ort_trt_fp16":
        path = None
        cache = os.path.join(exports, "trt_cache")
        os.makedirs(cache, exist_ok=True)
        providers = [("TensorrtExecutionProvider", {"trt_fp16_enable": True, "trt_engine_cache_enable": True,
                                                    "trt_engine_cache_path": cache}),
                     "CUDAExecutionProvider", "CPUExecutionProvider"]
        info.update(engine="ONNX Runtime, TensorRT EP", device="cuda", precision="FP16")
    else:
        raise ValueError(variant)
    available = ort.get_available_providers()
    first = providers[0] if isinstance(providers[0], str) else providers[0][0]
    if first not in available:
        raise RuntimeError("провайдер %s недоступен, есть: %s" % (first, ", ".join(available)))
    if path:
        session = ort.InferenceSession(path, options, providers=providers)
        info["model_size_mb"] = file_size_mb(path)
        info["active_providers"] = session.get_providers()

        def run(x_u8):
            return session.run(None, {"image": to_input(x_u8)})[0]
        return run, info

    # для CoreML EP и TensorRT EP отдельные модели с фиксированным пакетом 1 и 64
    sessions = {b: ort.InferenceSession(os.path.join(exports, "%s_fp32_b%d.onnx" % (name, b)), options,
                                        providers=providers) for b in (1, 64)}
    info["model_size_mb"] = file_size_mb(os.path.join(exports, "%s_fp32_b64.onnx" % name))
    info["active_providers"] = sessions[64].get_providers()

    def run(x_u8):
        n = len(x_u8)
        size = 1 if n == 1 else 64
        out = sessions[size].run(None, {"image": to_input(pad_to(x_u8, size))})[0]
        return out[:n]
    return run, info


def coreml_runner(variant, exports, name):
    import coremltools as ct
    units = ct.ComputeUnit.CPU_AND_GPU if variant.endswith("cpu_gpu") else ct.ComputeUnit.ALL
    kind = "w8" if "w8" in variant else "fp16"
    path = os.path.join(exports, "%s_%s.mlpackage" % (name, kind))
    model = ct.models.MLModel(path, compute_units=units)
    device = "CPU и GPU" if units == ct.ComputeUnit.CPU_AND_GPU else "ALL (разрешён нейронный процессор)"
    info = {"engine": "Core ML", "device": device, "precision": "FP16" if kind == "fp16" else "FP16, веса INT8",
            "model_size_mb": file_size_mb(path)}

    def run(x_u8):
        n = len(x_u8)
        size = 1 if n == 1 else 64
        out = model.predict({"image": to_input(pad_to(x_u8, size))})["logits"]
        return np.asarray(out)[:n]
    return run, info


# ---------- замер одного варианта ----------

def measure(args):
    torch.manual_seed(0)
    if args.threads:
        torch.set_num_threads(args.threads)
    name = models.load_model(args.checkpoint)[1]["model"]
    x_test, y_test = load_split("test", args.data_dir)
    x_test, y_test = x_test.numpy(), y_test.numpy()
    device = torch.device("cpu")
    if args.run_variant.startswith("torch_"):
        run, info, device = torch_runner(args.run_variant, args.checkpoint, args.exports, name)
    elif args.run_variant.startswith("ort_"):
        run, info = ort_runner(args.run_variant, args.exports, name, args.threads)
    else:
        run, info = coreml_runner(args.run_variant, args.exports, name)
    memory = MemoryTracker(device)

    def timed(batch):
        t = time.perf_counter()
        out = run(batch)
        sync(device)
        memory.poll()
        return out, time.perf_counter() - t

    # задержка на пакете 1
    for i in range(args.warmup):
        timed(x_test[i:i + 1])
    lat = []
    for i in range(args.iters):
        j = i % len(x_test)
        lat.append(timed(x_test[j:j + 1])[1] * 1000)
    # пропускная способность на пакете 64: три окна не короче --window секунд
    for i in range(3):
        timed(x_test[i * 64:(i + 1) * 64])
    windows, images_total, pos = [], 0, 0
    on_nvidia = "cuda" in args.run_variant or "trt" in args.run_variant
    energy = EnergyMeter(torch.device("cuda") if on_nvidia else device)
    energy_start = energy.read()
    start = time.time()
    for _ in range(3):
        images, elapsed = 0, 0.0
        while elapsed < args.window or images < 5 * 64:
            batch = x_test[pos:pos + 64]
            if len(batch) < 64:
                pos = 0
                batch = x_test[:64]
            pos += 64
            elapsed += timed(batch)[1]
            images += 64
        windows.append(images / elapsed)
        images_total += images
    end = time.time()
    energy_end = energy.read()
    # качество на всей тестовой выборке
    logits = np.concatenate([run(x_test[i:i + 64]) for i in range(0, len(x_test), 64)])
    pred = logits.argmax(1)
    metrics = classification_metrics(y_test, pred)
    result = {"status": "ok", "model": name, "variant": args.run_variant, "threads": args.threads or "по умолчанию",
              "latency_p50_ms": round(float(np.percentile(lat, 50)), 3),
              "latency_p95_ms": round(float(np.percentile(lat, 95)), 3),
              "throughput_b64": round(float(np.median(windows)), 1),
              "cv_throughput": round(float(np.std(windows) / np.mean(windows)), 4),
              "accuracy": round(metrics["accuracy"], 4), "macro_f1": round(metrics["macro_f1"], 4),
              "rss_peak_mb": rss_peak_mb(), "window_start": start, "window_end": end, "images_in_window": images_total}
    result.update(info)
    result.update(memory.result())
    if energy_start is not None and energy_end is not None:
        result["gpu_energy_j"] = round(energy_end - energy_start, 2)
        result["j_per_1000_images"] = round((energy_end - energy_start) / images_total * 1000, 3)
    if args.reference and os.path.exists(args.reference):
        ref = np.load(args.reference)
        result["agreement_fp32"] = round(float((ref == pred).mean()), 4)
    if args.save_pred:
        np.save(args.save_pred, pred)
        result["agreement_fp32"] = 1.0
    return result


def run_all(args):
    variants = args.variants.split(",") if args.variants else VARIANTS[args.platform]
    name = models.load_model(args.checkpoint)[1]["model"]
    os.makedirs(args.logs, exist_ok=True)
    reference = os.path.join(args.logs, "ref_pred_%s_%s.npy" % (args.stand, name))
    out_path = os.path.join(args.results, "infer_%s.csv" % args.stand)
    timeline = os.path.join(args.results, "timeline_%s.csv" % args.stand)
    order = list(variants)
    if args.reverse:
        order = order[::-1]
    for i, variant in enumerate(order):
        if i and args.pause:
            time.sleep(args.pause)
        json_path = os.path.join(args.logs, "%s_%s_%s.json" % (args.stand, name, variant))
        cmd = [sys.executable, "infer_bench.py", "--run-variant", variant, "--checkpoint", args.checkpoint,
               "--exports", args.exports, "--json", json_path, "--data-dir", args.data_dir,
               "--iters", str(args.iters), "--warmup", str(args.warmup), "--window", str(args.window)]
        if args.threads:
            cmd += ["--threads", str(args.threads)]
        if variant == "torch_cpu_fp32" and not os.path.exists(reference):
            cmd += ["--save-pred", reference]
        else:
            cmd += ["--reference", reference]
        print("[%s] %s %s" % (time.strftime("%H:%M:%S"), name, variant), flush=True)
        log_path = os.path.join(args.logs, "%s_%s_%s.log" % (args.stand, name, variant))
        if os.path.exists(json_path):
            os.remove(json_path)
        try:
            with open(log_path, "w") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
            with open(json_path, encoding="utf-8") as f:
                result = json.load(f)
        except Exception as e:
            tail = ""
            if os.path.exists(log_path):
                with open(log_path, errors="replace") as f:
                    tail = f.read()[-500:]
            result = {"status": "error", "error": ("%s: %s %s" % (type(e).__name__, e, tail))[:800]}
        result.setdefault("model", name)
        result.setdefault("variant", variant)
        result["stand"] = args.stand
        if result.get("status") == "ok":
            print("    p50 %.2f мс, %.0f изобр./с, точность %.4f" % (result["latency_p50_ms"], result["throughput_b64"],
                                                                   result["accuracy"]), flush=True)
            append_timeline(timeline, args.stand, "infer", "%s_%s%s" % (name, variant, "_rev" if args.reverse else ""),
                            result["window_start"], result["window_end"], result["images_in_window"])
        else:
            print("    статус %s: %s" % (result.get("status"), str(result.get("error", ""))[:200]), flush=True)
        result["pass"] = "B" if args.reverse else "A"
        new = not os.path.exists(out_path)
        with open(out_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS + ["pass"], extrasaction="ignore")
            if new:
                writer.writeheader()
            writer.writerow(result)


def main():
    p = argparse.ArgumentParser(description="Замер распознавания")
    p.add_argument("--stand", default="mac")
    p.add_argument("--platform", choices=list(VARIANTS), default="mac")
    p.add_argument("--variants", default=None, help="варианты через запятую")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--exports", required=True)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--window", type=float, default=4.0, help="минимальная длина окна замера на пакете 64, с")
    p.add_argument("--pause", type=int, default=60)
    p.add_argument("--reverse", action="store_true", help="обратный порядок вариантов (второй проход)")
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--data-dir", default=config.DATA_DIR)
    p.add_argument("--results", default=config.RESULTS_DIR)
    p.add_argument("--logs", default="logs/infer")
    p.add_argument("--run-variant", default=None, help=argparse.SUPPRESS)
    p.add_argument("--json", default=None, help=argparse.SUPPRESS)
    p.add_argument("--reference", default=None, help=argparse.SUPPRESS)
    p.add_argument("--save-pred", default=None, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.run_variant:
        try:
            result = measure(args)
        except Exception as e:
            result = {"status": "error", "error": ("%s: %s" % (type(e).__name__, e))[:800]}
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        run_all(args)


if __name__ == "__main__":
    main()
