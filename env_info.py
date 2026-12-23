"""Сведения о стенде и проверка возможностей устройства.

Пример: python env_info.py --stand mac --probe
Результат: results/env_<стенд>.json
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version

PACKAGES = ["torch", "torchvision", "onnx", "onnxruntime", "onnxruntime-gpu", "onnxscript",
            "coremltools", "numpy", "pillow", "pandas", "matplotlib", "fastapi", "psutil"]


def run(cmd):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        return out.stdout.strip()
    except Exception:
        return ""


def package_versions():
    result = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            pass
    return result


def mac_info():
    info = {
        "cpu": run(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "cpu_cores": int(run(["sysctl", "-n", "hw.ncpu"]) or 0),
        "cpu_performance_cores": run(["sysctl", "-n", "hw.perflevel0.physicalcpu"]),
        "cpu_efficiency_cores": run(["sysctl", "-n", "hw.perflevel1.physicalcpu"]),
        "memory_gb": round(int(run(["sysctl", "-n", "hw.memsize"]) or 0) / 2**30, 1),
        "os": " ".join(run(["sw_vers"]).split()),
    }
    # серийный номер и UUID из system_profiler не сохраняем
    try:
        data = json.loads(run(["system_profiler", "SPHardwareDataType", "SPDisplaysDataType", "-json"]))
        hw = data.get("SPHardwareDataType", [{}])[0]
        gpu = data.get("SPDisplaysDataType", [{}])[0]
        info["model"] = hw.get("machine_name")
        info["model_id"] = hw.get("machine_model")
        info["chip"] = hw.get("chip_type")
        info["processors"] = hw.get("number_processors")
        info["gpu"] = gpu.get("sppci_model")
        info["gpu_cores"] = gpu.get("sppci_cores")
        info["metal"] = gpu.get("spdisplays_mtlgpufamilysupport")
    except Exception as e:
        info["system_profiler_error"] = str(e)
    batt = run(["pmset", "-g", "batt"])
    info["power_source"] = "AC" if "AC Power" in batt else ("battery" if "Battery Power" in batt else batt[:80])
    low_power = [line for line in run(["pmset", "-g"]).splitlines() if "lowpowermode" in line]
    info["low_power_mode"] = low_power[0].split()[-1] if low_power else "unknown"
    return info


def linux_info():
    cpu = ""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    mem_gb = 0
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    mem_gb = round(int(line.split()[1]) / 2**20, 1)
    except OSError:
        pass
    info = {"cpu": cpu, "cpu_cores": os.cpu_count(), "memory_gb": mem_gb, "os": platform.platform()}
    smi = run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,power.limit",
               "--format=csv,noheader"])
    if smi:
        info["nvidia_smi"] = smi
    return info


def torch_info():
    import torch
    info = {
        "torch": torch.__version__,
        "num_threads": torch.get_num_threads(),
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info["cuda_device"] = p.name
        info["cuda_memory_gb"] = round(p.total_memory / 2**30, 1)
        info["cuda_capability"] = "%d.%d" % (p.major, p.minor)
        info["cuda_version"] = torch.version.cuda
        info["cudnn_version"] = torch.backends.cudnn.version()
    if torch.backends.mps.is_available():
        try:
            info["mps_recommended_max_memory_gb"] = round(torch.mps.recommended_max_memory() / 2**30, 2)
        except Exception as e:
            info["mps_recommended_max_memory_gb"] = "error: %s" % e
    return info


def check(results, name, fn):
    start = time.time()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            value = fn()
        results[name] = {"status": "ok", "value": value}
        notes = [str(w.message)[:300] for w in caught]
        if notes:
            results[name]["warnings"] = notes[:3]
    except Exception as e:
        results[name] = {"status": "error", "error": ("%s: %s" % (type(e).__name__, e))[:600]}
    results[name]["sec"] = round(time.time() - start, 2)


def probe_torch(device_name):
    import torch
    from torch import nn

    dev = torch.device(device_name)
    x = torch.randn(8, 1, 64, 48, device=dev)
    y = torch.randint(0, 7, (8,), device=dev)

    def tiny():
        return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
                             nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 7)).to(dev)

    def train_step(model, dtype=None, scaler=None, channels_last=False):
        inp = x.contiguous(memory_format=torch.channels_last) if channels_last else x
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        if dtype is None:
            loss = nn.functional.cross_entropy(model(inp), y)
        else:
            with torch.autocast(device_type=dev.type, dtype=dtype):
                loss = nn.functional.cross_entropy(model(inp), y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        return round(float(loss.detach().float().cpu()), 4)

    def fp16_inference():
        with torch.no_grad():
            return round(float(tiny().half().eval()(x.half()).float().sum().cpu()), 4)

    res = {}
    check(res, "autocast_available", lambda: torch.amp.autocast_mode.is_autocast_available(dev.type))
    check(res, "fp32_train", lambda: train_step(tiny()))
    check(res, "fp16_autocast_train", lambda: train_step(tiny(), torch.float16))
    check(res, "bf16_autocast_train", lambda: train_step(tiny(), torch.bfloat16))
    check(res, "fp16_grad_scaler", lambda: train_step(tiny(), torch.float16, torch.amp.GradScaler(dev.type)))
    check(res, "channels_last_train",
          lambda: train_step(tiny().to(memory_format=torch.channels_last), channels_last=True))
    check(res, "fp16_inference", fp16_inference)
    # torch.compile проверяется в лестнице обучения (ступень T8) с ограничением времени
    return res


def probe_onnxruntime():
    import onnxruntime as ort
    return {"providers": ort.get_available_providers()}


def probe_coreml():
    import torch
    from torch import nn

    res = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        import coremltools as ct
    res["version"] = ct.__version__
    res["import_warnings"] = [str(w.message)[:300] for w in caught][:5]
    model = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                          nn.Flatten(), nn.Linear(8, 7)).eval()
    example = torch.randn(1, 1, 64, 48)

    def convert(source):
        mlmodel = ct.convert(source, inputs=[ct.TensorType(name="image", shape=example.shape)],
                             convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                             compute_units=ct.ComputeUnit.CPU_AND_GPU,
                             minimum_deployment_target=ct.target.macOS14)
        out = mlmodel.predict({"image": example.numpy()})
        return list(out.keys())

    check(res, "convert_traced", lambda: convert(torch.jit.trace(model, example)))
    check(res, "convert_exported",
          lambda: convert(torch.export.export(model, (example,)).run_decompositions({})))
    return res


def collect(stand, probe):
    info = {"stand": stand, "created": datetime.now().isoformat(timespec="seconds"),
            "platform": platform.platform(), "machine": platform.machine()}
    info["hardware"] = mac_info() if sys.platform == "darwin" else linux_info()
    info["packages"] = package_versions()
    try:
        info["torch"] = torch_info()
    except Exception as e:
        info["torch"] = {"error": str(e)}
    if probe:
        import torch
        if torch.backends.mps.is_available():
            info["probe_mps"] = probe_torch("mps")
        if torch.cuda.is_available():
            info["probe_cuda"] = probe_torch("cuda")
        info["probe_cpu"] = probe_torch("cpu")
        try:
            info["onnxruntime"] = probe_onnxruntime()
        except Exception as e:
            info["onnxruntime"] = {"error": str(e)}
        if sys.platform == "darwin":
            try:
                info["coreml"] = probe_coreml()
            except Exception as e:
                info["coreml"] = {"error": ("%s: %s" % (type(e).__name__, e))[:600]}
    return info


def main():
    parser = argparse.ArgumentParser(description="Сведения о стенде")
    parser.add_argument("--stand", required=True, help="mac, container или colab")
    parser.add_argument("--probe", action="store_true", help="проверить AMP, channels_last, ONNX Runtime, Core ML")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    info = collect(args.stand, args.probe)
    path = os.path.join(args.out, "env_%s.json" % args.stand)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    print("сохранено:", path)


if __name__ == "__main__":
    main()
