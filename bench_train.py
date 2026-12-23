"""Лестница оптимизаций обучения (ступени T0-T9) и замер скорости.

Каждая конфигурация запускается отдельным процессом train.py. Проход A идёт по ступеням
по порядку и решает, принимается ли ступень; проход B повторяет те же конфигурации в обратном
порядке; в конце повторно замеряются исходная (T1) и лучшая конфигурации, чтобы оценить дрейф.

Пример: python bench_train.py --stand mac --gpu mps --pause 60
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np

import config
import train

BASE = {"model": "resnet18", "data": "onthefly", "workers": 0, "batch": 64, "amp": "off",
        "channels_last": False, "compile": False, "sync_every_step": True, "data_on_device": False,
        "cudnn_benchmark": False}

RUN_FIELDS = ["stand", "pass", "step", "variant", "device", "model", "data", "workers", "batch", "amp",
              "channels_last", "compile", "sync_every_step", "data_on_device", "cudnn_benchmark",
              "images_per_sec", "ms_per_step", "data_wait_share", "device_mem_peak_mb",
              "device_mem_reserved_mb", "rss_peak_mb", "skipped_steps", "nonfinite_loss", "lr", "scaler",
              "steps", "window_ips", "window_start", "window_end", "gpu_energy_j", "j_per_1000_images",
              "status", "error", "started"]


def flags_for(cfg):
    flags = ["--model", cfg["model"], "--data", cfg["data"], "--workers", str(cfg["workers"]),
             "--batch", str(cfg["batch"]), "--amp", cfg["amp"], "--device", cfg["device"]]
    for key in ["channels_last", "compile", "sync_every_step", "data_on_device", "cudnn_benchmark"]:
        if cfg.get(key):
            flags.append("--" + key.replace("_", "-"))
    return flags


def run_config(cfg, args, label):
    out = os.path.join(args.tmp, "%s.json" % label)
    if os.path.exists(out):
        os.remove(out)
    steps, warmup = (args.cpu_steps, args.cpu_warmup) if cfg["device"] == "cpu" else (args.steps, args.warmup)
    cmd = [sys.executable, "train.py", "--steps", str(steps), "--warmup", str(warmup),
           "--bench-out", out] + flags_for(cfg)
    if args.per_class:
        cmd += ["--per-class", str(args.per_class)]
    if cfg["device"] == "cpu" and args.cpu_threads:
        cmd += ["--threads", str(args.cpu_threads)]
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    print("[%s] %s: %s" % (started, label, " ".join(cmd[2:])), flush=True)
    log_path = os.path.join(args.logs, "%s.log" % label)
    code = None
    try:
        with open(log_path, "w") as log:
            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout).returncode
        with open(out, encoding="utf-8") as f:
            result = json.load(f)
    except subprocess.TimeoutExpired:
        result = {"status": "timeout", "error": "дольше %d с" % args.timeout}
    except Exception:
        tail = ""
        if os.path.exists(log_path):
            with open(log_path, errors="replace") as f:
                tail = " ".join(f.read()[-400:].split())
        reason = "процесс завершён системой, вероятно нехватка памяти" if code in (-9, 137) else "процесс завершился с кодом %s" % code
        result = {"status": "error", "error": ("%s; конец журнала: %s" % (reason, tail))[:800]}
    result["started"] = started
    if result.get("status") == "ok":
        print("    %.1f изобр./с, ожидание данных %.0f %%" % (result["images_per_sec"],
                                                              100 * result["data_wait_share"]), flush=True)
    else:
        print("    статус %s: %s" % (result.get("status"), result.get("error", "")[:200]), flush=True)
    return result


def append_run(path, stand, pass_name, step, variant, cfg, result):
    row = {"stand": stand, "pass": pass_name, "step": step, "variant": variant}
    row.update({k: cfg.get(k) for k in BASE})
    row["device"] = cfg["device"]
    for key in RUN_FIELDS:
        if key in result and key not in ("stand", "pass", "step", "variant"):
            row[key] = result[key]
    if "windows" in result:
        row["window_ips"] = ";".join("%.2f" % w["images_per_sec"] for w in result["windows"])
    row["status"] = result.get("status")
    row["error"] = result.get("error", "")
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RUN_FIELDS, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow(row)


def append_timeline(path, stand, label, result):
    if result.get("status") != "ok":
        return
    images = sum(w["images"] for w in result["windows"])
    train.append_timeline(path, stand, "train", label, result["window_start"], result["window_end"], images)


def ladder(gpu):
    """Список ступеней: (ступень, [(вариант, изменение конфигурации)])."""
    steps = [
        ("T0", [("cpu", {"device": "cpu"})]),
        ("T1", [("gpu_naive", {})]),
        ("T2", [("workers=2", {"workers": 2}), ("workers=4", {"workers": 4}), ("workers=8", {"workers": 8})]),
        ("T3", [("memory", {"data": "memory", "workers": 0}),
                ("memory_on_device", {"data": "memory", "workers": 0, "data_on_device": True})]),
        ("T4", [("no_sync", {"sync_every_step": False})]),
        ("T5", [("amp_fp16", {"amp": "fp16"}), ("amp_bf16", {"amp": "bf16"})]),
        ("T6", [("channels_last", {"channels_last": True, "cudnn_benchmark": gpu == "cuda"})]),
        ("T7", [("batch=128", {"batch": 128}), ("batch=256", {"batch": 256})]),
        ("T8", [("compile", {"compile": True})]),
        ("T9", [("mobilenet_v3_small", {"model": "mobilenet_v3_small"}),
                ("efficientnet_b0", {"model": "efficientnet_b0"})]),
    ]
    return steps


def summarize(runs_path, out_path, decisions):
    with open(runs_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        if r["pass"] == "drift":
            continue
        groups.setdefault((r["step"], r["variant"]), []).append(r)
    t1 = None
    summary = []
    for (step, variant), items in groups.items():
        ok = [r for r in items if r["status"] == "ok"]
        windows = [float(v) for r in ok for v in r["window_ips"].split(";") if v]
        row = dict(items[0])
        for key in ["pass", "window_ips", "window_start", "window_end", "started", "error"]:
            row.pop(key, None)
        row["runs_ok"] = len(ok)
        row["runs_total"] = len(items)
        row["status"] = "ok" if ok else items[-1]["status"]
        row["error"] = "" if ok else items[-1]["error"]
        if windows:
            row["images_per_sec"] = round(float(np.median(windows)), 2)
            row["cv_windows"] = round(float(np.std(windows) / np.mean(windows)), 4)
            run_medians = [float(r["images_per_sec"]) for r in ok]
            row["cv_runs"] = round(float(np.std(run_medians) / np.mean(run_medians)), 4) if len(ok) > 1 else ""
            for key in ["ms_per_step", "data_wait_share", "device_mem_peak_mb", "device_mem_reserved_mb", "rss_peak_mb",
                        "j_per_1000_images"]:
                vals = [float(r[key]) for r in ok if r.get(key) not in ("", None, "None")]
                row[key] = round(float(np.median(vals)), 4) if vals else ""
        row["kept"] = decisions.get((step, variant), "")
        if step == "T1" and windows:
            t1 = row["images_per_sec"]
        summary.append(row)
    t0 = next((r["images_per_sec"] for r in summary if r["step"] == "T0" and r["status"] == "ok"), None)
    for row in summary:
        if row["status"] == "ok":
            row["speedup_vs_t1"] = round(row["images_per_sec"] / t1, 3) if t1 else ""
            row["speedup_vs_t0"] = round(row["images_per_sec"] / float(t0), 3) if t0 else ""
    order = {s: i for i, (s, _) in enumerate(ladder("mps"))}
    summary.sort(key=lambda r: (order.get(r["step"], 99), r["variant"]))
    fields = ["stand", "step", "variant", "device", "model", "data", "workers", "batch", "amp", "channels_last",
              "compile", "sync_every_step", "data_on_device", "cudnn_benchmark", "images_per_sec", "speedup_vs_t1",
              "speedup_vs_t0", "ms_per_step", "data_wait_share", "device_mem_peak_mb", "device_mem_reserved_mb",
              "rss_peak_mb", "j_per_1000_images", "cv_windows", "cv_runs", "runs_ok", "runs_total", "kept",
              "status", "error"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary)
    print("сводка:", out_path)


def main():
    p = argparse.ArgumentParser(description="Лестница оптимизаций обучения")
    p.add_argument("--stand", required=True)
    p.add_argument("--gpu", choices=["mps", "cuda", "cpu", "none"], required=True,
                   help="устройство ступеней T1-T9; cpu - только для проверки логики")
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--warmup", type=int, default=25)
    p.add_argument("--cpu-steps", type=int, default=30)
    p.add_argument("--cpu-warmup", type=int, default=5)
    p.add_argument("--cpu-threads", type=int, default=None)
    p.add_argument("--pause", type=int, default=60, help="пауза между конфигурациями, с")
    p.add_argument("--min-gain", type=float, default=0.02, help="ступень принимается, если быстрее на эту долю")
    p.add_argument("--per-class", type=int, default=None)
    p.add_argument("--timeout", type=int, default=1200)
    p.add_argument("--passes", default="AB", help="AB - два прохода, A - только прямой")
    p.add_argument("--only", default=None, help="ступени через запятую (для отладки)")
    p.add_argument("--base-model", default="resnet18", help="модель ступеней T0-T8 (другая - только для отладки)")
    p.add_argument("--results", default=config.RESULTS_DIR)
    p.add_argument("--logs", default="logs/train_ladder")
    args = p.parse_args()
    args.tmp = os.path.join(args.logs, "json")
    os.makedirs(args.tmp, exist_ok=True)
    os.makedirs(args.results, exist_ok=True)
    runs_path = os.path.join(args.results, "train_ladder_runs_%s.csv" % args.stand)
    timeline = os.path.join(args.results, "timeline_%s.csv" % args.stand)
    decisions_path = os.path.join(args.results, "train_ladder_decisions_%s.json" % args.stand)

    gpu = args.gpu
    steps = ladder(gpu)
    if gpu == "none":
        steps = [s for s in steps if s[0] == "T0"]
    if args.only:
        wanted = args.only.split(",")
        steps = [s for s in steps if s[0] in wanted]

    base = dict(BASE, model=args.base_model)
    best = dict(base, device=gpu if gpu != "none" else "cpu")
    best_ips = 0.0
    executed = []
    decisions = {}
    first = True
    for step, variants in steps:
        step_best = None
        for variant, change in variants:
            if not first and args.pause:
                time.sleep(args.pause)
            first = False
            cfg = dict(base, device="cpu") if step == "T0" else dict(best, **change)
            label = "A_%s_%s" % (step, variant.replace("=", ""))
            result = run_config(cfg, args, label)
            append_run(runs_path, args.stand, "A", step, variant, cfg, result)
            append_timeline(timeline, args.stand, label, result)
            executed.append((step, variant, cfg))
            ips = result.get("images_per_sec", 0.0) if result.get("status") == "ok" else 0.0
            if step in ("T0", "T9"):
                decisions[(step, variant)] = "справочно"
                continue
            if step_best is None or ips > step_best[0]:
                step_best = (ips, variant, cfg)
        if step in ("T0", "T9") or step_best is None:
            continue
        ips, variant, cfg = step_best
        if step == "T1" or ips > best_ips * (1 + args.min_gain):
            best, best_ips = cfg, ips
            decisions[(step, variant)] = "принята"
        else:
            decisions[(step, variant)] = "не принята"
        for v, _ in [x for x in variants if x[0] != variant]:
            decisions[(step, v)] = "не принята"

    with open(decisions_path, "w", encoding="utf-8") as f:
        json.dump({"best": best, "best_images_per_sec": best_ips,
                   "decisions": {"%s|%s" % k: v for k, v in decisions.items()}}, f, ensure_ascii=False, indent=2)

    if "B" in args.passes:
        for step, variant, cfg in reversed(executed):
            time.sleep(args.pause)
            label = "B_%s_%s" % (step, variant.replace("=", ""))
            result = run_config(cfg, args, label)
            append_run(runs_path, args.stand, "B", step, variant, cfg, result)
            append_timeline(timeline, args.stand, label, result)
        # повторный замер исходной и лучшей конфигураций для оценки дрейфа
        for step, variant, cfg in executed:
            if (step == "T1") or (cfg == best and step != "T9"):
                time.sleep(args.pause)
                label = "drift_%s_%s" % (step, variant.replace("=", ""))
                result = run_config(cfg, args, label)
                append_run(runs_path, args.stand, "drift", step, variant, cfg, result)
                append_timeline(timeline, args.stand, label, result)
    summarize(runs_path, os.path.join(args.results, "train_ladder_%s.csv" % args.stand), decisions)


if __name__ == "__main__":
    main()
