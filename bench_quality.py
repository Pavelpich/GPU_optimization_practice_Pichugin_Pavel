"""Качество после оптимизаций обучения: полное обучение одинаковой длины (Q1-Q6).

Q1 - исходная настройка (FP32, пакет 64, eager), Q2 - лучшая настройка из лестницы обучения,
Q3, Q4 - лёгкие сети с лучшими настройками, Q5 - разрешение 0,75 от рабочего,
Q6 - смешанная точность, если в Q2 её нет, но на устройстве она работает.

Пример: python bench_quality.py --stand mac --device mps --epochs 10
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

FIELDS = ["stand", "run", "model", "seed", "device", "epochs", "batch", "amp", "channels_last", "compile",
          "data_on_device", "sync_every_step", "input_scale", "accuracy", "macro_f1"] + \
         ["recall_%s" % c for c in config.CLASSES] + \
         ["acc_defects_s025_040", "acc_defects_s040_055", "acc_defects_s055_070", "acc_defects_s070_100",
          "train_seconds", "mean_images_per_sec", "device_mem_peak_mb", "rss_peak_mb", "skipped_steps",
          "nonfinite_loss", "params", "model_dir", "status", "error"]


def best_config(stand, results):
    """Лучшая настройка ResNet-18 из лестницы обучения.

    Берётся по проходу B: он идёт после прохода A, и все конфигурации в нём замеряются в одинаковом
    тепловом режиме. Проход A начинается с холодного устройства, и на ноутбуке без вентилятора первые
    ступени получают преимущество. Если прохода B нет, используется решение прохода A.
    """
    with open(os.path.join(results, "train_ladder_decisions_%s.json" % stand), encoding="utf-8") as f:
        info = json.load(f)
    runs_path = os.path.join(results, "train_ladder_runs_%s.csv" % stand)
    if os.path.exists(runs_path):
        with open(runs_path, encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["pass"] == "B" and r["status"] == "ok"
                    and r["model"] == "resnet18" and r["step"] not in ("T0", "T9")]
        if rows:
            r = max(rows, key=lambda r: float(r["images_per_sec"]))
            flag = lambda key: r[key] == "True"
            best = {"model": "resnet18", "data": r["data"], "workers": int(r["workers"]), "batch": int(r["batch"]),
                    "amp": r["amp"], "channels_last": flag("channels_last"), "compile": flag("compile"),
                    "sync_every_step": flag("sync_every_step"), "data_on_device": flag("data_on_device"),
                    "cudnn_benchmark": flag("cudnn_benchmark"), "device": r["device"]}
            info["best_rule"] = "проход B: %s %s, %.1f изобр./с" % (r["step"], r["variant"], float(r["images_per_sec"]))
            return best, info
    info["best_rule"] = "проход A"
    return info["best"], info


def amp_that_works(stand, results):
    path = os.path.join(results, "train_ladder_%s.csv" % stand)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["step"] == "T5" and r["status"] == "ok"]
    if not rows:
        return None
    rows.sort(key=lambda r: -float(r["images_per_sec"]))
    return rows[0]["amp"]


def plan_runs(best, epochs, with_q5, amp_alt):
    tuned = {"amp": best["amp"], "channels_last": best["channels_last"], "compile": best["compile"],
             "batch": best["batch"], "data_on_device": best["data_on_device"], "sync_every_step": False}
    base = {"amp": "off", "channels_last": False, "compile": False, "batch": 64, "data_on_device": False,
            "sync_every_step": True}
    runs = []
    for seed in (0, 1):
        runs.append(("Q1", "resnet18", seed, dict(base)))
        runs.append(("Q2", "resnet18", seed, dict(tuned)))
    runs.append(("Q3", "mobilenet_v3_small", 0, dict(tuned)))
    runs.append(("Q4", "efficientnet_b0", 0, dict(tuned)))
    if with_q5:
        runs.append(("Q5", "resnet18", 0, dict(tuned, input_scale=0.75)))
    if tuned["amp"] == "off" and amp_alt:
        runs.append(("Q6", "resnet18", 0, dict(tuned, amp=amp_alt)))
    return runs


def strength_accuracy(model_dir, data_dir):
    logits = np.load(os.path.join(model_dir, "test_logits.npy"))
    pred = logits.argmax(1)
    y = np.load(os.path.join(data_dir, "test_y.npy"))
    strength = []
    with open(os.path.join(data_dir, "test_meta.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            strength.append(float(row["strength"]))
    strength = np.array(strength)
    result = {}
    bins = [("acc_defects_s025_040", 0.25, 0.40), ("acc_defects_s040_055", 0.40, 0.55),
            ("acc_defects_s055_070", 0.55, 0.70), ("acc_defects_s070_100", 0.70, 1.01)]
    for name, lo, hi in bins:
        mask = (y > 0) & (strength >= lo) & (strength < hi)
        result[name] = round(float((pred[mask] == y[mask]).mean()), 4) if mask.any() else ""
    return result


def main():
    p = argparse.ArgumentParser(description="Качество после оптимизаций обучения")
    p.add_argument("--stand", required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--pause", type=int, default=60)
    p.add_argument("--no-q5", action="store_true")
    p.add_argument("--only", default=None, help="запуски через запятую, например Q1,Q2")
    p.add_argument("--per-class", type=int, default=None)
    p.add_argument("--data-dir", default=config.DATA_DIR)
    p.add_argument("--results", default=config.RESULTS_DIR)
    p.add_argument("--models", default=config.MODELS_DIR)
    p.add_argument("--logs", default="logs/quality")
    p.add_argument("--timeout", type=int, default=5400)
    args = p.parse_args()
    os.makedirs(args.logs, exist_ok=True)
    best, info = best_config(args.stand, args.results)
    runs = plan_runs(best, args.epochs, not args.no_q5, amp_that_works(args.stand, args.results))
    if args.only:
        wanted = args.only.split(",")
        runs = [r for r in runs if r[0] in wanted]
    out_path = os.path.join(args.results, "quality_%s.csv" % args.stand)
    timeline = os.path.join(args.results, "timeline_%s.csv" % args.stand)
    print("лучшая настройка из лестницы (%s): %s" % (info.get("best_rule"), best))
    plan_name = "quality_plan_%s.json" % args.stand if not args.only else "quality_plan_%s_%s.json" % (
        args.stand, args.only.replace(",", "_"))
    with open(os.path.join(args.results, plan_name), "w", encoding="utf-8") as f:
        json.dump({"best": best, "rule": info.get("best_rule"), "runs": runs}, f, ensure_ascii=False, indent=2)
    for i, (run, model, seed, cfg) in enumerate(runs):
        if i:
            time.sleep(args.pause)
        name = "%s_%s_s%d" % (run, model, seed)
        model_dir = os.path.join(args.models, args.stand, name)
        cmd = [sys.executable, "train.py", "--device", args.device, "--data", "memory", "--model", model,
               "--epochs", str(args.epochs), "--seed", str(seed), "--batch", str(cfg["batch"]),
               "--amp", cfg["amp"], "--out", model_dir, "--data-dir", args.data_dir,
               "--input-scale", str(cfg.get("input_scale", 1.0))]
        for key in ["channels_last", "compile", "data_on_device", "sync_every_step"]:
            if cfg.get(key):
                cmd.append("--" + key.replace("_", "-"))
        if model == "efficientnet_b0":
            # на MPS проверка EfficientNet-B0 пакетом 256 идёт в десятки раз медленнее обучения
            cmd += ["--eval-batch", "64"]
        if args.per_class:
            cmd += ["--per-class", str(args.per_class)]
        print("[%s] %s: %s" % (time.strftime("%H:%M:%S"), name, " ".join(cmd[2:])), flush=True)
        row = {"stand": args.stand, "run": run, "model": model, "seed": seed, "device": args.device,
               "epochs": args.epochs, "input_scale": cfg.get("input_scale", 1.0), "model_dir": model_dir}
        row.update({k: cfg[k] for k in ["batch", "amp", "channels_last", "compile", "data_on_device", "sync_every_step"]})
        start = time.time()
        try:
            with open(os.path.join(args.logs, name + ".log"), "w") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout, check=True)
            with open(os.path.join(model_dir, "metrics.json"), encoding="utf-8") as f:
                metrics = json.load(f)
            test = metrics["test"]
            row.update({"accuracy": round(test["accuracy"], 4), "macro_f1": round(test["macro_f1"], 4),
                        "train_seconds": metrics["train_seconds"], "device_mem_peak_mb": metrics.get("device_mem_peak_mb"),
                        "rss_peak_mb": metrics.get("rss_peak_mb"), "skipped_steps": metrics.get("skipped_steps"),
                        "nonfinite_loss": metrics.get("nonfinite_loss"), "params": metrics.get("params"),
                        "status": "ok"})
            for c in config.CLASSES:
                row["recall_%s" % c] = round(test["recall"][c], 4)
            with open(os.path.join(model_dir, "train_log.csv"), encoding="utf-8") as f:
                speeds = [float(r["images_per_sec"]) for r in csv.DictReader(f)]
            row["mean_images_per_sec"] = round(float(np.mean(speeds)), 1)
            row.update(strength_accuracy(model_dir, args.data_dir))
            n_train = config.NUM_CLASSES * (args.per_class or config.SPLIT_SIZES["train"])
            images = args.epochs * (n_train // cfg["batch"]) * cfg["batch"]
            train.append_timeline(timeline, args.stand, "quality", name, start, time.time(), images)
            print("    точность %.4f, macro-F1 %.4f, %.0f с" % (row["accuracy"], row["macro_f1"], row["train_seconds"]), flush=True)
        except Exception as e:
            row["status"] = "error"
            row["error"] = ("%s: %s" % (type(e).__name__, e))[:500]
            print("    ошибка:", row["error"], flush=True)
        new = not os.path.exists(out_path)
        with open(out_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            if new:
                writer.writeheader()
            writer.writerow(row)



def select_models(stand, results=config.RESULTS_DIR):
    """Лучшая resnet18 и лучшая лёгкая сеть по macro-F1 (запуски на рабочем разрешении)."""
    path = os.path.join(results, "quality_%s.csv" % stand)
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "ok" and float(r["input_scale"]) == 1.0]
    resnet = [r for r in rows if r["model"] == "resnet18"]
    light = [r for r in rows if r["model"] != "resnet18"]
    best_resnet = max(resnet, key=lambda r: float(r["macro_f1"])) if resnet else None
    best_light = max(light, key=lambda r: float(r["macro_f1"])) if light else None
    return best_resnet, best_light


if __name__ == "__main__":
    main()
