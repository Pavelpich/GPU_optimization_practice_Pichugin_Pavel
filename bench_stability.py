"""Стабильность работы: длительная нагрузка, рост памяти, наибольший пакет, смешанная точность,
разброс замеров и повторяемость генератора.

Пример: python bench_stability.py --stand mac --device mps --minutes 10
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np
import psutil
import torch

import config
import generate
import models
import train
from bench_quality import best_config, select_models

FIELDS = ["stand", "test", "config", "metric", "value", "unit", "status", "note"]


class Report:
    def __init__(self, path, stand):
        self.path, self.stand = path, stand

    def add(self, test, cfg, metric, value, unit="", status="ok", note=""):
        new = not os.path.exists(self.path)
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(FIELDS)
            writer.writerow([self.stand, test, cfg, metric, value, unit, status, note])
        print("%-14s %-28s %-26s %s %s %s" % (test, cfg, metric, value, unit, note), flush=True)


def best_train_config(stand, results):
    return best_config(stand, results)[0]


def train_args(cfg, device, extra=()):
    flags = ["--device", device, "--data", "memory", "--model", "resnet18", "--batch", str(cfg["batch"]),
             "--amp", cfg["amp"], "--steps", "1"]
    for key in ["channels_last", "compile", "data_on_device"]:
        if cfg.get(key):
            flags.append("--" + key.replace("_", "-"))
    return train.build_parser().parse_args(flags + list(extra))


def per_interval(times, images, start, interval):
    """Скорость по интервалам: список (номер интервала, изображений в секунду)."""
    if len(times) < 2:
        return []
    times, images = np.array(times) - start, np.array(images)
    result = []
    for k in range(int(times.max() // interval) + 1):
        mask = (times >= k * interval) & (times < (k + 1) * interval)
        if mask.sum() > 1:
            result.append((k + 1, float(images[mask].sum() / interval)))
    return result


def long_train(args, report, timeline):
    cfg = best_train_config(args.stand, args.results)
    targs = train_args(cfg, args.device)
    device = torch.device(args.device)
    trainer = train.Trainer(targs, device, 10**6)
    batches = train.make_batches(targs, device)
    process = psutil.Process()
    for _ in range(20):
        trainer.step(*next(batches))
    train.sync(device)
    times, images, mem_rows = [], [], []
    start = time.time()
    count = 0
    while time.time() - start < args.minutes * 60:
        trainer.step(*next(batches))
        count += 1
        if count % 10 == 0:
            train.sync(device)
            times.append(time.time())
            images.append(10 * targs.batch)
        if count % 100 == 0:
            dev_mem = torch.mps.current_allocated_memory() if device.type == "mps" else (
                torch.cuda.memory_allocated() if device.type == "cuda" else 0)
            mem_rows.append((count, dev_mem / 2**20, process.memory_info().rss / 2**20))
    end = time.time()
    label = "batch=%d, amp=%s, channels_last=%s" % (targs.batch, targs.amp, targs.channels_last)
    minutes = per_interval(times, images, start, 60)
    for minute, ips in minutes:
        report.add("long_train", label, "minute_%02d" % minute, round(ips, 1), "изобр./с")
    if minutes:
        first, last = minutes[0][1], minutes[-1][1]
        report.add("long_train", label, "last_vs_first", round(last / first, 3), "доля",
                   note="скорость в последнюю минуту относительно первой")
    with open(os.path.join(args.results, "stability_train_series_%s.csv" % args.stand), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["second", "images_per_sec_10s"])
        for k, ips in per_interval(times, images, start, 10):
            writer.writerow([k * 10, round(ips, 1)])
    # рост памяти за первые 2 000 пакетов и далее
    with open(os.path.join(args.results, "stability_memory_%s.csv" % args.stand), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["batch", "device_mem_mb", "rss_mb"])
        writer.writerows([(b, round(d, 1), round(r, 1)) for b, d, r in mem_rows])
    window = [r for r in mem_rows if r[0] <= 2000]
    if len(window) >= 2:
        report.add("memory", label, "device_mem_growth_2000", round(window[-1][1] - window[0][1], 2), "МБ",
                   note="с %d по %d пакет" % (window[0][0], window[-1][0]))
        report.add("memory", label, "rss_growth_2000", round(window[-1][2] - window[0][2], 1), "МБ",
                   note="с %d по %d пакет" % (window[0][0], window[-1][0]))
    if mem_rows:
        report.add("memory", label, "batches_total", mem_rows[-1][0], "пакетов")
    train.append_timeline(timeline, args.stand, "stability", "long_train", start, end, sum(images))


@torch.no_grad()
def long_infer(args, report, timeline):
    best_resnet, _ = select_models(args.stand, args.results)
    model, _ = models.load_model(os.path.join(best_resnet["model_dir"], "model.pt"), "cpu")
    device = torch.device(args.device)
    half = args.device in ("mps", "cuda")
    model = (model.half() if half else model).to(device).eval()
    x_test, _ = train.load_split("test", args.data_dir)
    for i in range(10):
        x = train.prepare_on_device(x_test[i * 64:(i + 1) * 64], device, False)
        model(x.half() if half else x)
    train.sync(device)
    times, images = [], []
    start = time.time()
    pos = 0
    while time.time() - start < args.minutes * 60:
        batch = x_test[pos:pos + 64]
        if len(batch) < 64:
            pos, batch = 0, x_test[:64]
        pos += 64
        x = train.prepare_on_device(batch, device, False)
        model(x.half() if half else x).float().cpu()
        times.append(time.time())
        images.append(64)
    end = time.time()
    label = "resnet18, %s, %s, пакет 64" % (args.device, "FP16" if half else "FP32")
    minutes = per_interval(times, images, start, 60)
    for minute, ips in minutes:
        report.add("long_infer", label, "minute_%02d" % minute, round(ips, 1), "изобр./с")
    if minutes:
        report.add("long_infer", label, "last_vs_first", round(minutes[-1][1] / minutes[0][1], 3), "доля",
                   note="скорость в последнюю минуту относительно первой")
    with open(os.path.join(args.results, "stability_infer_series_%s.csv" % args.stand), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["second", "images_per_sec_10s"])
        for k, ips in per_interval(times, images, start, 10):
            writer.writerow([k * 10, round(ips, 1)])
    train.append_timeline(timeline, args.stand, "stability", "long_infer", start, end, sum(images))


def max_batch(args, report):
    cfg = best_train_config(args.stand, args.results)
    env = dict(os.environ)
    if args.device == "mps":
        # без ограничения MPS может уйти в подкачку раньше, чем выдаст ошибку нехватки памяти
        env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = str(args.mps_watermark)
    modes = ["off"] + ([cfg["amp"]] if cfg["amp"] != "off" else [])
    for amp in modes:
        batch, last_ok, error = 64, None, ""
        while batch <= args.max_batch_limit:
            out = os.path.join("logs", "stability", "maxbatch_%s_%d.json" % (amp, batch))
            os.makedirs(os.path.dirname(out), exist_ok=True)
            cmd = [sys.executable, "train.py", "--device", args.device, "--data", "memory", "--batch", str(batch),
                   "--amp", amp, "--steps", "3", "--warmup", "1", "--windows", "1", "--bench-out", out]
            if cfg.get("channels_last"):
                cmd.append("--channels-last")
            code = None
            log_path = out.replace(".json", ".log")
            try:
                with open(log_path, "w") as log:
                    code = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=900).returncode
                with open(out, encoding="utf-8") as f:
                    result = json.load(f)
            except Exception as e:
                reason = "процесс завершён системой, вероятно нехватка памяти" if code in (-9, 137) else str(e)
                result = {"status": "error", "error": "%s (код %s)" % (reason, code)}
            if result.get("status") != "ok":
                error = result.get("error", "")[:300]
                break
            last_ok = (batch, result.get("device_mem_peak_mb"))
            batch *= 2
        note = "лимит перебора %d" % args.max_batch_limit if batch > args.max_batch_limit else "ошибка на пакете %d: %s" % (batch, error)
        if args.device == "mps":
            note += "; PYTORCH_MPS_HIGH_WATERMARK_RATIO=%s" % args.mps_watermark
        report.add("max_batch", "amp=%s" % amp, "max_batch_ok", last_ok[0] if last_ok else "", "изобр.", note=note)
        if last_ok:
            report.add("max_batch", "amp=%s" % amp, "device_mem_at_max", last_ok[1], "МБ")


def amp_analysis(args, report):
    path = os.path.join(args.results, "quality_%s.csv" % args.stand)
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "ok" and r["model"] == "resnet18"
                and float(r["input_scale"]) == 1.0 and r["seed"] == "0"]
    base = next((r for r in rows if r["run"] == "Q1"), None)
    amp_runs = [r for r in rows if r["amp"] != "off"]
    if not base or not amp_runs:
        report.add("amp", "", "comparison", "", status="нет данных", note="в запусках качества нет смешанной точности")
        return

    def curve(model_dir):
        with open(os.path.join(model_dir, "loss_log.csv"), encoding="utf-8") as f:
            data = [(int(r["step"]), float(r["loss"])) for r in csv.DictReader(f)]
        if len(data) < 2:
            raise ValueError("в журнале потерь меньше двух точек: %s" % model_dir)
        steps = np.array([d[0] for d in data], float)
        return steps / steps.max(), np.array([d[1] for d in data])

    bx, by = curve(base["model_dir"])
    grid = np.linspace(0.05, 1.0, 96)
    base_on_grid = np.interp(grid, bx, by)
    for r in amp_runs:
        x, y = curve(r["model_dir"])
        on_grid = np.interp(grid, x, y)
        label = "%s, amp=%s, batch=%s" % (r["run"], r["amp"], r["batch"])
        report.add("amp", label, "skipped_steps", r["skipped_steps"], "шагов", note="пропущено GradScaler")
        report.add("amp", label, "nonfinite_loss", r["nonfinite_loss"], "шагов", note="NaN или inf в потерях")
        report.add("amp", label, "loss_curve_mean_abs_diff", round(float(np.abs(on_grid - base_on_grid).mean()), 4),
                   "", note="средняя разница с кривой Q1 FP32 по доле обучения")
        report.add("amp", label, "final_loss", round(float(y[-1]), 4), "", note="Q1 FP32: %.4f" % by[-1])
        report.add("amp", label, "accuracy_vs_q1", round(float(r["accuracy"]) - float(base["accuracy"]), 4), "",
                   note="разность точности с Q1, seed 0")


def variance_summary(args, report):
    path = os.path.join(args.results, "train_ladder_%s.csv" % args.stand)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["status"] == "ok" and r["kept"] in ("принята", "справочно"):
                    report.add("variance", "%s %s" % (r["step"], r["variant"]), "cv_windows", r["cv_windows"], "",
                               note="коэффициент вариации по окнам обоих проходов")
                    if r.get("cv_runs"):
                        report.add("variance", "%s %s" % (r["step"], r["variant"]), "cv_runs", r["cv_runs"], "",
                                   note="между проходами A и B")
    runs_path = os.path.join(args.results, "train_ladder_runs_%s.csv" % args.stand)
    if os.path.exists(runs_path):
        with open(runs_path, encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]
        for r in [r for r in rows if r["pass"] == "drift"]:
            first = next((x for x in rows if x["pass"] == "A" and x["step"] == r["step"] and x["variant"] == r["variant"]), None)
            if first:
                report.add("drift", "%s %s" % (r["step"], r["variant"]), "end_vs_start",
                           round(float(r["images_per_sec"]) / float(first["images_per_sec"]), 3), "доля",
                           note="повторный замер в конце относительно прохода A")


def generator_repeatability(args, report):
    same = 0
    for i in range(20):
        a, _, _, _ = generate.sample("test", i)
        b, _, _, _ = generate.sample("test", i)
        same += generate.image_hash(a) == generate.image_hash(b)
    report.add("generator", "один seed дважды", "same_hash", "%d из 20" % same, "")
    check = os.path.join(args.results, "hash_check_%s.csv" % args.stand)
    if os.path.exists(check):
        with open(check, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        matched = sum(int(r["match"]) for r in rows)
        report.add("generator", "эталон контейнера", "same_hash", "%d из %d" % (matched, len(rows)), "",
                   note="хеши первых образцов совпали с контейнером")


def main():
    p = argparse.ArgumentParser(description="Стабильность работы")
    p.add_argument("--stand", required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--minutes", type=float, default=10)
    p.add_argument("--tests", default="variance,generator,amp,long_infer,long_train,max_batch")
    p.add_argument("--pause", type=int, default=60)
    p.add_argument("--cooldown", type=int, default=600, help="пауза перед длительной нагрузкой, с")
    p.add_argument("--max-batch-limit", type=int, default=2048)
    p.add_argument("--mps-watermark", type=float, default=1.0)
    p.add_argument("--data-dir", default=config.DATA_DIR)
    p.add_argument("--results", default=config.RESULTS_DIR)
    args = p.parse_args()
    report = Report(os.path.join(args.results, "stability_%s.csv" % args.stand), args.stand)
    timeline = os.path.join(args.results, "timeline_%s.csv" % args.stand)
    tests = args.tests.split(",")
    actions = {"variance": lambda: variance_summary(args, report),
               "generator": lambda: generator_repeatability(args, report),
               "amp": lambda: amp_analysis(args, report),
               "long_infer": lambda: long_infer(args, report, timeline),
               "long_train": lambda: long_train(args, report, timeline),
               "max_batch": lambda: max_batch(args, report)}
    heavy = {"long_infer", "long_train", "max_batch"}
    for name in tests:
        if name in ("long_infer", "long_train") and args.cooldown:
            # длительная нагрузка начинается с остывшего устройства, иначе снижение частот не видно
            print("охлаждение перед %s: %d с" % (name, args.cooldown), flush=True)
            time.sleep(args.cooldown)
        elif name in heavy and args.pause:
            time.sleep(args.pause)
        print("== %s %s" % (time.strftime("%H:%M:%S"), name), flush=True)
        try:
            actions[name]()
        except Exception as e:
            report.add(name, "", "error", "", status="error", note=("%s: %s" % (type(e).__name__, e))[:300])


if __name__ == "__main__":
    main()
