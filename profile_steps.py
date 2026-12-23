"""Профилирование шагов обучения: cProfile (где тратит время процесс Python) и torch.profiler.

На CUDA torch.profiler видит и CPU, и видеокарту. На MPS он видит в основном постановку операций
в очередь, поэтому там главный вывод делается по cProfile и по таймерам с синхронизацией.
Пример: python profile_steps.py --stand mac --device mps
"""
import argparse
import cProfile
import csv
import io
import json
import os
import pstats
import time

import torch

import config
import train
from bench_quality import best_config


def configs(stand, device, results):
    naive = ["--device", device, "--data", "onthefly", "--workers", "0", "--sync-every-step"]
    best, _ = best_config(stand, results)
    tuned = ["--device", device, "--data", best["data"], "--workers", str(best["workers"]),
             "--batch", str(best["batch"]), "--amp", best["amp"]]
    for key in ["channels_last", "compile", "data_on_device", "cudnn_benchmark", "sync_every_step"]:
        if best.get(key):
            tuned.append("--" + key.replace("_", "-"))
    return [("T1", naive), ("best", tuned)]


def run_cprofile(label, flags, steps, out_dir, stand):
    """Время по функциям программы (train.py, generate.py) в доле от общего времени шагов."""
    args = train.build_parser().parse_args(flags + ["--steps", "1"])
    device = torch.device(args.device)
    trainer = train.Trainer(args, device, steps + 10)
    batches = train.make_batches(args, device)
    for _ in range(5):
        trainer.step(*next(batches))
    train.sync(device)
    profiler = cProfile.Profile()
    start = time.perf_counter()
    profiler.enable()
    for _ in range(steps):
        trainer.step(*next(batches))
    train.sync(device)
    profiler.disable()
    wall = time.perf_counter() - start
    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream).sort_stats("cumulative")
    stats.print_stats(30)
    with open(os.path.join(out_dir, "profile_cprofile_%s_%s.txt" % (stand, label)), "w", encoding="utf-8") as f:
        f.write("время шагов по часам: %.3f с на %d шагов\n\n" % (wall, steps))
        f.write(stream.getvalue())
    rows = []
    for (filename, line, func), (cc, nc, tt, ct, callers) in stats.stats.items():
        name = os.path.basename(filename)
        if name in ("train.py", "generate.py", "models.py"):
            rows.append(("%s:%s" % (name, func), nc, round(tt, 3), round(ct, 3), round(ct / wall, 4)))
    rows.sort(key=lambda r: -r[3])
    return rows[:15], wall


def run_torch_profiler(label, flags, steps, out_dir, stand):
    from torch.profiler import ProfilerActivity, profile

    args = train.build_parser().parse_args(flags + ["--steps", "1"])
    device = torch.device(args.device)
    trainer = train.Trainer(args, device, steps + 10)
    batches = train.make_batches(args, device)
    for _ in range(5):
        trainer.step(*next(batches))
    train.sync(device)
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
    with profile(activities=activities) as prof:
        for _ in range(steps):
            trainer.step(*next(batches))
        train.sync(device)
    sort_key = "cuda_time_total" if device.type == "cuda" else "self_cpu_time_total"
    table = prof.key_averages().table(sort_by=sort_key, row_limit=10)
    with open(os.path.join(out_dir, "profile_torch_%s_%s.txt" % (stand, label)), "w", encoding="utf-8") as f:
        f.write(table)
    rows = []
    for e in sorted(prof.key_averages(), key=lambda e: -getattr(e, sort_key, 0))[:10]:
        device_time = getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0))
        rows.append((e.key, e.count, round(e.self_cpu_time_total / 1000, 2), round(device_time / 1000, 2)))
    return rows


def main():
    p = argparse.ArgumentParser(description="Профилирование шагов обучения")
    p.add_argument("--stand", required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--results", default=config.RESULTS_DIR)
    args = p.parse_args()
    out_dir = os.path.join(args.results, "profiles")
    os.makedirs(out_dir, exist_ok=True)
    summary = os.path.join(args.results, "profile_%s.csv" % args.stand)
    with open(summary, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["stand", "config", "tool", "name", "calls", "self_s_or_cpu_ms", "cumulative_s_or_device_ms",
                         "share_of_total"])
        for label, flags in configs(args.stand, args.device, args.results):
            try:
                rows, wall = run_cprofile(label, flags, args.steps, out_dir, args.stand)
                writer.writerow([args.stand, label, "cProfile", "время шагов по часам", args.steps, "", round(wall, 3), 1.0])
                for name, calls, tt, ct, share in rows:
                    writer.writerow([args.stand, label, "cProfile", name, calls, tt, ct, share])
            except Exception as e:
                writer.writerow([args.stand, label, "cProfile", "ошибка: %s" % str(e)[:200], "", "", "", ""])
            try:
                for name, calls, cpu_ms, dev_ms in run_torch_profiler(label, flags, args.steps, out_dir, args.stand):
                    writer.writerow([args.stand, label, "torch.profiler", name, calls, cpu_ms, dev_ms, ""])
            except Exception as e:
                writer.writerow([args.stand, label, "torch.profiler", "ошибка: %s" % str(e)[:200], "", "", "", ""])
            f.flush()
    print("профили:", summary)


if __name__ == "__main__":
    main()
