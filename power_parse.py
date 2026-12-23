"""Средняя мощность и энергия по файлу powermetrics (Mac) и журналу времени замеров.

Пример: python power_parse.py --power results/power_mac.txt --timeline results/timeline_mac.csv --stand mac
"""
import argparse
import csv
import os
import re
from datetime import datetime

import numpy as np

import config

HEADER = re.compile(r"\*\*\* Sampled system activity \((.+?)\) \(([\d.]+)ms elapsed\) \*\*\*")
POWER = re.compile(r"^(CPU|GPU|ANE) Power: (\d+) mW", re.M)
COMBINED = re.compile(r"Combined Power \(CPU \+ GPU \+ ANE\): (\d+) mW")
GPU_FREQ = re.compile(r"GPU HW active frequency: (\d+) MHz")
GPU_BUSY = re.compile(r"GPU HW active residency:\s+([\d.]+)%")


def parse_powermetrics(path):
    """Список выборок: (начало, конец, cpu_w, gpu_w, ane_w, combined_w, gpu_mhz, gpu_busy_pct),
    время в секундах эпохи."""
    with open(path, errors="replace") as f:
        text = f.read()
    samples = []
    matches = list(HEADER.finditer(text))
    clock = None
    for i, m in enumerate(matches):
        block = text[m.end():matches[i + 1].start() if i + 1 < len(matches) else len(text)]
        stamp = datetime.strptime(m.group(1), "%a %b %d %H:%M:%S %Y %z").timestamp()
        elapsed = float(m.group(2)) / 1000
        # метка времени с точностью до секунды; внутри секунды время восстанавливаем по длительностям выборок
        if clock is None or abs(clock + elapsed - stamp) > 1.5:
            clock = stamp
        else:
            clock = clock + elapsed
        values = {}
        for name, mw in POWER.findall(block):
            values.setdefault(name, int(mw) / 1000)
        combined = COMBINED.search(block)
        total = int(combined.group(1)) / 1000 if combined else sum(values.values())
        freq = GPU_FREQ.search(block)
        busy = GPU_BUSY.search(block)
        samples.append((clock - elapsed, clock, values.get("CPU", 0.0), values.get("GPU", 0.0),
                        values.get("ANE", 0.0), total, int(freq.group(1)) if freq else 0,
                        float(busy.group(1)) if busy else 0.0))
    return samples


def read_timeline(path):
    with open(path, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f)]


def main():
    p = argparse.ArgumentParser(description="Энергия по данным powermetrics")
    p.add_argument("--power", required=True)
    p.add_argument("--timeline", required=True)
    p.add_argument("--stand", default="mac")
    p.add_argument("--results", default=config.RESULTS_DIR)
    args = p.parse_args()
    samples = parse_powermetrics(args.power)
    if not samples:
        print("в файле нет выборок powermetrics")
        return
    arr = np.array(samples)
    mid = (arr[:, 0] + arr[:, 1]) / 2
    rows = []
    timeline = read_timeline(args.timeline)
    busy = np.zeros(len(arr), dtype=bool)
    for r in timeline:
        start, end = float(r["start"]), float(r["end"])
        mask = (mid >= start) & (mid <= end)
        busy |= (mid >= start - 30) & (mid <= end + 30)
        images = float(r["images"]) if r.get("images") else 0
        row = {"stand": args.stand, "kind": r["kind"], "label": r["label"], "start": start, "end": end,
               "duration_s": round(end - start, 2), "images": int(images), "samples": int(mask.sum())}
        if mask.sum() >= 3:
            cpu, gpu, ane, total = arr[mask, 2].mean(), arr[mask, 3].mean(), arr[mask, 4].mean(), arr[mask, 5].mean()
            energy = total * (end - start)
            busy_share = arr[mask, 7]
            freq = arr[mask, 6]
            gpu_mhz = float((freq * busy_share).sum() / busy_share.sum()) if busy_share.sum() > 0 else 0.0
            row.update(cpu_w=round(cpu, 2), gpu_w=round(gpu, 2), ane_w=round(ane, 2), combined_w=round(total, 2),
                       energy_j=round(energy, 1), gpu_mhz=round(gpu_mhz), gpu_busy_pct=round(float(busy_share.mean()), 1),
                       j_per_1000_images=round(energy / images * 1000, 2) if images else "", status="ok")
            if images and gpu_mhz:
                row["ips_per_ghz"] = round(images / (end - start) / (gpu_mhz / 1000), 1)
        else:
            row["status"] = "мало выборок"
        rows.append(row)
    idle = arr[~busy]
    fields = ["stand", "kind", "label", "start", "end", "duration_s", "images", "samples", "cpu_w", "gpu_w", "ane_w",
              "combined_w", "energy_j", "j_per_1000_images", "gpu_mhz", "gpu_busy_pct", "ips_per_ghz", "status"]
    out = os.path.join(args.results, "energy_%s.csv" % args.stand)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        if len(idle):
            writer.writerow({"stand": args.stand, "kind": "idle", "label": "паузы между замерами",
                             "samples": len(idle), "cpu_w": round(idle[:, 2].mean(), 2),
                             "gpu_w": round(idle[:, 3].mean(), 2), "ane_w": round(idle[:, 4].mean(), 2),
                             "combined_w": round(idle[:, 5].mean(), 2), "status": "ok"})
    write_series(arr, os.path.join(args.results, "power_series_%s.csv" % args.stand))
    write_ladder(rows, os.path.join(args.results, "train_ladder_runs_%s.csv" % args.stand),
                 os.path.join(args.results, "ladder_freq_%s.csv" % args.stand))
    print("выборок powermetrics: %d, окон: %d, сохранено %s" % (len(arr), len(rows), out))


def write_series(arr, path, step=10.0):
    """Ряд по 10-секундным интервалам: частота GPU под нагрузкой, загрузка и мощность."""
    start = arr[0, 0]
    bins = ((arr[:, 1] - start) // step).astype(int)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["minute", "clock", "gpu_mhz_busy", "gpu_busy_pct", "gpu_w", "cpu_w", "combined_w"])
        for b in np.unique(bins):
            part = arr[bins == b]
            busy = part[:, 7]
            mhz = float((part[:, 6] * busy).sum() / busy.sum()) if busy.sum() > 0 else 0.0
            clock = datetime.fromtimestamp(start + b * step).strftime("%H:%M:%S")
            writer.writerow([round(b * step / 60, 3), clock, round(mhz), round(float(busy.mean()), 1),
                             round(float(part[:, 3].mean()), 2), round(float(part[:, 2].mean()), 2),
                             round(float(part[:, 5].mean()), 2)])


def write_ladder(rows, runs_path, out_path):
    """Скорость ступеней обучения, приведённая к частоте GPU в окне замера."""
    if not os.path.exists(runs_path):
        return
    with open(runs_path, encoding="utf-8") as f:
        runs = list(csv.DictReader(f))
    by_label = {r["label"]: r for r in rows if r["kind"] == "train" and r.get("status") == "ok"}
    out = []
    for run in runs:
        if run["status"] != "ok":
            continue
        label = "%s_%s_%s" % (run["pass"], run["step"], run["variant"].replace("=", ""))
        power = by_label.get(label)
        if not power:
            continue
        out.append({"pass": run["pass"], "step": run["step"], "variant": run["variant"],
                    "images_per_sec": round(float(run["images_per_sec"]), 2), "gpu_mhz": power.get("gpu_mhz"),
                    "ips_per_ghz": power.get("ips_per_ghz"), "combined_w": power.get("combined_w"),
                    "j_per_1000_images": power.get("j_per_1000_images")})
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["pass", "step", "variant", "images_per_sec", "gpu_mhz", "ips_per_ghz",
                                               "combined_w", "j_per_1000_images"])
        writer.writeheader()
        writer.writerows(out)


if __name__ == "__main__":
    main()
