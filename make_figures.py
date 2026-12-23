"""Рисунки для отчёта. Строятся только из CSV в папке results.

Пример: python make_figures.py --stand mac
"""
import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#b9b9b9"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

STEP_LABELS = {
    ("T0", "cpu"): "T0 CPU, данные на лету",
    ("T1", "gpu_naive"): "T1 GPU без оптимизаций",
    ("T2", "workers=2"): "T2, 2 процесса загрузки",
    ("T2", "workers=4"): "T2, 4 процесса загрузки",
    ("T2", "workers=8"): "T2, 8 процессов загрузки",
    ("T3", "memory"): "T3 набор в памяти, подготовка на GPU",
    ("T3", "memory_on_device"): "T3 весь набор на GPU",
    ("T4", "no_sync"): "T4 без синхронизации на шаге",
    ("T5", "amp_fp16"): "T5 смешанная точность FP16",
    ("T5", "amp_bf16"): "T5 смешанная точность BF16",
    ("T6", "channels_last"): "T6 channels_last",
    ("T7", "batch=128"): "T7 пакет 128",
    ("T7", "batch=256"): "T7 пакет 256",
    ("T8", "compile"): "T8 torch.compile",
    ("T9", "mobilenet_v3_small"): "T9 MobileNetV3-Small",
    ("T9", "efficientnet_b0"): "T9 EfficientNet-B0",
}

VARIANT_LABELS = {
    "torch_cpu_fp32": "PyTorch, CPU, FP32",
    "torch_mps_fp32": "PyTorch, MPS, FP32",
    "torch_mps_fp16": "PyTorch, MPS, FP16",
    "torch_mps_fp16_cl": "PyTorch, MPS, FP16 + channels_last",
    "torch_mps_compile": "PyTorch, MPS, torch.compile",
    "torch_cuda_fp32": "PyTorch, CUDA, FP32",
    "torch_cuda_fp16": "PyTorch, CUDA, FP16",
    "torch_cuda_fp16_cl": "PyTorch, CUDA, FP16 + channels_last",
    "torch_cuda_compile": "PyTorch, CUDA, torch.compile",
    "ort_cpu_fp32": "ONNX Runtime, CPU, FP32",
    "ort_cpu_int8": "ONNX Runtime, CPU, INT8",
    "ort_coreml_ep": "ONNX Runtime, CoreML EP",
    "ort_cuda_fp32": "ONNX Runtime, CUDA EP",
    "ort_trt_fp16": "ONNX Runtime, TensorRT EP, FP16",
    "coreml_fp16_cpu_gpu": "Core ML, FP16, CPU и GPU",
    "coreml_fp16_all": "Core ML, FP16, ALL",
    "coreml_w8_all": "Core ML, веса INT8, ALL",
}

STAND_TITLES = {"mac": "A, MacBook Air M4", "container": "B, CPU 2 потока", "colab": "C, Colab T4"}

MODEL_LABELS = {"resnet18": "ResNet-18", "mobilenet_v3_small": "MobileNetV3-Small", "efficientnet_b0": "EfficientNet-B0"}


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID,
                         "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT,
                         "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": TEXT})


def clean_axis(ax, grid_axis="x"):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def ru(text):
    """Десятичная запятая в подписях."""
    return text.replace(".", ",")


def save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("рисунок:", path)


def ladder_label(step, variant):
    return STEP_LABELS.get((step, variant), "%s %s" % (step, variant))


def fig_train_ladder(rows, path, stand, freq_rows=None):
    """Скорость по ступеням: проходы A и B; если есть powermetrics, ещё и скорость на 1 ГГц частоты GPU."""
    order = [(r["step"], r["variant"]) for r in rows]
    status = {(r["step"], r["variant"]): r for r in rows}
    by_pass = {}
    for r in freq_rows or []:
        by_pass[(r["pass"], r["step"], r["variant"])] = r
    runs = read_csv(path.replace("figures/train_ladder_%s.png" % stand, "train_ladder_runs_%s.csv" % stand))
    for r in runs:
        if r["status"] == "ok" and (r["pass"], r["step"], r["variant"]) not in by_pass:
            by_pass[(r["pass"], r["step"], r["variant"])] = {"images_per_sec": r["images_per_sec"]}
    y = np.arange(len(order))[::-1]
    panels = 2 if freq_rows else 1
    fig, axes = plt.subplots(1, panels, figsize=(10.5 if panels == 2 else 8, 0.42 * len(order) + 1.6), sharey=True,
                             gridspec_kw={"width_ratios": [3, 2] if panels == 2 else [1], "wspace": 0.08})
    axes = np.atleast_1d(axes)
    ax = axes[0]
    h = 0.36
    top = 1.0
    for k, (name, color, shift) in enumerate([("A", BLUE, h / 2), ("B", ORANGE, -h / 2)]):
        values = [fnum(by_pass.get((name, s, v), {}).get("images_per_sec")) or 0 for s, v in order]
        top = max(top, max(values))
        ax.barh(y + shift, values, height=h, color=color, label="проход %s" % name)
        for yi, v in zip(y, values):
            if v:
                ax.text(v + 1, yi + shift, ru("%.0f" % v), va="center", fontsize=7, color=TEXT)
    for yi, key in zip(y, order):
        if status[key]["status"] != "ok":
            ax.text(1, yi, "не работает: %s" % status[key]["status"], va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels([ladder_label(s, v) for s, v in order])
    ax.set_xlim(0, top * 1.15)
    ax.set_xlabel("изображений в секунду")
    ax.set_title("Скорость обучения по ступеням (стенд %s)" % STAND_TITLES.get(stand, stand), loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, -0.08), ncol=2)
    clean_axis(ax)
    if freq_rows:
        ax2 = axes[1]
        values = []
        for s, v in order:
            vals = [fnum(by_pass.get((p, s, v), {}).get("ips_per_ghz")) for p in ("A", "B")]
            vals = [x for x in vals if x]
            values.append(float(np.mean(vals)) if vals and s != "T0" else 0)
        ax2.barh(y, values, height=0.55, color=BLUE)
        for yi, v, (s, _) in zip(y, values, order):
            ax2.text(v + 1, yi, ru("%.0f" % v) if v else ("CPU" if s == "T0" else "–"), va="center", fontsize=7.5,
                     color=TEXT)
        ax2.set_xlim(0, max(values) * 1.18)
        ax2.set_xlabel("изображений в секунду на 1 ГГц частоты GPU")
        ax2.set_title("С поправкой на частоту GPU", loc="left")
        clean_axis(ax2)
    save(fig, path)


def fig_throttle(results, path, stand):
    rows = read_csv(os.path.join(results, "power_series_%s.csv" % stand))
    if not rows:
        return
    t = np.array([float(r["minute"]) for r in rows])
    mhz = np.array([float(r["gpu_mhz_busy"]) for r in rows])
    busy = np.array([float(r["gpu_busy_pct"]) for r in rows])
    watts = np.array([float(r["gpu_w"]) for r in rows])
    mask = busy > 50
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, gridspec_kw={"hspace": 0.25})
    ax1.plot(t[mask], mhz[mask], ".", color=BLUE, markersize=2.5)
    ax1.set_ylabel("МГц")
    ax1.set_title("Частота GPU под нагрузкой, интервалы по 10 с (стенд %s)" % STAND_TITLES.get(stand, stand), loc="left")
    clean_axis(ax1, "y")
    ax2.plot(t, watts, color=ORANGE, linewidth=1)
    ax2.set_ylabel("Вт")
    ax2.set_xlabel("минуты от начала замера")
    ax2.set_title("Мощность GPU по powermetrics", loc="left")
    clean_axis(ax2, "y")
    save(fig, path)


def fig_infer(rows, path, stand, model="resnet18"):
    rows = [r for r in rows if r["model"] == model and r.get("pass", "A") == "A"]
    if not rows:
        return
    labels = [VARIANT_LABELS.get(r["variant"], r["variant"]) for r in rows]
    lat = [fnum(r.get("latency_p50_ms")) or 0 for r in rows]
    thr = [fnum(r.get("throughput_b64")) or 0 for r in rows]
    ok = [r["status"] == "ok" for r in rows]
    y = np.arange(len(rows))[::-1]
    fig_h = 0.38 * len(rows) + 1.4
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, fig_h), sharey=True, gridspec_kw={"wspace": 0.08})
    fig.subplots_adjust(top=1 - 0.7 / fig_h)
    for ax, values, title, unit, fmt in [(ax1, lat, "Задержка на одном изображении, p50", "мс", "%.1f"),
                                         (ax2, thr, "Пропускная способность, пакет 64", "изображений в секунду", "%.0f")]:
        ax.barh(y, values, color=[BLUE if k else "#ffffff" for k in ok], edgecolor=[BLUE if k else GRAY for k in ok],
                height=0.62)
        top = max(values) if any(values) else 1
        for yi, v, k, r in zip(y, values, ok, rows):
            ax.text(v + top * 0.01, yi, ru(fmt % v) if k else "не работает", va="center", fontsize=8, color=TEXT)
        ax.set_xlim(0, top * 1.2)
        ax.set_xlabel(unit)
        ax.set_title(title, loc="left")
        clean_axis(ax)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    fig.suptitle("Распознавание, %s (стенд %s)" % (MODEL_LABELS.get(model, model), STAND_TITLES.get(stand, stand)), x=0.01, ha="left",
                 fontsize=10, fontweight="bold", color=TEXT, y=1 - 0.12 / fig_h)
    save(fig, path)


def fig_stability(results, path, stand):
    """Поминутная скорость при длительной нагрузке, в процентах от первой минуты."""
    rows = read_csv(os.path.join(results, "stability_%s.csv" % stand))
    series = []
    for test, label, color in [("long_train", "обучение", BLUE), ("long_infer", "распознавание", ORANGE)]:
        points = sorted((int(r["metric"].split("_")[1]), float(r["value"])) for r in rows
                        if r["test"] == test and r["metric"].startswith("minute_") and r["status"] == "ok")
        if len(points) >= 2:
            t = np.array([p[0] for p in points])
            v = np.array([p[1] for p in points])
            series.append((t, 100 * v / v[0], label, color))
    if not series:
        return
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for t, v, label, color in series:
        ax.plot(t, v, color=color, linewidth=2, marker="o", markersize=8, label=label)
        ax.text(t[-1] + 0.25, v[-1], "%s: %.0f %%" % (label, v[-1]), va="center", fontsize=8, color=TEXT)
    ax.axhline(100, color=TEXT2, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.set_xlabel("минута непрерывной работы")
    ax.set_ylabel("скорость, % от первой минуты")
    ax.set_xticks(range(1, int(max(s[0][-1] for s in series)) + 1))
    ax.set_ylim(0, 110)
    ax.set_title("Длительная нагрузка: скорость по минутам (стенд %s)" % STAND_TITLES.get(stand, stand), loc="left")
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    ax.set_xlim(0.5, max(s[0][-1] for s in series) + 2.5)
    clean_axis(ax, "y")
    save(fig, path)


def fig_confusion(results, path, stand):
    rows = [r for r in read_csv(os.path.join(results, "quality_%s.csv" % stand))
            if r["status"] == "ok" and r["model"] == "resnet18" and float(r["input_scale"]) == 1.0]
    if not rows:
        return
    best = max(rows, key=lambda r: float(r["macro_f1"]))
    metrics_path = os.path.join(best["model_dir"], "metrics.json")
    if not os.path.exists(metrics_path):
        return
    with open(metrics_path, encoding="utf-8") as f:
        cm = np.array(json.load(f)["test"]["confusion"])
    share = cm / cm.sum(1, keepdims=True)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
    names = [config.CLASS_NAMES[c] for c in config.CLASSES]
    for i in range(len(names)):
        for j in range(len(names)):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if share[i, j] > 0.55 else TEXT)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel("предсказанный класс")
    ax.set_ylabel("истинный класс")
    ax.set_title("Матрица ошибок: %s, %s, seed %s, тестовая выборка" % (best["run"], MODEL_LABELS["resnet18"], best["seed"]),
                 loc="left")
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    save(fig, path)


def fig_strength(results, path, stand):
    rows = [r for r in read_csv(os.path.join(results, "quality_%s.csv" % stand))
            if r["status"] == "ok" and r["seed"] == "0"]
    if not rows:
        return
    bins = ["acc_defects_s025_040", "acc_defects_s040_055", "acc_defects_s055_070", "acc_defects_s070_100"]
    x = np.arange(len(bins))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    # постоянный порядок цветов: запуск Q1-Q6 всегда одного цвета
    colors = {"Q1": BLUE, "Q2": ORANGE, "Q3": AQUA, "Q4": "#f2a600", "Q5": "#ee7fac", "Q6": "#008a17"}
    notes = {"Q5": ", разрешение ×0,75", "Q6": ", BF16"}
    drawn = {}
    for r in sorted(rows, key=lambda r: r["run"]):
        values = [100 * (fnum(r[b]) or 0) for b in bins]
        same = next((k for k, v in drawn.items() if v == values), None)
        if same:
            # одинаковые кривые не рисуем дважды, а подписываем вместе
            for line in ax.get_lines():
                if line.get_label().startswith(same):
                    line.set_label("%s и %s (совпадают)" % (line.get_label(), r["run"]))
            continue
        drawn[r["run"]] = values
        label = "%s %s%s" % (r["run"], MODEL_LABELS.get(r["model"], r["model"]), notes.get(r["run"], ""))
        ax.plot(x, values, color=colors.get(r["run"], GRAY), linewidth=2, marker="o", markersize=8, label=label)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: ru("%g" % v)))
    ax.set_xticks(x)
    ax.set_xticklabels(["0,25–0,40", "0,40–0,55", "0,55–0,70", "0,70–1,00"])
    ax.set_xlabel("сила дефекта s")
    ax.set_ylabel("доля верных ответов, %")
    ax.set_title("Точность на дефектных страницах по силе дефекта (стенд %s)" % STAND_TITLES.get(stand, stand), loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, -0.18), ncol=2)
    clean_axis(ax, "y")
    save(fig, path)


def fig_energy(results, path, stand):
    rows = [r for r in read_csv(os.path.join(results, "energy_%s.csv" % stand))
            if r["kind"] == "train" and r["status"] == "ok" and r["label"].startswith("A_")]
    if not rows:
        return
    labels, values = [], []
    for r in rows:
        _, step, variant = r["label"].split("_", 2)
        key = next((k for k in STEP_LABELS if k[0] == step and k[1].replace("=", "") == variant), None)
        labels.append(STEP_LABELS.get(key, r["label"]))
        values.append(float(r["j_per_1000_images"]))
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.36 * len(rows) + 1.2))
    ax.barh(y, values, color=BLUE, height=0.62)
    for yi, v in zip(y, values):
        ax.text(v + max(values) * 0.01, yi, "%.0f" % v, va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Дж на 1 000 изображений (CPU + GPU + ANE по powermetrics)")
    ax.set_title("Энергия на обучение по ступеням, проход A (стенд %s)" % STAND_TITLES.get(stand, stand), loc="left")
    ax.set_xlim(0, max(values) * 1.15)
    clean_axis(ax)
    save(fig, path)


def main():
    p = argparse.ArgumentParser(description="Рисунки для отчёта из CSV")
    p.add_argument("--stand", default="mac")
    p.add_argument("--results", default=config.RESULTS_DIR)
    args = p.parse_args()
    style()
    out = os.path.join(args.results, "figures")
    os.makedirs(out, exist_ok=True)
    s = args.stand
    ladder = read_csv(os.path.join(args.results, "train_ladder_%s.csv" % s))
    if ladder:
        freq = read_csv(os.path.join(args.results, "ladder_freq_%s.csv" % s))
        fig_train_ladder(ladder, os.path.join(out, "train_ladder_%s.png" % s), s, freq)
    fig_throttle(args.results, os.path.join(out, "throttle_%s.png" % s), s)
    infer = read_csv(os.path.join(args.results, "infer_%s.csv" % s))
    for model in sorted({r["model"] for r in infer}):
        fig_infer(infer, os.path.join(out, "infer_%s_%s.png" % (model, s)), s, model)
    fig_stability(args.results, os.path.join(out, "stability_%s.png" % s), s)
    fig_confusion(args.results, os.path.join(out, "confusion_%s.png" % s), s)
    fig_strength(args.results, os.path.join(out, "strength_%s.png" % s), s)
    fig_energy(args.results, os.path.join(out, "energy_%s.png" % s), s)


if __name__ == "__main__":
    main()
