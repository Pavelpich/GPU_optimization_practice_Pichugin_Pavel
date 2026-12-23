"""Генератор синтетических тестовых страниц принтера с дефектами печати.

Сохранить выборку:   python generate.py --split train --workers 8
Все выборки:         python generate.py --split all --workers 8
Сетка примеров:      python generate.py --samples
Сверка хешей:        python generate.py --check-hashes results/hash_ref_container.csv
"""
import argparse
import csv
import hashlib
import io
import math
import os
import time
from multiprocessing import get_context

import numpy as np
from PIL import Image, ImageFilter

import config

H2 = config.IMG_H * config.DRAW_SCALE
W2 = config.IMG_W * config.DRAW_SCALE
PX_PER_MM = H2 / config.PAGE_H_MM

# кластерная растровая матрица 4 x 4: точка растёт от центра ячейки
DOT_MATRIX = (np.array([[12, 5, 6, 13],
                        [4, 0, 1, 7],
                        [11, 3, 2, 8],
                        [15, 10, 9, 14]], dtype=np.float32) + 0.5) / 16


def mm(value):
    return int(round(value * PX_PER_MM))


def halftone(h, w, level):
    tile = np.tile(DOT_MATRIX, (h // 4 + 1, w // 4 + 1))[:h, :w]
    return (tile < level).astype(np.float32)


def put(D, y0, x0, patch):
    """Накладывает patch на D (берётся максимум плотности), обрезая по краям листа."""
    h, w = patch.shape
    y1, x1 = min(y0 + h, D.shape[0]), min(x0 + w, D.shape[1])
    if y1 <= max(y0, 0) or x1 <= max(x0, 0):
        return
    py0, px0 = max(0, -y0), max(0, -x0)
    y0, x0 = max(y0, 0), max(x0, 0)
    region = D[y0:y1, x0:x1]
    np.maximum(region, patch[py0:py0 + (y1 - y0), px0:px0 + (x1 - x0)], out=region)


# ---------- содержимое тестовой страницы ----------

def text_line(rng, width, x_height, letter_min=2, letter_max=5):
    """Строка «текста»: буквы-прямоугольники с просветами, слова через пробел."""
    n = width // 2 + 8
    letter_w = rng.integers(letter_min, letter_max, n)
    word_len = rng.integers(2, 10, n)
    word_end = np.zeros(n, dtype=bool)
    word_end[np.cumsum(word_len)[np.cumsum(word_len) < n] - 1] = True
    gap = np.where(word_end, rng.integers(3, 6, n), 1)
    tall = rng.random(n) < 0.3
    lengths = np.empty(2 * n, dtype=np.int64)
    lengths[0::2] = letter_w
    lengths[1::2] = gap
    ink = np.zeros(2 * n, dtype=np.float32)
    ink[0::2] = 1.0
    asc = np.zeros(2 * n, dtype=np.float32)
    asc[0::2] = tall
    row = np.repeat(ink, lengths)[:width]
    row_asc = np.repeat(asc, lengths)[:width]
    asc_h = max(1, x_height // 2)
    line = np.zeros((x_height + asc_h, width), dtype=np.float32)
    line[asc_h:, :] = row
    line[:asc_h, :] = row_asc
    return line


def draw_paragraph(D, rng, x0, y, width, bottom, lines):
    x_height = int(rng.integers(3, 5))
    step = x_height + int(rng.integers(3, 6))
    for i in range(lines):
        if y + step > bottom:
            break
        last = i == lines - 1
        length = int(width * (rng.uniform(0.35, 0.9) if last else rng.uniform(0.92, 1.0)))
        indent = mm(rng.uniform(4, 8)) if i == 0 and rng.random() < 0.5 else 0
        put(D, y, x0 + indent, text_line(rng, max(length - indent, 8), x_height))
        y += step
    return y


def draw_heading(D, rng, x0, y, width):
    x_height = int(rng.integers(5, 8))
    length = int(width * rng.uniform(0.3, 0.7))
    put(D, y, x0, text_line(rng, length, x_height, 3, 7))
    return y + x_height + x_height // 2 + mm(rng.uniform(3, 6))


def draw_blocks(D, rng, x0, y, width, bottom):
    count = int(rng.integers(1, 4))
    height = mm(rng.uniform(12, 28))
    if y + height > bottom:
        height = bottom - y
    if height < mm(6):
        return y
    x = x0
    for _ in range(count):
        w = mm(rng.uniform(18, 50))
        if x + w > x0 + width:
            break
        level = [1.0, 0.75, 0.5, 0.25][int(rng.integers(0, 4))]
        block = np.ones((height, w), np.float32) if level == 1.0 else halftone(height, w, level)
        put(D, y, x, block)
        x += w + mm(rng.uniform(4, 10))
    return y + height + mm(rng.uniform(4, 8))


def draw_gradient(D, rng, x0, y, width, bottom):
    height = mm(rng.uniform(6, 11))
    if y + height > bottom:
        return y
    w = int(width * rng.uniform(0.6, 1.0))
    if rng.random() < 0.5:
        steps = int(rng.integers(6, 12))
        levels = np.linspace(0.1, 1.0, steps, dtype=np.float32)
        if rng.random() < 0.5:
            levels = levels[::-1]
        ramp = np.repeat(levels, w // steps + 1)[:w]
    else:
        ramp = np.linspace(0.0, 1.0, w, dtype=np.float32)
    tile = np.tile(DOT_MATRIX, (height // 4 + 1, w // 4 + 1))[:height, :w]
    put(D, y, x0, (tile < ramp[None, :]).astype(np.float32))
    return y + height + mm(rng.uniform(4, 8))


def draw_table(D, rng, x0, y, width, bottom):
    rows, cols = int(rng.integers(3, 7)), int(rng.integers(2, 6))
    row_h = mm(rng.uniform(5, 8))
    if y + rows * row_h > bottom:
        rows = (bottom - y) // row_h
    if rows < 2:
        return y
    w = int(width * rng.uniform(0.7, 1.0))
    parts = rng.uniform(0.5, 1.5, cols)
    xs = x0 + np.concatenate([[0], np.cumsum(parts / parts.sum() * w)]).astype(int)
    lw = int(rng.integers(1, 3))
    table = np.zeros((rows * row_h + lw, w + lw), np.float32)
    for r in range(rows + 1):
        table[r * row_h:r * row_h + lw, :] = 1.0
    for x in xs:
        table[:, x - x0:x - x0 + lw] = 1.0
    put(D, y, x0, table)
    for r in range(rows):
        for c in range(cols):
            cell_w = xs[c + 1] - xs[c] - mm(3)
            if cell_w > 8 and rng.random() < 0.85:
                length = int(cell_w * rng.uniform(0.3, 0.9))
                put(D, y + r * row_h + row_h // 2 - 2, xs[c] + mm(1.5), text_line(rng, length, 3))
    return y + rows * row_h + mm(rng.uniform(5, 9))


def draw_content(rng):
    """Плотность тонера D (0 - бумага, 1 - сплошная заливка) в двойном разрешении."""
    D = np.zeros((H2, W2), np.float32)
    left = mm(rng.uniform(12, 22))
    right = W2 - mm(rng.uniform(12, 22))
    top = mm(rng.uniform(10, 20))
    bottom = H2 - mm(rng.uniform(12, 22))
    width = right - left
    y = draw_heading(D, rng, left, top, width)
    y = draw_paragraph(D, rng, left, y, width, bottom, int(rng.integers(2, 6))) + mm(3)
    sections = ["blocks", "gradient"] + (["table"] if rng.random() < 0.7 else [])
    order = rng.permutation(len(sections))
    for k in order:
        name = sections[k]
        if name == "blocks":
            y = draw_blocks(D, rng, left, y, width, bottom)
        elif name == "gradient":
            y = draw_gradient(D, rng, left, y, width, bottom)
        else:
            y = draw_table(D, rng, left, y, width, bottom)
        y = draw_paragraph(D, rng, left, y, width, bottom, int(rng.integers(1, 5))) + mm(3)
    while y < bottom - mm(8):
        y = draw_paragraph(D, rng, left, y, width, bottom, int(rng.integers(2, 7))) + mm(3)
    return D


# ---------- дефекты печати ----------

def box_blur_x(a, k):
    """Горизонтальное размытие окном k пикселей (через накопленные суммы)."""
    if k <= 1:
        return a
    pad = k // 2
    padded = np.pad(a, ((0, 0), (pad + 1, k - pad - 1)), mode="edge").astype(np.float64)
    c = np.cumsum(padded, axis=1)
    return ((c[:, k:] - c[:, :-k]) / k).astype(np.float32)


def soft_blob(radius_y, radius_x):
    ry, rx = max(radius_y, 0.6), max(radius_x, 0.6)
    hy, hx = int(ry) + 2, int(rx) + 2
    yy = np.arange(-hy, hy + 1, dtype=np.float32)[:, None] / ry
    xx = np.arange(-hx, hx + 1, dtype=np.float32)[None, :] / rx
    d2 = yy * yy + xx * xx
    return np.clip((1.0 - d2) * 2.0, 0.0, 1.0)


def add_ghost(D, rng, t):
    step = mm(config.FUSER_STEP_MM * rng.uniform(0.98, 1.02))
    alpha = 0.08 + 0.22 * t
    src = D.copy()
    src[1:-1, :] = (D[:-2, :] + D[1:-1, :] + D[2:, :]) / 3
    ghost = np.zeros_like(D)
    ghost[step:, :] = src[:-step, :] * alpha
    if rng.random() < 0.4 and 2 * step < D.shape[0]:
        ghost[2 * step:, :] = np.maximum(ghost[2 * step:, :], src[:-2 * step, :] * alpha * 0.35)
    return D + ghost * (1.0 - D)


def add_smear(D, rng, t):
    if rng.random() < 0.3:
        y0, y1 = 0, D.shape[0]
    else:
        h = int(D.shape[0] * rng.uniform(0.25, 0.7))
        y0 = int(rng.integers(0, D.shape[0] - h))
        y1 = y0 + h
    k = int(round(3 + 9 * t + rng.uniform(-1, 1)))
    band = box_blur_x(D[y0:y1], k)
    D = D.copy()
    D[y0:y1] = band * (1.0 - 0.15 * t)
    for _ in range(int(rng.integers(1, 3 + int(5 * t)))):
        length, height = mm(rng.uniform(10, 40)), mm(rng.uniform(1, 3))
        streak = soft_blob(height / 2, length / 2) * (0.05 + 0.2 * t)
        put(D, int(rng.integers(0, D.shape[0])), int(rng.integers(-length // 2, D.shape[1])), streak)
    return D


def column_profile(rng, width):
    kind = int(rng.integers(0, 2))
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)
    if kind == 0:
        g = x if rng.random() < 0.5 else 1.0 - x
    else:
        c, half = rng.uniform(0.2, 0.8), rng.uniform(0.15, 0.35)
        g = np.clip(1.0 - np.abs(x - c) / half, 0.0, 1.0)
    return 0.3 + 0.7 * g


def add_vertical_lines(R, rng, t):
    for _ in range(int(rng.integers(1, 4))):
        w = 2 * int(rng.integers(1, 6))
        x0 = int(rng.integers(0, R.shape[1] - w))
        dark = 0.12 + 0.78 * t * rng.uniform(0.8, 1.0)
        knots = 1.0 + 0.15 * rng.uniform(-1, 1, 12).astype(np.float32)
        along = np.interp(np.arange(R.shape[0]), np.linspace(0, R.shape[0] - 1, 12), knots).astype(np.float32)
        R[:, x0:x0 + w] *= (1.0 - np.clip(dark * along, 0.0, 0.95))[:, None]
    return R


def add_repeating(R, rng, t):
    """Пятна с шагом окружности фотобарабана: 2-4 метки на барабане, 3-4 пятна в каждой вертикали."""
    D = np.zeros_like(R)
    marks = int(rng.integers(2, 5))
    for _ in range(marks):
        step = config.DRUM_STEP_MM * rng.uniform(0.98, 1.02) * PX_PER_MM
        y = rng.uniform(0, step)
        x = int(rng.integers(mm(6), R.shape[1] - mm(6)))
        radius = (1.2 + 4.3 * t) * PX_PER_MM * rng.uniform(0.85, 1.15)
        dark = 0.5 + 0.45 * t
        while y < R.shape[0]:
            blob = soft_blob(radius * rng.uniform(0.8, 1.2), radius * rng.uniform(0.8, 1.2))
            blob *= dark * rng.uniform(0.85, 1.0)
            put(D, int(y) - blob.shape[0] // 2, x - blob.shape[1] // 2 + int(rng.integers(-1, 2)), blob)
            y += step
    return R * (1.0 - D)


def add_specks(R, rng, count, dark_min, dark_max, size_max=1.4):
    D = np.zeros_like(R)
    for _ in range(count):
        blob = soft_blob(rng.uniform(0.5, size_max), rng.uniform(0.5, size_max)) * rng.uniform(dark_min, dark_max)
        put(D, int(rng.integers(0, R.shape[0])), int(rng.integers(0, R.shape[1])), blob)
    return R * (1.0 - D)


def add_background(R, rng, t):
    haze = 0.08 + 0.17 * t
    x = np.linspace(-1.0, 1.0, R.shape[1], dtype=np.float32)[None, :]
    y = np.linspace(-1.0, 1.0, R.shape[0], dtype=np.float32)[:, None]
    field = 1.0 + 0.2 * (rng.uniform(-1, 1) * x + rng.uniform(-1, 1) * y)
    R = R * (1.0 - haze * field)
    return add_specks(R, rng, int(rng.integers(int(15 * t) + 3, int(70 * t) + 6)), 0.3, 0.9)


# ---------- сканирование ----------

def scan(R, rng):
    img = Image.fromarray((np.clip(R, 0, 1) * 255 + 0.5).astype(np.uint8))
    angle = math.radians(rng.uniform(-2, 2))
    scale = rng.uniform(0.96, 1.04)
    tx, ty = rng.uniform(-0.03, 0.03) * W2, rng.uniform(-0.03, 0.03) * H2
    cos_a, sin_a = math.cos(angle) / scale, math.sin(angle) / scale
    cx, cy = W2 / 2, H2 / 2
    coeffs = (cos_a, sin_a, cx - cos_a * (cx + tx) - sin_a * (cy + ty),
              -sin_a, cos_a, cy + sin_a * (cx + tx) - cos_a * (cy + ty))
    img = img.transform((W2, H2), Image.AFFINE, coeffs, resample=Image.BILINEAR, fillcolor=255)
    sigma = rng.uniform(0.0, 1.4)
    if sigma > 0.25:
        img = img.filter(ImageFilter.GaussianBlur(sigma))
    v = np.asarray(img, dtype=np.float32) / 255.0
    # неравномерная освещённость: наклонная плоскость и «купол»
    k_lin, k_quad = rng.uniform(0, 0.12), rng.uniform(0, 0.08)
    phi = rng.uniform(0, 2 * math.pi)
    x = np.linspace(-1.0, 1.0, W2, dtype=np.float32)[None, :]
    y = np.linspace(-1.0, 1.0, H2, dtype=np.float32)[:, None]
    light = 1.0 - k_lin * (0.5 + 0.5 * (math.cos(phi) * x + math.sin(phi) * y)) - k_quad * (x * x + y * y) / 2
    contrast, brightness = rng.uniform(0.85, 1.1), rng.uniform(-0.06, 0.06)
    v = (v * light - 0.5) * contrast + 0.5 + brightness
    v += rng.standard_normal((H2, W2), dtype=np.float32) * np.float32(rng.uniform(0.004, 0.03))
    img = Image.fromarray((np.clip(v, 0, 1) * 255 + 0.5).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(rng.integers(35, 96)))
    img = Image.open(io.BytesIO(buf.getvalue()))
    img = img.resize((config.IMG_W, config.IMG_H), Image.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def make_page(seed, label, strength=None):
    """Изображение uint8 IMG_H x IMG_W и сила дефекта для образца с данным seed."""
    rng = np.random.default_rng(seed)
    name = config.CLASSES[label]
    if strength is None:
        strength = 0.0 if name == "normal" else float(rng.uniform(config.STRENGTH_MIN, config.STRENGTH_MAX))
    else:
        rng.uniform(0, 1)
    t = (strength - config.STRENGTH_MIN) / (config.STRENGTH_MAX - config.STRENGTH_MIN)
    D = draw_content(rng)
    if name == "ghosting":
        D = add_ghost(D, rng, t)
    elif name == "smear":
        D = add_smear(D, rng, t)
    density = np.float32(rng.uniform(0.8, 1.0))
    if name == "faded":
        g = column_profile(rng, W2) if rng.random() < 0.4 else np.ones(W2, np.float32)
        density = density * (1.0 - 0.6 * strength * g)[None, :]
    R = 1.0 - D * density
    if name == "background":
        R = add_background(R, rng, t)
    elif name == "vertical_line":
        R = add_vertical_lines(R, rng, t)
    elif name == "repeating":
        R = add_repeating(R, rng, t)
    if rng.random() < 0.4:
        R = add_specks(R, rng, int(rng.integers(1, 4)), 0.15, 0.5)
    return scan(R, rng), strength


def sample(split, index):
    """Образец index выборки split: (изображение, метка, сила, seed)."""
    seed = config.SPLIT_SEED[split] + index
    label = index % config.NUM_CLASSES
    img, strength = make_page(seed, label)
    return img, label, strength, seed


def image_hash(img):
    return hashlib.md5(img.tobytes()).hexdigest()


def _sample_job(job):
    split, index = job
    img, label, strength, seed = sample(split, index)
    return index, img, label, strength, seed


def split_size(split, per_class=None):
    per_class = per_class or config.SPLIT_SIZES[split]
    return per_class * config.NUM_CLASSES


def generate_split(split, workers, per_class=None, out_dir=config.DATA_DIR):
    n = split_size(split, per_class)
    x = np.zeros((n, config.IMG_H, config.IMG_W), np.uint8)
    y = np.zeros(n, np.int64)
    rows = []
    start = time.time()
    jobs = [(split, i) for i in range(n)]
    if workers > 1:
        with get_context("spawn").Pool(workers) as pool:
            results = pool.imap(_sample_job, jobs, chunksize=32)
            for index, img, label, strength, seed in results:
                x[index], y[index] = img, label
                rows.append((index, seed, config.CLASSES[label], round(strength, 4), image_hash(img)))
    else:
        for job in jobs:
            index, img, label, strength, seed = _sample_job(job)
            x[index], y[index] = img, label
            rows.append((index, seed, config.CLASSES[label], round(strength, 4), image_hash(img)))
    elapsed = time.time() - start
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "%s_x.npy" % split), x)
    np.save(os.path.join(out_dir, "%s_y.npy" % split), y)
    with open(os.path.join(out_dir, "%s_meta.csv" % split), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "seed", "class", "strength", "md5"])
        writer.writerows(sorted(rows))
    print("%s: %d изображений за %.1f с (%.0f изобр./с, процессов %d)" % (split, n, elapsed, n / elapsed, workers))
    return elapsed


def save_samples(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    strengths = [0.25, 0.4, 0.55, 0.7, 0.85, 1.0]
    fig, axes = plt.subplots(len(config.CLASSES), len(strengths), figsize=(12, 27))
    for r, name in enumerate(config.CLASSES):
        for c, s in enumerate(strengths):
            seed = config.SPLIT_SEED["samples"] + r * 100 + c
            img, _ = make_page(seed, r, None if name == "normal" else s)
            ax = axes[r, c]
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            title = config.CLASS_NAMES[name] if name == "normal" else "%s\ns = %s" % (config.CLASS_NAMES[name],
                                                                                    ("%.2f" % s).replace(".", ","))
            ax.set_title(title, fontsize=9)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print("сетка примеров:", path)


def write_hash_reference(path, count):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "index", "seed", "md5"])
        for split in ["train", "val", "test"]:
            for i in range(count):
                img, _, _, seed = sample(split, i)
                writer.writerow([split, i, seed, image_hash(img)])
    print("эталон хешей:", path)


def check_hashes(reference, out_path):
    rows, same = [], 0
    with open(reference, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            img, _, _, seed = sample(row["split"], int(row["index"]))
            match = image_hash(img) == row["md5"]
            same += match
            rows.append([row["split"], row["index"], seed, row["md5"], image_hash(img), int(match)])
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "index", "seed", "md5_reference", "md5_here", "match"])
        writer.writerows(rows)
    print("совпало хешей: %d из %d" % (same, len(rows)))
    return same, len(rows)


def main():
    parser = argparse.ArgumentParser(description="Генератор синтетических тестовых страниц")
    parser.add_argument("--split", choices=["train", "val", "test", "all"])
    parser.add_argument("--per-class", type=int, default=None, help="изображений на класс (по умолчанию из config.py)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--out", default=config.DATA_DIR)
    parser.add_argument("--samples", action="store_true", help="сохранить сетку примеров")
    parser.add_argument("--samples-path", default=os.path.join(config.RESULTS_DIR, "figures", "samples.png"))
    parser.add_argument("--hash-reference", default=None, help="записать эталон хешей первых образцов")
    parser.add_argument("--hash-count", type=int, default=50)
    parser.add_argument("--check-hashes", default=None, help="сверить хеши с эталоном")
    parser.add_argument("--check-out", default=os.path.join(config.RESULTS_DIR, "hash_check.csv"))
    args = parser.parse_args()

    if args.samples:
        save_samples(args.samples_path)
    if args.hash_reference:
        write_hash_reference(args.hash_reference, args.hash_count)
    if args.check_hashes:
        check_hashes(args.check_hashes, args.check_out)
    if args.split:
        splits = ["train", "val", "test"] if args.split == "all" else [args.split]
        for split in splits:
            generate_split(split, args.workers, args.per_class, args.out)


if __name__ == "__main__":
    main()
