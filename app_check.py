"""Проверка веб-страницы: отправить N изображений тестовой выборки через /api/predict и замерить время.

Пример: python app_check.py --stand container --count 200
"""
import argparse
import csv
import io
import os
import sys
import time

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

import config


def main():
    p = argparse.ArgumentParser(description="Проверка веб-страницы прототипа")
    p.add_argument("--stand", default="container")
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--data-dir", default=config.DATA_DIR)
    p.add_argument("--results", default=config.RESULTS_DIR)
    args = p.parse_args()
    os.environ.setdefault("LOG_PATH", os.path.join("logs", "requests_check.csv"))
    import app

    client = TestClient(app.app)
    assert client.get("/").status_code == 200
    x = np.load(os.path.join(args.data_dir, "test_x.npy"), mmap_mode="r")
    y = np.load(os.path.join(args.data_dir, "test_y.npy"))
    rng = np.random.default_rng(0)
    idx = rng.choice(len(x), size=min(args.count, len(x)), replace=False)
    times, model_ms, correct = [], [], 0
    for i in idx:
        buf = io.BytesIO()
        Image.fromarray(np.asarray(x[i])).save(buf, format="PNG")
        start = time.perf_counter()
        r = client.post("/api/predict", files={"file": ("page.png", buf.getvalue(), "image/png")})
        times.append((time.perf_counter() - start) * 1000)
        data = r.json()
        model_ms.append(data["time_ms"])
        correct += data["class"] == config.CLASSES[y[i]]
    html = client.post("/predict", files={"file": ("page.png", buf.getvalue(), "image/png")})
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    row = {"stand": args.stand, "model": os.path.basename(app.MODEL_PATH), "threads": app.THREADS,
           "rss_peak_mb": round(peak / 2**20 if sys.platform == "darwin" else peak / 2**10, 1),
           "requests": len(idx), "accuracy": round(correct / len(idx), 4),
           "request_ms_p50": round(float(np.percentile(times, 50)), 2),
           "request_ms_p95": round(float(np.percentile(times, 95)), 2),
           "model_ms_p50": round(float(np.percentile(model_ms, 50)), 2),
           "html_page_ok": int(html.status_code == 200 and "Рекомендация" in html.text)}
    path = os.path.join(args.results, "app_check_%s.csv" % args.stand)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    print(row)


if __name__ == "__main__":
    main()
