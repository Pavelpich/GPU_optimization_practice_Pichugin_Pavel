"""Веб-страница прототипа: загрузка скана тестовой страницы -> вид дефекта и рекомендация.

Запуск: uvicorn app:app --host 127.0.0.1 --port 8000
Модель по умолчанию: ONNX Runtime на CPU, INT8 (как для сервера пилота без видеокарты).
Переменные окружения: MODEL_PATH, THREADS, LOG_PATH.
"""
import csv
import hashlib
import html
import io
import os
import time
from datetime import datetime

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image

import config

MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join("deploy", "resnet18_int8.onnx"))
THREADS = int(os.environ.get("THREADS", "2"))
LOG_PATH = os.environ.get("LOG_PATH", os.path.join("logs", "requests.csv"))

app = FastAPI(title="Диагностика дефектов печати")
_session = None


def get_session():
    global _session
    if _session is None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = THREADS
        _session = ort.InferenceSession(MODEL_PATH, options, providers=["CPUExecutionProvider"])
    return _session


def prepare(data):
    img = Image.open(io.BytesIO(data)).convert("L")
    if img.width > img.height:
        img = img.rotate(90, expand=True)
    img = img.resize((config.IMG_W, config.IMG_H), Image.LANCZOS)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - config.PIXEL_MEAN) / config.PIXEL_STD
    return x[None, None].astype(np.float32)


def classify(data):
    start = time.perf_counter()
    logits = get_session().run(None, {"image": prepare(data)})[0][0]
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    elapsed_ms = (time.perf_counter() - start) * 1000
    order = np.argsort(-probs)
    top = [(config.CLASSES[i], float(probs[i])) for i in order[:3]]
    code = top[0][0]
    advice, remote = config.RECOMMENDATIONS[code]
    return {"class": code, "name": config.CLASS_NAMES[code], "confidence": top[0][1], "top3": top,
            "recommendation": advice, "remote": remote, "time_ms": elapsed_ms}


def write_log(digest, result):
    os.makedirs(os.path.dirname(LOG_PATH) or ".", exist_ok=True)
    new = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["datetime", "file_sha256", "class", "confidence", "time_ms"])
        writer.writerow([datetime.now().isoformat(timespec="seconds"), digest, result["class"],
                         round(result["confidence"], 4), round(result["time_ms"], 2)])


PAGE = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Диагностика дефектов печати</title>
<style>
body {{ font-family: -apple-system, Segoe UI, Arial, sans-serif; max-width: 720px; margin: 32px auto; padding: 0 16px; color: #222; }}
h1 {{ font-size: 22px; }} table {{ border-collapse: collapse; margin-top: 12px; }}
td, th {{ border: 1px solid #ccc; padding: 6px 10px; text-align: left; }}
.note {{ color: #666; font-size: 13px; margin-top: 24px; }} .box {{ background: #f5f5f5; padding: 12px 16px; margin-top: 16px; }}
</style></head><body>
<h1>Диагностика дефектов печати по тестовой странице</h1>
<form action="/predict" method="post" enctype="multipart/form-data">
<p>Скан или фото тестовой страницы (JPEG, PNG):</p>
<input type="file" name="file" accept="image/*" required> <button type="submit">Проверить</button>
</form>
{result}
<p class="note">Прототип. Модель обучена на синтетических изображениях, точность на реальных сканах не проверялась.
Таблица рекомендаций упрощена и требует подтверждения инженером сервисного центра.</p>
</body></html>"""


def result_block(result):
    rows = "".join("<tr><td>%s</td><td>%.1f %%</td></tr>" % (html.escape(config.CLASS_NAMES[c]), p * 100)
                   for c, p in result["top3"])
    return ("<div class='box'><p><b>%s</b>, уверенность %.1f %%</p><p>Рекомендация: %s</p>"
            "<p>Можно закрыть удаленно: %s</p><table><tr><th>Класс</th><th>Вероятность</th></tr>%s</table>"
            "<p>Время обработки: %.1f мс</p></div>") % (
        html.escape(result["name"]), result["confidence"] * 100, html.escape(result["recommendation"]),
        html.escape(result["remote"]), rows, result["time_ms"])


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE.format(result="")


@app.post("/predict", response_class=HTMLResponse)
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    try:
        result = classify(data)
    except Exception:
        return PAGE.format(result="<div class='box'>Не удалось прочитать изображение.</div>")
    write_log(hashlib.sha256(data).hexdigest(), result)
    return PAGE.format(result=result_block(result))


@app.post("/api/predict")
async def api_predict(file: UploadFile = File(...)):
    data = await file.read()
    result = classify(data)
    write_log(hashlib.sha256(data).hexdigest(), result)
    return result
