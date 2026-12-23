#!/bin/bash
# Стенд B: Linux-контейнер, только CPU, 2 потока. Распознавание моделями, обученными на Mac.
# Нужны: models/mac/<лучшая модель>/model.pt, exports/mac/<модель>/*.onnx и *.pt, data/test_x.npy, data/test_y.npy
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-python3}"
RESNET="${RESNET:?укажите RESNET=models/mac/<папка лучшей resnet18>}"
LIGHT="${LIGHT:-}"
"$PY" env_info.py --stand container
"$PY" infer_bench.py --stand container --platform cpu --threads 2 --checkpoint "$RESNET/model.pt" \
    --exports exports/mac/resnet18 --pause 10 --iters 100
if [ -n "$LIGHT" ]; then
    "$PY" infer_bench.py --stand container --platform cpu --threads 2 --checkpoint "$LIGHT/model.pt" \
        --exports exports/mac/light --pause 10 --iters 100
fi
MODEL_PATH=exports/mac/resnet18/resnet18_int8.onnx THREADS=2 "$PY" app_check.py --stand container --count 200
"$PY" make_figures.py --stand container
