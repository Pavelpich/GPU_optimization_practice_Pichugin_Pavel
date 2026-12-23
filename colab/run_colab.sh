#!/bin/bash
# Стенд C: Google Colab, NVIDIA T4. Запускается из ноутбука colab_t4.ipynb.
cd "$(dirname "$0")/.." || exit 1
PY=python3
EPOCHS="${EPOCHS:-10}"
PAUSE="${PAUSE:-10}"
MINUTES="${MINUTES:-10}"
mkdir -p logs/stages results/figures

stage() {
    name="$1"
    shift
    if [ -f "logs/stages/$name.done" ]; then
        echo "--- $name: уже выполнен, пропуск"
        return 0
    fi
    echo "=== $(date '+%H:%M:%S') начало: $name"
    if "$@"; then
        touch "logs/stages/$name.done"
    else
        echo "!!! ошибка на этапе $name, продолжаю"
    fi
}

best_dir() {
    "$PY" -c "from bench_quality import select_models; r = select_models('colab')[$1]; print(r['model_dir'] if r else '')"
}

stage env "$PY" env_info.py --stand colab --probe
stage data "$PY" generate.py --split all --workers "$(nproc)"
stage hashes "$PY" generate.py --check-hashes results/hash_ref_container.csv --check-out results/hash_check_colab.csv
stage train_ladder "$PY" bench_train.py --stand colab --gpu cuda --pause "$PAUSE"
stage profile "$PY" profile_steps.py --stand colab --device cuda
stage quality "$PY" bench_quality.py --stand colab --device cuda --epochs "$EPOCHS" --pause "$PAUSE" --no-q5
RESNET="$(best_dir 0)"
LIGHT="$(best_dir 1)"
if [ -n "$RESNET" ]; then
    stage export_resnet "$PY" export.py --checkpoint "$RESNET/model.pt" --out exports/colab/resnet18 --stand colab
    stage infer_resnet "$PY" infer_bench.py --stand colab --platform cuda --checkpoint "$RESNET/model.pt" \
        --exports exports/colab/resnet18 --pause "$PAUSE"
fi
if [ -n "$LIGHT" ]; then
    stage export_light "$PY" export.py --checkpoint "$LIGHT/model.pt" --out exports/colab/light --stand colab
    stage infer_light "$PY" infer_bench.py --stand colab --platform cuda --checkpoint "$LIGHT/model.pt" \
        --exports exports/colab/light --pause "$PAUSE" --variants torch_cpu_fp32,torch_cuda_fp32,torch_cuda_fp16,ort_cpu_int8,ort_cuda_fp32
fi
stage stability "$PY" bench_stability.py --stand colab --device cuda --minutes "$MINUTES" --pause "$PAUSE" --cooldown 60
stage figures "$PY" make_figures.py --stand colab
zip -qr results_colab.zip results logs -x "*.npy" && echo "архив: results_colab.zip"
