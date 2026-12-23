#!/bin/bash
# Полный замер на Mac (стенд A). Запуск из Терминала:
#   bash ~/practice2/GPU_optimization_practice_Pichugin_Pavel/mac/run_all.sh
# Этапы, завершённые раньше, при повторном запуске пропускаются (метки в logs/stages).

REPO="$(cd "$(dirname "$0")/.." && pwd)"
VENV="$(dirname "$REPO")/.venv"
PY="$VENV/bin/python"
EPOCHS="${EPOCHS:-10}"
PAUSE="${PAUSE:-60}"
MINUTES="${MINUTES:-10}"

# не давать Mac засыпать на время замеров
if [ -z "$UNDER_CAFFEINATE" ]; then
    export UNDER_CAFFEINATE=1
    exec caffeinate -i -s /bin/bash "$0" "$@"
fi

cd "$REPO" || exit 1
mkdir -p logs/stages results/figures
LOG="logs/run_all_mac.log"

stage() {
    name="$1"
    shift
    if [ -f "logs/stages/$name.done" ]; then
        echo "--- $name: уже выполнен, пропуск"
        return 0
    fi
    echo "=== $(date '+%Y-%m-%d %H:%M:%S') начало: $name"
    if "$@"; then
        touch "logs/stages/$name.done"
        echo "=== $(date '+%Y-%m-%d %H:%M:%S') готово: $name"
    else
        echo "!!! $(date '+%Y-%m-%d %H:%M:%S') ошибка на этапе $name, продолжаю со следующего"
    fi
}

best_dir() {
    "$PY" -c "from bench_quality import select_models; r = select_models('mac')[$1]; print(r['model_dir'] if r else '')"
}

main() {
    echo "### полный замер на Mac, $(date '+%Y-%m-%d %H:%M:%S')"
    if [ ! -f "logs/stages/setup.done" ] || [ ! -x "$PY" ]; then
        /bin/bash "$REPO/mac/setup_mac.sh" && [ -x "$PY" ] && touch logs/stages/setup.done
    fi
    if [ ! -x "$PY" ]; then
        echo "Окружение $VENV не создано, см. logs/setup_mac.log"
        return 1
    fi
    pmset -g batt | grep -q "AC Power" || echo "ВНИМАНИЕ: Mac работает от батареи, подключите зарядку"
    pmset -g | grep -q "lowpowermode *1" && echo "ВНИМАНИЕ: включён режим энергосбережения, выключите его"

    stage env "$PY" env_info.py --stand mac --probe
    stage data "$PY" generate.py --split all --workers 8
    stage hashes "$PY" generate.py --check-hashes results/hash_ref_container.csv --check-out results/hash_check_mac.csv
    stage samples "$PY" generate.py --samples
    stage train_ladder "$PY" bench_train.py --stand mac --gpu mps --pause "$PAUSE"
    stage profile "$PY" profile_steps.py --stand mac --device mps
    stage quality "$PY" bench_quality.py --stand mac --device mps --epochs "$EPOCHS" --pause "$PAUSE"

    RESNET="$(best_dir 0)"
    LIGHT="$(best_dir 1)"
    echo "лучшие модели: $RESNET и $LIGHT"
    if [ -n "$RESNET" ]; then
        stage export_resnet "$PY" export.py --checkpoint "$RESNET/model.pt" --out exports/mac/resnet18 --stand mac --coreml
        mkdir -p deploy
        cp exports/mac/resnet18/resnet18_int8.onnx deploy/resnet18_int8.onnx 2>/dev/null
        cp exports/mac/resnet18/resnet18_fp32.onnx deploy/resnet18_fp32.onnx 2>/dev/null
        stage infer_resnet "$PY" infer_bench.py --stand mac --platform mac --checkpoint "$RESNET/model.pt" \
            --exports exports/mac/resnet18 --pause "$PAUSE"
    fi
    if [ -n "$LIGHT" ]; then
        stage export_light "$PY" export.py --checkpoint "$LIGHT/model.pt" --out exports/mac/light --stand mac --coreml
        stage infer_light "$PY" infer_bench.py --stand mac --platform mac_light --checkpoint "$LIGHT/model.pt" \
            --exports exports/mac/light --pause "$PAUSE"
    fi
    if [ -n "$RESNET" ]; then
        stage infer_resnet_reverse "$PY" infer_bench.py --stand mac --platform mac --checkpoint "$RESNET/model.pt" \
            --exports exports/mac/resnet18 --pause "$PAUSE" --reverse \
            --variants torch_cpu_fp32,torch_mps_fp32,torch_mps_fp16,ort_cpu_int8,coreml_fp16_all
    fi
    stage stability "$PY" bench_stability.py --stand mac --device mps --minutes "$MINUTES" --pause "$PAUSE"
    stage figures "$PY" make_figures.py --stand mac
    echo "### $(date '+%Y-%m-%d %H:%M:%S') замер завершён. Окно с powermetrics можно закрыть (Ctrl+C)."
    touch logs/stages/ALL.done
}

main 2>&1 | tee -a "$LOG"
