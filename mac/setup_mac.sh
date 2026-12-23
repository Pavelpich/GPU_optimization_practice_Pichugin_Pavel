#!/bin/bash
REPO="$(cd "$(dirname "$0")/.." && pwd)"
VENV="$(dirname "$REPO")/.venv"
mkdir -p "$REPO/logs" "$REPO/results"
LOG="$REPO/logs/setup_mac.log"

find_python() {
    for c in python3.12 python3.13 python3.11 python3 \
             /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 \
             /opt/homebrew/bin/python3; do
        if command -v "$c" >/dev/null 2>&1; then
            v=$("$c" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null)
            case "$v" in
                3.10|3.11|3.12|3.13|3.14) echo "$c"; return 0 ;;
            esac
        fi
    done
    return 1
}

main() {
    echo "=== установка окружения $(date '+%Y-%m-%d %H:%M:%S')"
    PY=$(find_python)
    if [ -z "$PY" ]; then
        echo "ОШИБКА: не найден Python 3.10-3.14. Установите Python 3.12 с python.org и запустите скрипт снова."
        return 1
    fi
    echo "Python: $(command -v "$PY") $("$PY" --version 2>&1)"
    if [ ! -x "$VENV/bin/python" ]; then
        "$PY" -m venv "$VENV" || { echo "ОШИБКА: venv не создан"; return 1; }
    fi
    "$VENV/bin/python" -m pip install --upgrade pip
    "$VENV/bin/python" -m pip install -r "$REPO/mac/requirements-mac.in" || { echo "ОШИБКА: пакеты не установлены"; return 1; }
    "$VENV/bin/python" -m pip install coremltools || echo "ПРЕДУПРЕЖДЕНИЕ: coremltools не установлен"
    "$VENV/bin/python" -m pip freeze > "$REPO/results/pip_freeze_mac.txt"
    cd "$REPO" && "$VENV/bin/python" env_info.py --stand mac --probe
    mkdir -p "$REPO/logs/stages" && touch "$REPO/logs/stages/setup.done"
    echo "=== готово $(date '+%Y-%m-%d %H:%M:%S')"
}

main 2>&1 | tee -a "$LOG"
