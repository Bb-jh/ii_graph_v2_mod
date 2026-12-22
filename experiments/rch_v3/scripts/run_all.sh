#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ "${1:-}" == "--foreground" ]]; then
    shift
    for stage in prepare_data build_teacher train_tokenizer generate_sid train_recommender evaluate; do
        python -u "scripts/${stage}.py" "$@"
    done
else
    if [[ "${1:-}" != "--config" || -z "${2:-}" ]]; then
        echo "Usage: scripts/run_all.sh --config configs/industrial.yaml [--gpu 0]" >&2
        exit 2
    fi
    mkdir -p results/logs
    log=$(mktemp "results/logs/$(basename "${2}" .yaml).XXXXXX.log")
    nohup bash scripts/run_all.sh --foreground "$@" >"$log" 2>&1 </dev/null &
    printf 'PID %s\nLog %s\n' "$!" "$log"
fi
