#!/usr/bin/env bash
# Run from the repository root with the project environment activated.
set -euo pipefail
dir=experiments/EXP-DSQ
mkdir -p "$dir/artifacts"
exec 9>"$dir/artifacts/midpoint-v1.lock"
flock -n 9 || exit 1
seed=${1:-0}
for variant in baseline 0 0.25; do
    args=(--alpha "$variant")
    if [[ $variant == baseline ]]; then args=(--baseline); fi
    python -u "$dir/run.py" --formula midpoint "${args[@]}" --data-root "${DATA_ROOT:-data}" \
        --bits 2 --seed "$seed" --split-seed 0 --epochs 15 --workers 4 --device cuda
done
