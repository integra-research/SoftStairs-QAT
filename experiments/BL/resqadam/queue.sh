#!/usr/bin/env bash
# Run from the repository root in softstairs-qat. One GPU is visible.
set -eu
cd "$(dirname "$0")/../../.."
export PYTHONPATH=/workspace/data/bl/q3libs:/workspace/data/bl/libs
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
base=/workspace/data/bl/Qwen3-4B-Base
exec 9>/workspace/data/bl/resqadam.lock
flock -n 9 || exit 1
echo "$(date -Is) waiting for Qwen3 shards and at least 36 GiB free on the visible GPU"
while true; do
    uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader)
    [[ "$uuid" == GPU-* && "$uuid" != *$'\n'* ]] || exit 2
    [[ -z "${EXPECTED_GPU_UUID:-}" || "$uuid" == "$EXPECTED_GPU_UUID" ]] || exit 2
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    if [[ -s "$base/model-00003-of-00003.safetensors" && "$free" -ge 36864 ]]; then
        break
    fi
    sleep 60
done
echo "$(date -Is) starting"
exec .venv/bin/python -u experiments/BL/resqadam/run.py --device cuda
