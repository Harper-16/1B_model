#!/usr/bin/env bash
# Launch ~1B pretraining on this laptop with the tuned CPU settings.
#
# The defaults pin PyTorch to 8 threads on CPUs 0-7.  On the i5-1335U that is
# ~2-3x faster than using all 12 logical CPUs, because the six E-cores compete
# for the same memory bandwidth.
#
# Any extra arguments are passed straight through, e.g.:
#   ./scripts/train_1b_laptop.sh --steps 20 --seq-len 128 --attention-backend flash
#   ./scripts/train_1b_laptop.sh --device cuda --compile --amp
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-/home/player6/venv/bin/python3}"
THREADS="${THREADS:-8}"

export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export MALLOC_ARENA_MAX=2
export TOKENIZERS_PARALLELISM=false

# Functional-equivalence and flash-backend checks ran with this env; keeping
# it here means the numbers in the logs are reproducible.
exec taskset -c "0-$((THREADS - 1))" "$PYTHON" -u scratch_transformer/training/pretrain_1b.py \
  --threads "$THREADS" \
  --cpu-affinity none \
  --steps 1000 \
  --seq-len 256 \
  --batch-size 1 \
  --save-interval 25 \
  --eval-interval 25 \
  --log-interval 5 \
  --resume auto \
  "$@"
