#!/usr/bin/env bash
# Full 5.14B-token 1B pretraining on one desktop RTX 5090 (32 GB).
#
# Expected: ~4-6 days at 11-16k tokens/s.  The 32 GB of VRAM is the important
# part: fp32 weights + grads + fused AdamW state are ~17.4 GB, and gradient
# checkpointing keeps activations around 2-4 GB at this batch size.
#
# If CUDA runs out of memory:
#   * change --batch-size 4 to 2 and --grad-accum 4 to 8
#   * or add --optimizer torch (fused Adafactor, much smaller state)
#   * or drop --compile to save the compilation workspace
#
# Any extra arguments are passed through, e.g.:
#   ./scripts/train_1b_rtx5090.sh --batch-size 2 --grad-accum 8
#   COMPILE=0 ./scripts/train_1b_rtx5090.sh --tokens 163840 --save-interval 20 --eval-interval 20
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
COMPILE_ARGS=()
if [[ "${COMPILE:-1}" == "1" ]]; then
  COMPILE_ARGS+=(--compile)
fi

exec "$PYTHON" -u scratch_transformer/training/pretrain_1b.py \
  --device cuda \
  --optimizer adamw \
  --learning-rate 3e-4 \
  --weight-decay 0.1 \
  --grad-clip 1.0 \
  --amp --amp-dtype bf16 \
  --attention-backend auto \
  --seq-len 512 \
  --batch-size 4 \
  --grad-accum 4 \
  --grad-checkpointing \
  "${COMPILE_ARGS[@]}" \
  --tokens 5138943185 \
  --warmup 2000 \
  --save-interval 1000 \
  --eval-interval 1000 \
  --eval-batches 4 \
  --log-interval 20 \
  --output checkpoints/scratch/scratch-1b-common-pile-5090 \
  --resume auto \
  "$@"
