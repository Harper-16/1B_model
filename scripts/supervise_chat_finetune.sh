#!/usr/bin/env bash
# Overnight supervisor for the 1B chat fine-tune.
#
# Each pass resumes from the latest checkpoint and trains up to a higher total
# step count, so the model keeps improving all night on this single-CPU box.
# If a pass dies (e.g. OOM), the loop starts the next pass from the last saved
# checkpoint, so no more than 25 steps of work are ever lost.
set -uo pipefail
cd "$(dirname "$0")/.."

OUT=checkpoints/scratch/scratch-1b-chat
TARGETS=(600 1000 1500)

wait_for_trainer() {
  while pgrep -f "python3 -u scratch_transformer/training/finetune_1b.py" > /dev/null 2>&1; do
    sleep 60
  done
}

current_step() {
  python3 - "$OUT/latest.pt" <<'EOF' 2>/dev/null
import sys, torch
print(int(torch.load(sys.argv[1], map_location="cpu", weights_only=True).get("step", 0)))
EOF
}

for target in "${TARGETS[@]}"; do
  wait_for_trainer
  step="$(current_step)"
  step="${step:-0}"
  if [ -z "$step" ]; then step=0; fi
  if [ "$step" -ge "$target" ]; then
    echo "=== $(date) already at step $step >= $target, skipping" >> logs/sft_overnight.log
    continue
  fi
  echo "=== $(date) starting pass to $target steps (from step $step)" >> logs/sft_overnight.log
  python3 -u scratch_transformer/training/finetune_1b.py \
    --resume "$OUT/latest.pt" \
    --output "$OUT" \
    --steps "$target" \
    --seq-len 224 --batch-size 2 --learning-rate 3e-3 \
    --threads 12 --save-interval 25 --eval-interval 50 \
    >> logs/sft_1b.log 2>&1
  echo "=== $(date) pass to $target finished with exit $?" >> logs/sft_overnight.log
done

wait_for_trainer
echo "=== $(date) ALL OVERNIGHT PASSES DONE" >> logs/sft_overnight.log
cp -f "$OUT/latest.pt" "$OUT/final.pt" 2>>logs/sft_overnight.log
echo "=== $(date) final.pt updated" >> logs/sft_overnight.log
