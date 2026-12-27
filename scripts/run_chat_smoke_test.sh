#!/usr/bin/env bash
# Waits for every fine-tune process to finish, then asks the chat model a few
# fixed questions and writes the raw replies to logs/chat_sample.log.
# This needs exclusive RAM, so it must never run while the trainer is alive.
set -uo pipefail
cd "$(dirname "$0")/.."

OUT=logs/chat_sample.log
MODEL=checkpoints/scratch/scratch-1b-chat/latest.pt

{
  echo "=== waiting for all training to stop before sampling (RAM is exclusive)"
  # Wait for the trainer AND the supervisor: the supervisor stays alive between
  # passes, so sampling while only the trainer is gone would race into the next
  # pass and OOM the box.
  while pgrep -f "python3 -u scratch_transformer/training/finetune_1b.py" > /dev/null 2>&1 || \
        pgrep -f "supervise_chat_finetune.sh" > /dev/null 2>&1; do
    sleep 120
  done
} >> "$OUT" 2>&1

{
  echo "=== $(date) training idle; sampling from $MODEL"
  printf 'hi\nhow are you\nwhat are you\nmy name is sam\nwhat is 2 + 2\ntell me a joke\nbye\n/exit\n' | \
    python3 scratch_transformer/chat/interactive_chat.py \
      --model "$MODEL" --threads 8 --no-knowledge --no-relevance-filter --max-new-tokens 60
  echo "=== sampling finished $(date) with exit $?"
} >> "$OUT" 2>&1
