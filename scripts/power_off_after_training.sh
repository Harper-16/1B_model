#!/usr/bin/env bash
# Powers the laptop off ONLY after training really reaches the target step.
#
# Earlier version had a dangerous bug: it powered off whenever the trainer
# happened to be idle, which fires after an OOM kill and would have shut the
# machine down mid-run. This one polls the checkpoint itself and refuses to
# power off unless the step count is really at the target.
set -uo pipefail
cd "$(dirname "$0")/.."

LOG=logs/shutdown.log
OUT=checkpoints/scratch/scratch-1b-chat
TARGET_STEP=1500
MAX_WAIT_MIN=1440   # hard safety stop after 24h so this can never wait forever

log() { echo "=== $(date '+%Y-%m-%d %H:%M:%S') $*" >> "$LOG"; }

step_now() {
  # mmap=True is essential here: a plain torch.load would pull the whole 4.1 GB
  # checkpoint into RAM on top of the running trainer and OOM-kill it.
  python3 - "$OUT/latest.pt" <<'EOF' 2>/dev/null
import sys, torch
print(int(torch.load(sys.argv[1], map_location="cpu", weights_only=True, mmap=True).get("step", 0)))
EOF
}

log "watcher started; will power off ONLY at step >= $TARGET_STEP (never before)"

started=$(date +%s)
while :; do
  step="$(step_now)"
  step="${step:-0}"

  if [ "$step" -ge "$TARGET_STEP" ]; then
    # Target hit. Now be sure nothing is still writing to disk.
    if ! pgrep -f "python3 -u scratch_transformer/training/finetune_1b.py" > /dev/null 2>&1 && \
       ! pgrep -f "supervise_training.sh" > /dev/null 2>&1; then
      log "step $step reached and trainer idle; letting the sampler finish"
      while pgrep -f "run_chat_smoke_test.sh" > /dev/null 2>&1 || \
            pgrep -f "interactive_chat.py" > /dev/null 2>&1; do
        sleep 60
      done
      sleep 120   # give the last checkpoint write time to hit the disk
      log "powering off now (target reached)"
      systemctl poweroff 2>> "$LOG" && exit 0
      sleep 5; systemctl poweroff --no-ask-password 2>> "$LOG" && exit 0
      sleep 5; loginctl poweroff 2>> "$LOG" && exit 0
      sleep 5; /usr/sbin/shutdown -h now 2>> "$LOG" && exit 0
      log "FAILED: no power-off method worked; machine left on"
      exit 1
    fi
    log "step $step reached but trainer still writing; waiting"
  fi

  elapsed=$(( ($(date +%s) - started) / 60 ))
  if [ "$elapsed" -ge "$MAX_WAIT_MIN" ]; then
    log "SAFETY STOP: waited ${elapsed}m, only at step $step; leaving machine ON"
    exit 1
  fi
  sleep 180
done
