#!/usr/bin/env bash
# Keeps a scratch 1B run going until it really reaches the target step.
#
#   MODE=chat      chat fine-tune   (scratch_transformer/training/finetune_1b.py -> scratch-1b-chat)
#   MODE=pretrain  language pretrain (scratch_transformer/training/pretrain_1b.py -> scratch-1b)
#
# This box OOM-kills python when Chrome/other apps spike memory (the kernel
# marks terminal-spawned processes oom_score_adj=200, so ours dies first).
# A single pass used to die silently and leave the machine idle all night.
# This wrapper resumes from the last checkpoint and tries again, so at most
# SAVE_INTERVAL steps are lost per kill. It gives up after MAX_ATTEMPTS
# consecutive failures so a genuinely broken run cannot loop forever.
#
# Memory policy (added after the trainer kept losing to Chrome):
#   * START_MIN_MB   - do not launch a new attempt until this much RAM is free.
#   * PAUSE_BELOW_MB - kill the attempt (checkpoint is kept) once free RAM drops
#     below this, so the user's apps get the memory instead of the OOM killer.
#     0 disables the watchdog. It must be disabled here: the 4.03 GiB of fp32
#     weights alone drive MemAvailable to ~0 on this 7.5 GB box even while the
#     run is perfectly healthy, so any non-zero threshold fires a few dozen
#     steps into every attempt. That was the death loop that kept the run pinned
#     near step 320. The real safety net is oom_score_adj=1000 below: if the
#     kernel has to pick something to kill it takes the trainer, never Chrome.
# The 1B fp32 weights alone are 4.03 GiB, so this cannot run in ~2 GB; the gate
# exists to make it a polite background job, not a small one.
set -uo pipefail
cd "$(dirname "$0")/.."

MODE="${MODE:-pretrain}"
MAX_ATTEMPTS=12
# Politeness knobs: keep training out of the way of whatever the user is doing.
# Measured 2026-11-02 on this box: 8 threads = 8.7 tok/s, 12 threads = 8.4 tok/s
# (batch 2, seq 128), i.e. extra threads buy nothing when pages are the
# bottleneck; 8 leaves the desktop the rest of the cores at no throughput cost.
THREADS="${THREADS:-8}"
NICE_LEVEL="${NICE_LEVEL:-19}"
START_MIN_MB="${START_MIN_MB:-2500}"
# 0 = watchdog off; see the note above.
PAUSE_BELOW_MB="${PAUSE_BELOW_MB:-0}"
# cap glibc's per-thread arenas so freed buffers go back to the OS
export MALLOC_ARENA_MAX=2
export MALLOC_TRIM_THRESHOLD_=131072
# stop oneDNN/OpenMP from spawning more threads than we asked for
export OMP_NUM_THREADS="$THREADS"

case "$MODE" in
  pretrain)
    # Video-inspired Common Pile sample, built from data/common-pile-mix by
    # data_preparation/build_common_pile_laptop_sample.py.
    OUT="${OUT:-checkpoints/scratch/scratch-1b-all}"
    LOG=logs/pretrain_1b_all.log
    SCRIPT=scratch_transformer/training/pretrain_1b.py
    TRAIN_TEXT="${TRAIN_TEXT:-data/common-pile-mix-laptop/train.txt}"
    VAL_TEXT="${VAL_TEXT:-data/common-pile-mix-laptop/validation.txt}"
    # One full pass over data/pretrain-all: 15,631,162 tokens / 512 per step.
    TARGET="${TARGET:-30530}"
    SAVE_INTERVAL="${SAVE_INTERVAL:-50}"
    EVAL_INTERVAL="${EVAL_INTERVAL:-200}"
    EVAL_BATCHES="${EVAL_BATCHES:-8}"  # 8 x 512 tokens is a stable estimate
    SEQ_LEN=128
    BATCH="${BATCH:-4}"
    LR="${LR:-1e-2}"                   # fresh run: same recipe as the 300-step run
    ;;
  chat)
    OUT=checkpoints/scratch/scratch-1b-chat
    LOG=logs/sft_1b.log
    SCRIPT=scratch_transformer/training/finetune_1b.py
    TRAIN_TEXT=""
    VAL_TEXT=""
    TARGET="${TARGET:-3000}"
    SAVE_INTERVAL="${SAVE_INTERVAL:-25}"
    EVAL_INTERVAL="${EVAL_INTERVAL:-50}"
    EVAL_BATCHES="${EVAL_BATCHES:-16}" # was 4 -> every validation number was noise
    SEQ_LEN=224
    BATCH=1
    LR="${LR:-5e-4}"
    ;;
  *)
    echo "MODE must be 'pretrain' or 'chat' (got '$MODE')" >&2
    exit 2
    ;;
esac

# Resolve an interpreter that can import torch, even when this runs from a
# rebooted shell whose PATH no longer has the venv (that broke the last restart).
PY="${PY:-}"
if [ -z "$PY" ]; then
  for candidate in python3 /home/player6/venv/bin/python3 ../.venv/bin/python3 .venv/bin/python3; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c "import torch" >/dev/null 2>&1; then
      PY="$candidate"; break
    fi
  done
fi
[ -n "$PY" ] || { echo "no python with torch found" >&2; exit 1; }

if [ "$MODE" = pretrain ] && { [ ! -f "$TRAIN_TEXT" ] || [ ! -f "$VAL_TEXT" ]; }; then
  echo "Missing Common Pile laptop sample. Run: $PY data_preparation/build_common_pile_laptop_sample.py" >&2
  exit 1
fi

log() { echo "=== $(date '+%Y-%m-%d %H:%M:%S') mode=$MODE $*" >> "$STATUS"; }
STATUS=logs/train_status.log

avail_mb() { awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo; }

current_step() {
  # mmap keeps this read cheap: a plain torch.load would pull 4.1 GB into RAM.
  [ -f "$OUT/latest.pt" ] || { echo 0; return; }
  "$PY" - "$OUT/latest.pt" <<'EOF' 2>/dev/null
import sys, torch
print(int(torch.load(sys.argv[1], map_location="cpu", weights_only=True, mmap=True).get("step", 0)))
EOF
}

# Runs in the background next to the trainer and stops it before the kernel
# has to choose something to kill.
watch_memory() {
  local pid="$1"
  while kill -0 "$pid" 2>/dev/null; do
    local avail
    avail="$(avail_mb)"
    if [ "$avail" -lt "$PAUSE_BELOW_MB" ]; then
      log "free RAM ${avail}M < ${PAUSE_BELOW_MB}M; stopping trainer to protect other apps"
      kill -TERM "$pid" 2>/dev/null
      for _ in $(seq 20); do
        kill -0 "$pid" 2>/dev/null || return 0
        sleep 1
      done
      kill -KILL "$pid" 2>/dev/null
      return 0
    fi
    sleep 10
  done
}

attempt=0
while :; do
  step="$(current_step)"
  step="${step:-0}"
  [ "$step" -ge "$TARGET" ] && { log "reached step $step (>= $TARGET); all training complete"; break; }

  if [ "$attempt" -ge "$MAX_ATTEMPTS" ]; then
    log "GIVING UP after $MAX_ATTEMPTS attempts at step $step"
    break
  fi

  # Wait for the box to have room before touching it.
  while :; do
    avail="$(avail_mb)"
    [ "$avail" -ge "$START_MIN_MB" ] && break
    log "waiting for RAM: ${avail}M free, need ${START_MIN_MB}M"
    sleep 120
    step="$(current_step)"; step="${step:-0}"
    [ "$step" -ge "$TARGET" ] && break 2
  done

  RESUME_ARGS=()
  [ -f "$OUT/latest.pt" ] && RESUME_ARGS=(--resume "$OUT/latest.pt")
  DATA_ARGS=()
  [ -n "$TRAIN_TEXT" ] && DATA_ARGS=(--train-text "$TRAIN_TEXT" --validation-text "$VAL_TEXT")

  attempt=$((attempt + 1))
  log "attempt $attempt/$MAX_ATTEMPTS: resuming from step $step -> $TARGET (threads $THREADS, nice $NICE_LEVEL, $(avail_mb)M free)"
  step_before="$step"

  # NOTE: comments must never go inside the backslash-continued command below.
  # nice 19 + idle I/O priority: the trainer only gets CPU the rest of the
  # desktop does not want, so Chrome stays responsive during the day.
  nice -n "$NICE_LEVEL" ionice -c3 "$PY" -u "$SCRIPT" \
    "${RESUME_ARGS[@]}" \
    "${DATA_ARGS[@]}" \
    --output "$OUT" \
    --steps "$TARGET" \
    --seq-len "$SEQ_LEN" --batch-size "$BATCH" --learning-rate "$LR" \
    --threads "$THREADS" \
    --save-interval "$SAVE_INTERVAL" \
    --eval-interval "$EVAL_INTERVAL" \
    --eval-batches "$EVAL_BATCHES" \
    >> "$LOG" 2>&1 &
  trainer=$!
  # Make the trainer the kernel's first choice if memory ever runs out, so an
  # OOM kill costs at most SAVE_INTERVAL steps instead of closing the user's apps.
  echo 1000 > "/proc/$trainer/oom_score_adj" 2>/dev/null || true
  watch_memory "$trainer" &
  watchdog=$!

  wait "$trainer"
  code=$?
  kill "$watchdog" 2>/dev/null
  wait "$watchdog" 2>/dev/null

  step="$(current_step)"
  step="${step:-0}"
  log "attempt $attempt exited with code $code at step $step"

  [ "$code" -eq 0 ] && [ "$step" -ge "$TARGET" ] && break

  # Real progress means the previous kills were the kernel reclaiming memory,
  # not a broken run: don't let a busy day burn through MAX_ATTEMPTS.
  if [ "$step" -gt "$step_before" ]; then
    log "progress $step_before -> $step; resetting attempt counter"
    attempt=0
  fi

  # Don't hammer a box that is under pressure: let other apps settle first.
  sleep 120
done

log "training supervisor finished"