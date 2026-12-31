#!/usr/bin/env bash
# Real R0/R1 pretraining on 2x T4, ~1B FineWeb-Edu tokens, chained across Kaggle sessions.
# Usage (from the laptop, see kaggle/README.md):  kaggle/pretrain_session.sh <r0|r1> <session>
#   session 1 starts fresh; session k resumes from the newest checkpoint of session k-1.
# Each session stops itself after MAX_MIN minutes, saves a checkpoint into its output and exits,
# so the output is kept (a session killed at Kaggle's 12 h limit may lose it).
set -euo pipefail
export PYTHONUNBUFFERED=1
run="${1:?run: r0 or r1}"
session="${2:?session number}"

# ---- the experiment (identical for r0 and r1 except the architecture) ----
STEPS=1900          # 1900 x 524,288 tokens = 996M tokens, just under one epoch of the train split
ACCUM=32            # 8 seqs x 1024 tokens x 2 GPUs x 32 = 524,288 tokens per optimizer step
MAX_MIN=630         # 10.5 h of training per session, leaving time for setup and saving
common=(--tokenizer-name gpt2 --train-file-name fineweb_edu_1m.txt --train-split 0.99 --seed 42
        --hidden-size 768 --n-layer 12 --n-head 12 --block-size 1024 --minibatch-size 8
        --grad-accum-steps "$ACCUM" --max-steps "$STEPS" --learning-rate 6e-4 --warmup-steps 100
        --lr-scheduler cosine --min-lr-ratio 0.1 --weight-decay 0.1 --grad-clip 1.0 --use-amp
        --log-interval 10 --eval-iters 50 --save-interval 100 --keep-last-checkpoints 2 --max-session-minutes "$MAX_MIN"
        --use-wandb --wandb-project nanoqwen --wandb-run-name "$run-1b" --wandb-run-id "nanoqwen-$run-1b-v1"
        --wandb-resume allow)
case "$run" in
  r0) arch=(--arch gpt2) ;;
  r1) arch=(--arch qwen3 --n-kv-head 6 --head-dim 64) ;;
  *) echo "ERROR: run must be r0 or r1"; exit 1 ;;
esac

python -m nanoqwen.train -h | grep -q -- "--grad-clip" \
  || { echo "ERROR: train.py has no --grad-clip yet (task C); not starting a 10 h run without it"; exit 1; }
[ "${WANDB_MODE:-}" = online ] || echo "WARNING: W&B is offline (launch with WANDB_ONLINE=1 to track live)"

echo "[$(date +%T)] data"
cache_bin="$(find /kaggle/input -name 'fineweb_edu_1m.full.tokens.bin' 2>/dev/null | head -1 || true)"
[ -n "$cache_bin" ] || { echo "ERROR: attach the token cache (KAGGLE_KERNELS=<user>/nanoqwen-gpt2-cache)"; exit 1; }
src="$(find /kaggle/input -name fineweb_edu.txt 2>/dev/null | head -1 || true)"
[ -n "$src" ] || { echo "ERROR: attach the dataset holding fineweb_edu.txt"; exit 1; }
mkdir -p data
head -n 1000000 "$src" > data/fineweb_edu_1m.txt   # data.py needs the text file; tokens come from the cache

resume=()
if [ "$session" -gt 1 ]; then
  # Newest complete checkpoint: a save cut off mid-write (e.g. full disk) is not a valid zip.
  prev="$(find /kaggle/input -path "*nanoqwen-$run-s$((session - 1))*" -name 'train_step_*.pt' 2>/dev/null | sort -r \
    | python -c "import sys, zipfile; print(next((p for p in sys.stdin.read().split() if zipfile.is_zipfile(p)), ''))")"
  [ -n "$prev" ] || { echo "ERROR: no checkpoint from session $((session - 1)) attached"; exit 1; }
  echo "resume from $prev"
  resume=(--resume-from "$prev")
fi

ckpt="$NANOQWEN_OUT/ckpt"
echo "[$(date +%T)] train $run session $session"
timeout 690m torchrun --standalone --nproc_per_node=2 -m nanoqwen.train "${arch[@]}" "${common[@]}" \
  --token-cache-dir "$(dirname "$cache_bin")" --checkpoint-dir "$ckpt" "${resume[@]}"

# Keep only the newest checkpoint in the output (each is 1.15 GB; the output limit is 20 GB).
# train.py already keeps the last 2 while running (--keep-last-checkpoints).
ls -1 "$ckpt"/train_step_*.pt | sort | head -n -1 | xargs -r rm -f
ls -lh "$ckpt"
echo "[$(date +%T)] == done =="
