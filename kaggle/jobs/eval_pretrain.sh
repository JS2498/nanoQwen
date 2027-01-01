#!/usr/bin/env bash
# Val loss / bpb on the training val windows, HellaSwag acc_norm and two text samples,
# for each named run's final checkpoint; the name gpt2-hf evaluates real GPT-2 124M (reference).
# Usage (from the laptop; attach the token cache, the FineWeb-Edu dataset and each run's last session):
#   KAGGLE_KERNELS="jayanths21/nanoqwen-gpt2-cache,jayanths21/nanoqwen-r0-s2" KAGGLE_DATASETS=jayanths21/fineweb-edu \
#   KAGGLE_SLUG=nanoqwen-eval-pretrain JOB_ARGS="gpt2-hf r0" kaggle/launch.sh eval_pretrain
# With KAGGLE_GPU=0 it runs on CPU (no GPU quota; fp32 instead of fp16 autocast, several times slower).
set -euo pipefail
export PYTHONUNBUFFERED=1
runs=("$@")
[ "${#runs[@]}" -gt 0 ] || { echo "ERROR: name the runs to evaluate, e.g. gpt2-hf r0 r1"; exit 1; }

cache_bin="$(find /kaggle/input -name 'fineweb_edu_1m.full.tokens.bin' 2>/dev/null | head -1 || true)"
[ -n "$cache_bin" ] || { echo "ERROR: attach the token cache"; exit 1; }
src="$(find /kaggle/input -name fineweb_edu.txt 2>/dev/null | head -1 || true)"
[ -n "$src" ] || { echo "ERROR: attach the dataset holding fineweb_edu.txt"; exit 1; }
mkdir -p data
head -n 1000000 "$src" > data/fineweb_edu_1m.txt   # same text file (and so the same val split) as pretraining
eval_args=(--token-cache-dir "$(dirname "$cache_bin")")

for run in "${runs[@]}"; do
  if [ "$run" = gpt2-hf ]; then
    echo "[$(date +%T)] gpt2-hf"
    python -m nanoqwen.eval_checkpoint --hf-gpt2 "${eval_args[@]}" 2>&1 | tee "$NANOQWEN_OUT/eval_gpt2-hf.log"
    continue
  fi
  ckpt="$(find /kaggle/input -path "*nanoqwen-$run-s*" -name 'train_step_*.pt' 2>/dev/null | sort | tail -1 || true)"
  [ -n "$ckpt" ] || { echo "ERROR: no checkpoint for $run attached"; exit 1; }
  echo "[$(date +%T)] $run: $ckpt"
  python -m nanoqwen.eval_checkpoint --checkpoint "$ckpt" "${eval_args[@]}" 2>&1 | tee "$NANOQWEN_OUT/eval_$run.log"
done
grep -h -E "^(RESULT|SAMPLE)" "$NANOQWEN_OUT"/eval_*.log
echo "[$(date +%T)] == done =="
