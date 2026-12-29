#!/usr/bin/env bash
# HellaSwag acc_norm on the full validation split (10,042 items).
# Baselines: real GPT-2 124M through our loader (expect ~0.295) and an untrained GPT-2 (~0.25).
#   kaggle/launch.sh hellaswag
set -euo pipefail
export PYTHONUNBUFFERED=1
for model in gpt2-hf random-gpt2; do
  echo "[$(date +%T)] $model"
  timeout 60m python -m nanoqwen.eval_hellaswag --model "$model" 2>&1 | tee "$NANOQWEN_OUT/hellaswag_$model.log"
done
echo "[$(date +%T)] == done =="
