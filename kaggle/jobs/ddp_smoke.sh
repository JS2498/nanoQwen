#!/usr/bin/env bash
# DDP check on 2x T4: R0 and R1, 50 steps each, same flags as smoke_r0_r1.sh plus torchrun.
# Pass: no hang, tokens/s about 2x the single-GPU smoke, loss falling, checkpoint written.
#   KAGGLE_DATASETS=jayanths21/fineweb-edu kaggle/launch.sh ddp_smoke
set -euo pipefail
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv

mkdir -p data
src="$(find /kaggle/input -name fineweb_edu.txt 2>/dev/null | head -1 || true)"
[ -n "$src" ] || { echo "ERROR: attach a dataset holding fineweb_edu.txt"; exit 1; }
head -n 20000 "$src" > data/fineweb_edu_20k.txt

common=(--tokenizer-name gpt2 --train-file-name fineweb_edu_20k.txt --seed 42
        --hidden-size 768 --n-layer 12 --n-head 12 --block-size 1024 --use-amp
        --max-steps 50 --minibatch-size 8 --log-interval 10 --save-interval 50 --eval-iters 20)

for run in r0 r1; do
  if [ "$run" = r0 ]; then arch=(--arch gpt2); else arch=(--arch qwen3 --n-kv-head 6 --head-dim 64); fi
  echo "[$(date +%T)] $run ddp"
  timeout 30m torchrun --standalone --nproc_per_node=2 -m nanoqwen.train "${arch[@]}" "${common[@]}" \
    --checkpoint-dir "/tmp/ckpt_ddp_$run" 2>&1 | tee "$NANOQWEN_OUT/ddp_$run.log"
  ls -lh "/tmp/ckpt_ddp_$run"
done
echo "[$(date +%T)] == done =="
