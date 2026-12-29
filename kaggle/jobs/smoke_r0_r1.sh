#!/usr/bin/env bash
# Environment smoke check. Informational: reports, aborts on test failures.
set -euo pipefail
export PYTHONUNBUFFERED=1  # flush prints so tee/logs show progress
# Each stage has a time limit: a stall fails the job (and returns logs) instead of burning GPU quota.
echo "== GPU =="; nvidia-smi --query-gpu=name,memory.total --format=csv 2>&1 | head -5
echo "== Python / torch =="
python - <<'EOF'
import sys, torch, transformers
print("python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__)
print("cuda available:", torch.cuda.is_available(), "| gpus:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f"  gpu {i}:", torch.cuda.get_device_name(i))
EOF
echo "== Inputs =="; ls /kaggle/input 2>&1 | head
echo "== Smoke tests =="
echo "[$(date +%T)] gpu probe"
# First CUDA kernels: catches a torch build without kernels for this GPU (slow PTX JIT or errors).
timeout 10m python - <<'PY'
import time, torch, torch.nn.functional as F
print("cuda", torch.version.cuda, "| built for", torch.cuda.get_arch_list(), "| gpu capability", torch.cuda.get_device_capability(0))
def timed(name, fn):
    torch.cuda.synchronize(); t = time.time(); fn(); torch.cuda.synchronize()
    print(f"  {name:<28} {time.time() - t:7.2f} s", flush=True)
a = torch.randn(1024, 1024, device="cuda")
timed("first fp32 matmul", lambda: a @ a)
timed("fp16 matmul", lambda: a.half() @ a.half())
q = torch.randn(8, 12, 1024, 64, device="cuda", dtype=torch.float16)
timed("sdpa causal fp16", lambda: F.scaled_dot_product_attention(q, q, q, is_causal=True))
lin = torch.nn.Linear(768, 768).cuda()
opt = torch.optim.AdamW(lin.parameters(), fused=True)
scaler = torch.amp.GradScaler("cuda")
def step():
    with torch.autocast("cuda", dtype=torch.float16):
        loss = lin(torch.randn(64, 768, device="cuda")).float().pow(2).mean()
    scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
timed("fused adamw + scaler step", step)
PY
echo "[$(date +%T)] data"
# Prefer an attached Kaggle dataset holding fineweb_edu.txt (one doc per line, e.g.
# KAGGLE_DATASETS=jayanths21/fineweb-edu); otherwise stream 20k docs from Hugging Face.
mkdir -p data
src="$(find /kaggle/input -name fineweb_edu.txt 2>/dev/null | head -1 || true)"
if [ -n "$src" ]; then
  echo "using attached dataset: $src"
  head -n 20000 "$src" > data/fineweb_edu_20k.txt
else
  echo "no attached dataset; downloading from Hugging Face"
  timeout 20m python scripts/download_dataset.py --out "data/fineweb_edu_20k.txt" --dataset HuggingFaceFW/fineweb-edu --name sample-10BT --streaming --max-samples 20000
fi
wc -l data/fineweb_edu_20k.txt
echo "[$(date +%T)] R0 train"
timeout 30m python -m nanoqwen.train --arch gpt2 --tokenizer-name gpt2 --train-file-name "fineweb_edu_20k.txt" --seed 42 --hidden-size 768 --n-layer 12 --n-head 12 --block-size 1024 --use-amp --max-steps 100 --minibatch-size 8 --save-interval 50 --eval-iters 20 --checkpoint-dir /tmp/ckpt_r0  2>&1 | tee "$NANOQWEN_OUT/r0.log"
ls -lh /tmp/ckpt_r0 | head
echo "[$(date +%T)] R1 train"
timeout 30m python -m nanoqwen.train --arch qwen3 --tokenizer-name gpt2 --train-file-name "fineweb_edu_20k.txt" --seed 42 --hidden-size 768 --n-layer 12 --n-head 12 --n-kv-head 6 --head-dim 64 --block-size 1024 --use-amp --max-steps 100 --minibatch-size 8 --save-interval 50 --eval-iters 20 --checkpoint-dir /tmp/ckpt_r1  2>&1 | tee "$NANOQWEN_OUT/r1.log"
ls -lh /tmp/ckpt_r1 | head
echo "[$(date +%T)] == done =="
