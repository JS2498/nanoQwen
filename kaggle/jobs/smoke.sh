#!/usr/bin/env bash
# Environment smoke check. Informational: reports, does not abort on test failures.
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
echo "== Unit tests (informational) =="
python -m unittest discover -s tests -v 2>&1 | tail -25
echo "== done =="
exit 0
