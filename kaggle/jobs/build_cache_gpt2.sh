#!/usr/bin/env bash
# One-off: tokenize the first 1M FineWeb-Edu docs (~1B GPT-2 tokens) into the uint32
# token cache that nanoqwen/data.py reads, and save it as this kernel's output.
# Training jobs then attach it with KAGGLE_KERNELS=<user>/nanoqwen-gpt2-cache.
#
# Launch (CPU only, does not use GPU quota):
#   KAGGLE_GPU=0 KAGGLE_SLUG=nanoqwen-gpt2-cache KAGGLE_DATASETS=jayanths21/fineweb-edu \
#     kaggle/launch.sh build_cache_gpt2
set -euo pipefail
export PYTHONUNBUFFERED=1
DOCS=1000000

src="$(find /kaggle/input -name fineweb_edu.txt 2>/dev/null | head -1 || true)"
[ -n "$src" ] || { echo "ERROR: attach a dataset holding fineweb_edu.txt (one doc per line)"; exit 1; }

echo "[$(date +%T)] take first $DOCS docs from $src"
mkdir -p data
head -n "$DOCS" "$src" > data/fineweb_edu_1m.txt   # in the repo clone, not shipped as output
wc -l data/fineweb_edu_1m.txt
du -h data/fineweb_edu_1m.txt

echo "[$(date +%T)] tokenize with gpt2"
timeout 150m python - <<'PY'
import os
from nanoqwen.data import HFTokenDataModule

HFTokenDataModule(
    model_name="gpt2",
    data_dir="data",
    file_name="fineweb_edu_1m.txt",
    token_cache_dir=os.path.join(os.environ["NANOQWEN_OUT"], "cache"),
)
PY

echo "[$(date +%T)] cache written"
ls -lh "$NANOQWEN_OUT/cache"
cat "$NANOQWEN_OUT"/cache/*.meta.json
