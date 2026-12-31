#!/usr/bin/env bash
# Runs the unit tests; exits non-zero if any fail.
#   kaggle/launch.sh tests                                   # tiny tests only
#   KAGGLE_GPU=0 JOB_ARGS=full kaggle/launch.sh tests        # + real Qwen3-0.6B tests (CPU, no GPU quota)
if [ "${1:-}" = full ]; then
  export NANOQWEN_FULL_MODEL_TESTS=1
  # Report the size of the cached-vs-full gap on real weights, to judge LOGIT_TOLERANCE.
  python - <<'EOF'
import sys, torch
sys.path.insert(0, "tests")
from test_kv_cache import PROMPT_LENGTH, NUM_DECODE_STEPS, cached_step_logits, random_tokens
from nanoqwen.qwen3 import Qwen
model = Qwen.from_pretrained("Qwen/Qwen3-0.6B").eval()
tokens = random_tokens(batch_size=1, length=PROMPT_LENGTH + NUM_DECODE_STEPS, vocab_size=151936)
with torch.no_grad():
    full_logits, _ = model(tokens)
step_logits = cached_step_logits(model, tokens, PROMPT_LENGTH)
for k, logits in enumerate(step_logits):
    reference = full_logits[:, PROMPT_LENGTH - 1 + k]
    print(f"step {k}: max abs diff {(logits - reference).abs().max().item():.2e}  max |logit| {reference.abs().max().item():.1f}")
EOF
fi
python -m unittest discover -s tests -v 2>&1 | tail -40
exit ${PIPESTATUS[0]}
