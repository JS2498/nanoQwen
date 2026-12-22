#!/usr/bin/env bash
# Verifies offline W&B logging works with no key. Sync afterwards from the laptop.
python - <<'PY'
import os, glob, wandb
print("WANDB_MODE =", os.environ.get("WANDB_MODE"), "| WANDB_DIR =", os.environ.get("WANDB_DIR"))
run = wandb.init(project="nanoqwen", name="kaggle-offline-check", config={"check": True})
for step in range(5):
    run.log({"check/loss": 1.0 / (step + 1)}, step=step)
print("mode:", run.settings.mode)
run.finish()
print("offline runs:", glob.glob(os.path.join(os.environ["WANDB_DIR"], "wandb", "offline-run-*")))
PY
