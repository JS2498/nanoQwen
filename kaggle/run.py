"""Kaggle runner template. Rendered by kaggle/launch.sh (do not run locally).

Clones nanoQwen at a fixed ref, runs ONE job script from kaggle/jobs/, and keeps
logs + provenance in /kaggle/working/out so every result traces to a commit.
No secrets are used: Kaggle Secrets cannot be attached to CLI-pushed kernels, so W&B runs offline.
"""
import json
import os
import pathlib
import subprocess
import sys
import time

REPO = "https://github.com/JS2498/nanoQwen"
REF = "__REF__"
JOB = "__JOB__"

WORK = pathlib.Path("/kaggle/working")
OUT = WORK / "out"
OUT.mkdir(parents=True, exist_ok=True)


def sh(cmd: str, check: bool = True) -> int:
    print(f"$ {cmd}", flush=True)
    rc = subprocess.run(cmd, shell=True, executable="/bin/bash").returncode
    if check and rc != 0:
        sys.exit(rc)
    return rc


# Secrets cannot be attached to CLI-pushed kernels (no field in kernel-metadata.json).
# Without a key, W&B logs offline into out/wandb; sync later from the laptop:
#   wandb sync kaggle_out/<job>/out/wandb/offline-run-*
if "WANDB_API_KEY" not in os.environ:
    os.environ["WANDB_MODE"] = "offline"
    print("WANDB_MODE=offline (no key); logs go to out/wandb")
os.environ["WANDB_DIR"] = str(OUT)

repo = pathlib.Path("/tmp/nanoQwen")  # outside /kaggle/working so it is not shipped back as output
sh(f"git clone {REPO} {repo}")
sh(f"git -C {repo} checkout {REF}")
commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
started = time.time()
(OUT / "provenance.json").write_text(
    json.dumps({"repo": REPO, "ref": REF, "commit": commit, "job": JOB, "started_unix": started}, indent=2)
)

os.chdir(repo)
# torch is preinstalled on Kaggle. Add what the repo imports; no editable install needed.
sh("pip install -q wandb datasets accelerate transformers", check=False)
os.environ["PYTHONPATH"] = str(repo) + os.pathsep + os.environ.get("PYTHONPATH", "")
os.environ["NANOQWEN_OUT"] = str(OUT)

rc = sh(f"bash kaggle/jobs/{JOB}.sh 2>&1 | tee {OUT}/job.log; exit ${{PIPESTATUS[0]}}", check=False)
(OUT / "result.json").write_text(
    json.dumps({"job": JOB, "commit": commit, "exit_code": rc, "seconds": round(time.time() - started, 1)}, indent=2)
)
print(f"job {JOB} finished with exit code {rc}")
sys.exit(rc)
