#!/usr/bin/env bash
# Usage: kaggle/launch.sh <job> [ref]        e.g. kaggle/launch.sh smoke
# Pushes a Kaggle kernel that clones nanoQwen at <ref> and runs kaggle/jobs/<job>.sh.
# Nothing runs locally. The ref must already be pushed to GitHub.
# Optional env: WANDB_ONLINE=1   KAGGLE_DATASETS="owner/ds1,owner/ds2"   KAGGLE_SLUG=nanoqwen-runner
#               KAGGLE_KERNELS="owner/kernel"  (attach another kernel's output, e.g. a token cache)
#               KAGGLE_GPU=0  (CPU-only session: does not use GPU quota)
#               JOB_ARGS="r0 1"  (arguments passed to the job script)
set -euo pipefail

job="${1:?usage: kaggle/launch.sh <job> [ref]}"
ref="${2:-$(git rev-parse HEAD)}"
slug="${KAGGLE_SLUG:-nanoqwen-runner}"
datasets="${KAGGLE_DATASETS:-}"
kernels="${KAGGLE_KERNELS:-}"
gpu="${KAGGLE_GPU:-1}"
job_args="${JOB_ARGS:-}"
case "$job_args" in *[!a-zA-Z0-9_.\ -]*) echo "ERROR: JOB_ARGS may only hold letters, digits, spaces, _ . -"; exit 1;; esac
# WANDB_ONLINE=1 attaches the private key dataset (see kaggle/README.md)
if [ "${WANDB_ONLINE:-0}" = "1" ]; then datasets="${datasets:+$datasets,}${KAGGLE_SECRETS_DATASET:-jayanths21/nanoqwen-secrets}"; fi
root="$(git rev-parse --show-toplevel)"

sha="$(git rev-parse "$ref")"
git cat-file -e "$sha:kaggle/jobs/$job.sh" 2>/dev/null \
  || { echo "ERROR: kaggle/jobs/$job.sh is not in commit $sha (commit it first)"; exit 1; }
git fetch -q origin
[ -n "$(git branch -r --contains "$sha" 2>/dev/null)" ] \
  || { echo "ERROR: commit $sha is not on GitHub. git push first (check git log --format=%ae)."; exit 1; }

user="$(python3 - <<'EOF'
import json, subprocess
print(subprocess.check_output(["kaggle", "config", "view"], text=True).split("username:")[-1].split()[0])
EOF
)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

sed -e "s/__REF__/$sha/" -e "s/__JOB_ARGS__/$job_args/" -e "s/__JOB__/$job/" "$root/kaggle/run.py" > "$tmp/run.py"
python3 - "$tmp" "$user" "$slug" "$datasets" "$kernels" "$gpu" <<'EOF'
import json, sys
tmp, user, slug, ds, ks, gpu = sys.argv[1:7]
json.dump({
    "id": f"{user}/{slug}", "title": slug, "code_file": "run.py",
    "language": "python", "kernel_type": "script", "is_private": True,
    "enable_gpu": gpu == "1", "enable_internet": True,
    "dataset_sources": [d for d in ds.split(",") if d],
    "kernel_sources": [k for k in ks.split(",") if k], "competition_sources": [], "model_sources": [],
}, open(f"{tmp}/kernel-metadata.json", "w"), indent=2)
EOF

echo "pushing $user/$slug  job=$job $job_args  commit=$sha"
kaggle kernels push -p "$tmp"
echo "status : kaggle kernels status $user/$slug"
echo "output : kaggle kernels output $user/$slug -p ./kaggle_out/$job"
