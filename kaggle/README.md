# Running nanoQwen on Kaggle from the CLI

Nothing here runs locally. The laptop only pushes a kernel and reads results.

## One-time
- `kaggle` CLI authenticated (`kaggle kernels list --mine` works).
- W&B key: Kaggle Secrets cannot be attached to CLI-pushed kernels (the secrets service
  returns ConnectionError and kernel-metadata.json has no secrets field). Instead the key lives in a
  PRIVATE Kaggle dataset `jayanths21/nanoqwen-secrets` holding one file, `wandb_api_key`.
  - Online W&B: `WANDB_ONLINE=1 kaggle/launch.sh <job>`. Never make that dataset public;
    if you do, rotate the key at once.
  - Without WANDB_ONLINE the run logs offline: `wandb sync kaggle_out/<job>/out/wandb/offline-run-*`.
  - Create/update the file locally, outside the repo (~/kaggle-secrets/nanoqwen-secrets/), never in git.
  - HF token is not needed (public data and models).

## Each run
1. Add or edit `kaggle/jobs/<job>.sh`, commit, and push to GitHub (check `git log --format=%ae`).
2. `kaggle/launch.sh <job>`    (optional: `KAGGLE_DATASETS=jayanths21/fineweb-edu-cache`)
3. `kaggle kernels status <user>/nanoqwen-runner`
4. `kaggle kernels output <user>/nanoqwen-runner -p kaggle_out/<job>`
   Gives `out/job.log`, `out/provenance.json` (exact commit) and `out/result.json`.

The runner clones the repo at the pushed commit, so every result traces to a commit.
Quota: ~30 GPU-hours/week, 12 h max per session. Checkpoints must be saved as written;
sessions can end without warning. Kaggle free tier has no long detached jobs.
