# Running nanoQwen on Kaggle from the CLI

Nothing here runs locally. The laptop only pushes a kernel and reads results.

## One-time
- `kaggle` CLI authenticated (`kaggle kernels list --mine` works).
- No secrets on Kaggle. CLI-pushed kernels cannot attach Kaggle Secrets (the secrets
  service returns ConnectionError; kernel-metadata.json has no secrets field), so W&B runs
  in offline mode and is synced from the laptop:
  `wandb sync kaggle_out/<job>/out/wandb/offline-run-*`. HF token is not needed (public data/models).
  Never put keys in code or notebooks.

## Each run
1. Add or edit `kaggle/jobs/<job>.sh`, commit, and push to GitHub (check `git log --format=%ae`).
2. `kaggle/launch.sh <job>`    (optional: `KAGGLE_DATASETS=jayanths21/fineweb-edu-cache`)
3. `kaggle kernels status <user>/nanoqwen-runner`
4. `kaggle kernels output <user>/nanoqwen-runner -p kaggle_out/<job>`
   Gives `out/job.log`, `out/provenance.json` (exact commit) and `out/result.json`.

The runner clones the repo at the pushed commit, so every result traces to a commit.
Quota: ~30 GPU-hours/week, 12 h max per session. Checkpoints must be saved as written;
sessions can end without warning. Kaggle free tier has no long detached jobs.
