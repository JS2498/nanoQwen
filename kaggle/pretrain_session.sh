#!/usr/bin/env bash
# Launch one Kaggle session of the R0/R1 pretraining (kaggle/jobs/pretrain.sh).
# Usage: kaggle/pretrain_session.sh <r0|r1> <session>
#   kaggle/pretrain_session.sh r0 1    # fresh start
#   kaggle/pretrain_session.sh r0 2    # after session 1 completes: resumes from its checkpoint
# Env: KAGGLE_DATA (default jayanths21/fineweb-edu), KAGGLE_CACHE (default <user>/nanoqwen-gpt2-cache)
set -euo pipefail
run="${1:?usage: kaggle/pretrain_session.sh <r0|r1> <session>}"
session="${2:?usage: kaggle/pretrain_session.sh <r0|r1> <session>}"
case "$run" in r0|r1) ;; *) echo "run must be r0 or r1"; exit 1 ;; esac
case "$session" in ''|*[!0-9]*) echo "session must be a number"; exit 1 ;; esac

user="$(kaggle config view | sed -n 's/^- username: //p')"
kernels="${KAGGLE_CACHE:-$user/nanoqwen-gpt2-cache}"
if [ "$session" -gt 1 ]; then kernels="$kernels,$user/nanoqwen-$run-s$((session - 1))"; fi

KAGGLE_SLUG="nanoqwen-$run-s$session" \
KAGGLE_DATASETS="${KAGGLE_DATA:-jayanths21/fineweb-edu}" \
KAGGLE_KERNELS="$kernels" \
WANDB_ONLINE=1 \
JOB_ARGS="$run $session" \
  "$(dirname "$0")/launch.sh" pretrain
