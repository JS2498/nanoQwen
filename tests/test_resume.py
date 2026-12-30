"""CPU test: stopping and resuming from a checkpoint must reproduce an uninterrupted run exactly."""
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TOTAL_STEPS = 20
STOP_STEP = 10  # run B stops here; run C resumes from its checkpoint

# A tiny Qwen-arch model on the tracked data/input.txt, so the test runs on CPU in seconds.
# Two accumulation steps, so the test covers the micro-step loop as well.
TINY_RUN_ARGS = [
    "--arch", "qwen3", "--tokenizer-name", "gpt2",
    "--data-dir", "data", "--train-file-name", "input.txt",
    "--hidden-size", "64", "--n-layer", "2", "--n-head", "4", "--n-kv-head", "2", "--head-dim", "16",
    "--block-size", "32", "--minibatch-size", "4", "--grad-accum-steps", "2",
    "--max-steps", str(TOTAL_STEPS), "--warmup-steps", "5",
    "--log-interval", "1", "--eval-iters", "2", "--save-interval", "1000",
    "--gen-max-new-tokens", "1", "--device", "cpu", "--seed", "42",
]

# Matches a log line such as "step: 12/20 | train_loss: 10.680574 | val_loss: 10.69 | ..."
LOG_LINE_PATTERN = re.compile(r"step: (\d+)/\d+ \| train_loss: +([\d.]+) \| val_loss: +([\d.]+)")


def run_training(extra_args: list[str]) -> str:
    """Run nanoqwen.train as a subprocess with the tiny config and return its stdout.

    Args:
        extra_args: flags added after TINY_RUN_ARGS (checkpoint dir, stop or resume flags).

    Returns:
        stdout of the run. Fails the test, showing the output, if the run exits with an error.
    """
    completed_run = subprocess.run(
        [sys.executable, "-m", "nanoqwen.train", *TINY_RUN_ARGS, *extra_args],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    if completed_run.returncode != 0:
        raise AssertionError(f"training failed:\n{completed_run.stdout}\n{completed_run.stderr}")
    return completed_run.stdout


def parse_losses(log_text: str) -> dict[int, tuple[float, float]]:
    """Pull the per-step losses out of a training log.

    Args:
        log_text: stdout of one training run.

    Returns:
        {step: (train_loss, val_loss)} for every logged step.
    """
    return {
        int(step): (float(train_loss), float(val_loss))
        for step, train_loss, val_loss in LOG_LINE_PATTERN.findall(log_text)
    }


class TestResume(unittest.TestCase):
    def test_resumed_run_matches_uninterrupted_run(self):
        """A: 20 steps straight. B: stop after 10 and save. C: resume B to 20. C must equal A on steps 10-19."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_dir = Path(temp_dir)
            shared_cache = ["--token-cache-dir", str(temp_dir / "cache")]

            uninterrupted_log = run_training([*shared_cache, "--checkpoint-dir", str(temp_dir / "A")])
            run_training([
                *shared_cache, "--checkpoint-dir", str(temp_dir / "B"),
                "--stop-after-steps", str(STOP_STEP),
            ])
            stopped_checkpoint = temp_dir / "B" / f"train_step_{STOP_STEP:06d}.pt"
            self.assertTrue(stopped_checkpoint.exists(), "run B did not save its stop checkpoint")
            resumed_log = run_training([
                *shared_cache, "--checkpoint-dir", str(temp_dir / "C"),
                "--resume-from", str(stopped_checkpoint),
            ])

        uninterrupted_losses = parse_losses(uninterrupted_log)
        resumed_losses = parse_losses(resumed_log)
        steps_after_resume = list(range(STOP_STEP, TOTAL_STEPS))

        # Guard against a vacuous pass: C must have started at step 10 and logged every later step.
        self.assertEqual(sorted(resumed_losses), steps_after_resume)
        for step in steps_after_resume:
            with self.subTest(step=step):
                uninterrupted_train, uninterrupted_val = uninterrupted_losses[step]
                resumed_train, resumed_val = resumed_losses[step]
                self.assertAlmostEqual(resumed_train, uninterrupted_train, places=6)
                self.assertAlmostEqual(resumed_val, uninterrupted_val, places=6)


if __name__ == "__main__":
    unittest.main()
