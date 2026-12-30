"""CPU tests for shuffled windowing. No tokenizer or file: the data is np.arange, so token value = position."""
import unittest

import numpy as np

from nanoqwen.data import HFTokenDataModule

BLOCK_SIZE = 4  # T
NUM_TRAIN_WINDOWS = 24
BATCH_SIZE = 2  # B, windows per rank per micro-batch
WORLD_SIZE = 2
GRAD_ACCUM_STEPS = 3
# One step consumes WORLD_SIZE * GRAD_ACCUM_STEPS * BATCH_SIZE = 12 windows, so 2 steps = 1 epoch.
STEPS_PER_EPOCH = NUM_TRAIN_WINDOWS // (WORLD_SIZE * GRAD_ACCUM_STEPS * BATCH_SIZE)


def make_data_module() -> HFTokenDataModule:
    """Build an HFTokenDataModule without a tokenizer or cache, holding np.arange token data.

    Returns:
        A data module whose train_data[i] == i, so a window's id can be read back from its
        first token: window_id = x[i, 0] // BLOCK_SIZE.
    """
    data_module = object.__new__(HFTokenDataModule)  # skip __init__ (no tokenizer, no files)
    # + 1 spare token so the last window has its final target.
    data_module.train_data = np.arange(NUM_TRAIN_WINDOWS * BLOCK_SIZE + 1, dtype=np.uint32)
    data_module.window_seed = 0
    data_module._window_order_by_epoch = {}
    return data_module


def window_ids_for_epoch(data_module: HFTokenDataModule, epoch: int) -> list[int]:
    """Return every train window id one epoch hands out, in the order the train loop asks for them.

    Args:
        data_module: from make_data_module.
        epoch: 0 for steps 0 .. STEPS_PER_EPOCH - 1, 1 for the next STEPS_PER_EPOCH steps, ...

    Returns:
        NUM_TRAIN_WINDOWS window ids, over all steps, micro-steps and ranks of that epoch.
    """
    epoch_window_ids = []
    for step in range(epoch * STEPS_PER_EPOCH, (epoch + 1) * STEPS_PER_EPOCH):
        for micro_step in range(GRAD_ACCUM_STEPS):
            for rank in range(WORLD_SIZE):
                inputs, _ = data_module.get_window_batch(
                    "train", step * GRAD_ACCUM_STEPS + micro_step, BATCH_SIZE, BLOCK_SIZE,
                    rank=rank, world_size=WORLD_SIZE,
                )
                epoch_window_ids.extend((inputs[:, 0] // BLOCK_SIZE).tolist())
    return epoch_window_ids


class TestWindows(unittest.TestCase):
    def test_each_epoch_uses_every_window_once_in_a_new_order(self):
        """Epochs 0 and 1 each cover every window exactly once (all ranks, micro-steps), in different orders."""
        data_module = make_data_module()
        epoch_0_window_ids = window_ids_for_epoch(data_module, 0)
        epoch_1_window_ids = window_ids_for_epoch(data_module, 1)
        # Each list has exactly NUM_TRAIN_WINDOWS ids, so a repeated window forces a missing one,
        # and the sorted list then differs from 0 .. NUM_TRAIN_WINDOWS - 1.
        self.assertEqual(sorted(epoch_0_window_ids), list(range(NUM_TRAIN_WINDOWS)))
        self.assertEqual(sorted(epoch_1_window_ids), list(range(NUM_TRAIN_WINDOWS)))
        self.assertNotEqual(epoch_0_window_ids, epoch_1_window_ids)

    def test_targets_are_inputs_shifted_by_one(self):
        """y[:, t] is the token after x[:, t], and each row starts on a window boundary."""
        data_module = make_data_module()
        inputs, targets = data_module.get_window_batch(
            "train", 0, BATCH_SIZE, BLOCK_SIZE, rank=1, world_size=WORLD_SIZE
        )
        # With arange data, token value = position: targets are one position later than inputs,
        # and a row that starts on a window boundary (w * BLOCK_SIZE) has a first token divisible by BLOCK_SIZE.
        self.assertEqual((targets - inputs).unique().item(), 1)
        self.assertEqual((inputs[:, 0] % BLOCK_SIZE).unique().item(), 0)


if __name__ == "__main__":
    unittest.main()
