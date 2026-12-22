import unittest

import torch

from nanoqwen.qwen3 import Qwen, QwenConfig, count_parameters


class TestQwen3Smoke(unittest.TestCase):
    def test_forward_shape_and_loss(self):
        cfg = QwenConfig(
            max_position_embeddings=16,
            vocab_size=128,
            hidden_size=32,
            n_head=4,
            n_layer=2,
            n_kv_head=2,
            head_dim=8,
        )
        model = Qwen(cfg)

        x = torch.randint(0, cfg.vocab_size, (2, 10))
        logits, loss = model(x, x)

        self.assertEqual(logits.shape, (2, 10, cfg.vocab_size))
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss))

    def test_parameter_count_nonzero(self):
        cfg = QwenConfig(
            max_position_embeddings=8,
            vocab_size=64,
            hidden_size=16,
            n_head=2,
            n_layer=1,
            n_kv_head=1,
            head_dim=8,
        )
        model = Qwen(cfg)
        self.assertGreater(count_parameters(model), 0)


if __name__ == "__main__":
    unittest.main()
