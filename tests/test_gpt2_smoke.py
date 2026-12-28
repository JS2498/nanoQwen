import unittest

import torch

from nanoqwen.gpt2 import GPT2, GPTConfig
from nanoqwen.qwen3 import count_parameters


class TestGPT2Smoke(unittest.TestCase):
    def test_forward_shape_and_loss(self):
        cfg = GPTConfig(
            max_position_embeddings=16,
            vocab_size=128,
            hidden_size=32,
            n_head=4,
            n_layer=2,
        )
        model = GPT2(cfg)

        x = torch.randint(0, cfg.vocab_size, (2, 10))
        logits, loss = model(x, x)

        self.assertEqual(logits.shape, (2, 10, cfg.vocab_size))
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss))

    def test_no_targets_returns_none(self):
        cfg = GPTConfig(
            max_position_embeddings=16,
            vocab_size=128,
            hidden_size=32,
            n_head=4,
            n_layer=2,
        )
        model = GPT2(cfg)

        x = torch.randint(0, cfg.vocab_size, (2, 10))
        logits, loss = model(x)

        self.assertEqual(logits.shape, (2, 10, cfg.vocab_size))
        self.assertIsNone(loss)

    def test_weight_tying(self):
        cfg = GPTConfig(
            max_position_embeddings=16,
            vocab_size=128,
            hidden_size=32,
            n_head=4,
            n_layer=2,
        )
        model = GPT2(cfg)

        self.assertIs(model.transformer.wte.weight, model.lm_head.weight)

    def test_full_size_init(self):
        cfg = GPTConfig(
            max_position_embeddings=1024,
            vocab_size=50257,
            hidden_size=768,
            n_head=12,
            n_layer=12,
        )
        torch.manual_seed(42)  # Set seed for reproducibility
        model = GPT2(cfg)

        self.assertEqual(model.transformer.wte.weight.shape, (cfg.vocab_size, cfg.hidden_size))
        self.assertEqual(model.lm_head.weight.shape, (cfg.vocab_size, cfg.hidden_size))
        self.assertEqual(model.transformer.wpe.weight.shape, (cfg.max_position_embeddings, cfg.hidden_size))

        count = count_parameters(model)
        self.assertEqual(count, 124_439_808)  # GPT-2 small parameter count

        x = torch.randint(0, cfg.vocab_size, (2, 64))
        targets = x[:, 1:]  # Shift the targets by one position
        x= x[:, :-1]  # Input is all but the last token

        with torch.no_grad():  # Disable gradient computation for inference
            logits, loss = model(x, targets)

        #loss should be close to ln(vocab_size) for random inputs, since the model is untrained
        expected_loss = torch.log(torch.tensor(cfg.vocab_size, dtype=torch.float32))
        # absolute tolerance of 0.3 is used to account for the randomness in the input and the untrained nature of the model
        self.assertTrue(torch.isclose(loss, expected_loss, atol=0.3), f"Loss {loss.item()} not close to expected {expected_loss.item()}")


if __name__ == "__main__":
    unittest.main()
