"""KV-cache equivalence: decoding with the cache must give the same logits and tokens as recomputing from scratch."""
import os
import unittest
from xml.parsers.expat import model

import torch

from nanoqwen.qwen3 import Qwen, QwenConfig

TINY_MODEL_LOGIT_TOLERANCE = 1e-5        # 2-layer random model; observed gap ~1e-7
QWEN3_0_6B_LOGIT_TOLERANCE = 1e-4  # Qwen3-0.6B, 28 layers of fp32 rounding; worst gap on Kaggle 2.9e-5
PROMPT_LENGTH = 6
NUM_DECODE_STEPS = 8


def make_tiny_model(max_position_embeddings: int = 32, weight_std: float | None = None) -> Qwen:
    """Build a small random-weight Qwen in eval mode, so the test runs on CPU in about a second.

    Args:
        max_position_embeddings: context limit; test 4 sets it small to hit the limit quickly.
        weight_std: if set, redraw every matrix from N(0, weight_std). The default 0.02 init makes
            greedy decoding repeat one token, which would let a broken cache pass the greedy test.

    Returns:
        Qwen model with GQA (4 query heads, 2 KV heads), 2 layers, fp32, eval mode.
    """
    torch.manual_seed(0)
    config = QwenConfig(
        max_position_embeddings=max_position_embeddings,
        vocab_size=64,
        hidden_size=32,
        n_head=4,
        n_layer=2,
        n_kv_head=2,
        head_dim=8,
    )
    model = Qwen(config).eval()
    if weight_std is not None:
        with torch.no_grad():
            for weight in model.parameters():
                if weight.dim() >= 2:
                    weight.normal_(0.0, weight_std)
    return model


def random_tokens(batch_size: int, length: int, vocab_size: int = 64) -> torch.Tensor:
    """Return fixed-seed random token ids.

    Args:
        batch_size: B.
        length: T.
        vocab_size: ids are drawn from 0 .. vocab_size - 1.

    Returns:
        [B, T] int64 token ids.
    """
    generator = torch.Generator().manual_seed(1)
    return torch.randint(0, vocab_size, (batch_size, length), generator=generator)


@torch.no_grad()
def cached_step_logits(model: Qwen, tokens: torch.Tensor, prompt_length: int) -> list[torch.Tensor]:
    """Feed the prompt once, then the remaining tokens one at a time through the KV-cache.

    Args:
        model: Qwen in eval mode.
        tokens: [B, T] ids; the first prompt_length are the prompt, the rest are fed one by one.
        prompt_length: number of tokens in the prefill pass.

    Returns:
        T - prompt_length + 1 tensors of shape [B, V]: the last-position logits after the prefill,
        then after each single-token step. Entry k predicts the token at position prompt_length + k.
    """
    prefill_logits, _, past_key_values = model(tokens[:, :prompt_length], use_cache=True)
    step_logits = [prefill_logits[:, -1]]
    for p in range(prompt_length, tokens.shape[1]):
        step_logits_out, _, past_key_values = model(tokens[:, p:p + 1], past_key_values=past_key_values, use_cache=True)
        step_logits.append(step_logits_out[:, -1])
    return step_logits


@torch.no_grad()
def greedy_decode(model: Qwen, prompt: torch.Tensor, num_new_tokens: int, use_cache: bool) -> torch.Tensor:
    """Generate num_new_tokens by always taking the most likely next token.

    Args:
        model: Qwen in eval mode.
        prompt: [B, T0] prompt ids.
        num_new_tokens: tokens to generate.
        use_cache: True = prefill once then one token per step with past_key_values;
            False = run the whole sequence again at every step (the slow reference).

    Returns:
        [B, T0 + num_new_tokens] prompt followed by the generated ids.
    """
    if not use_cache:
        generated = prompt
        for _ in range(num_new_tokens):
            full_logits, _ = model(generated)
            next_token = torch.argmax(full_logits[:, -1], dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
        return generated

    logits, _, past_key_values = model(prompt, use_cache=True)          # prefill once
    generated = [prompt]
    for _ in range(num_new_tokens):
        next_token = torch.argmax(logits[:, -1], dim=-1, keepdim=True)  # [B, 1]
        generated.append(next_token)
        logits, _, past_key_values = model(next_token, past_key_values=past_key_values, use_cache=True)
    return torch.cat(generated, dim=1)


class TestKVCache(unittest.TestCase):
    def test_cached_logits_match_full_forward_at_every_step(self):
        """Prefill + one-token steps give the same next-token logits as one full forward pass."""
        model = make_tiny_model()
        tokens = random_tokens(batch_size=2, length=PROMPT_LENGTH + NUM_DECODE_STEPS)
        with torch.no_grad():
            full_logits, _ = model(tokens)  # [B, T, V]: position t predicts token t + 1
        step_logits = cached_step_logits(model, tokens, PROMPT_LENGTH)
        # step_logits[k] predicts token PROMPT_LENGTH + k, so it matches full position PROMPT_LENGTH - 1 + k
        self.assertEqual(len(step_logits), tokens.shape[1] - PROMPT_LENGTH + 1)
        for k in range(len(step_logits)):
            with self.subTest(step=k):
                self.assertTrue(torch.allclose(step_logits[k], full_logits[:, PROMPT_LENGTH + k - 1], atol=TINY_MODEL_LOGIT_TOLERANCE))

    def test_greedy_generation_is_identical_with_and_without_cache(self):
        """Greedy decoding picks exactly the same tokens with and without the cache."""
        model = make_tiny_model(weight_std=1.0)
        prompt = random_tokens(batch_size=2, length=PROMPT_LENGTH)
        greedy_with_cache = greedy_decode(model, prompt, NUM_DECODE_STEPS, use_cache=True)
        greedy_without_cache = greedy_decode(model, prompt, NUM_DECODE_STEPS, use_cache=False)
        generated_row_0 = greedy_without_cache[0, PROMPT_LENGTH:]
        self.assertGreater(generated_row_0.unique().numel(), 1, "model repeats one token: test is vacuous")
        self.assertTrue(torch.equal(greedy_with_cache, greedy_without_cache))

    def test_batched_cache_matches_each_row_alone(self):
        """With equal-length prompts, a batch of 2 decodes each row exactly as if it ran alone."""
        model = make_tiny_model()
        tokens = random_tokens(batch_size=2, length=PROMPT_LENGTH + NUM_DECODE_STEPS)
        batched_step_logits = cached_step_logits(model, tokens, PROMPT_LENGTH)
        for r in range(tokens.shape[0]):
            single_row_step_logits = cached_step_logits(model, tokens[r:r + 1], PROMPT_LENGTH)
            for k in range(len(batched_step_logits)):
                with self.subTest(row=r, step=k):
                    self.assertTrue(torch.allclose(batched_step_logits[k][r:r + 1], single_row_step_logits[k], atol=TINY_MODEL_LOGIT_TOLERANCE))

    def test_decoding_past_the_context_limit_raises(self):
        """Feeding a token once the cache holds max_position_embeddings tokens raises, never clamps silently."""
        context_limit = 8
        model = make_tiny_model(max_position_embeddings=context_limit)
        tokens = random_tokens(batch_size=1, length=context_limit + 1)
        _, _, past_key_values = model(tokens[:, :context_limit], use_cache=True)
        with self.assertRaises(ValueError):
            model(tokens[:, -1:], past_key_values=past_key_values, use_cache=True)

    @unittest.skipUnless(os.environ.get("NANOQWEN_FULL_MODEL_TESTS"), "downloads Qwen3-0.6B; run on Kaggle")
    def test_real_qwen3_cached_logits_match_full_forward(self):
        """Same check as the first test, on the real Qwen3-0.6B weights (fp32, short sequence)."""
        model = Qwen.from_pretrained("Qwen/Qwen3-0.6B").eval()
        tokens = random_tokens(batch_size=1, length=PROMPT_LENGTH + NUM_DECODE_STEPS, vocab_size=151936)
        with torch.no_grad():
            full_logits, _ = model(tokens)
        step_logits = cached_step_logits(model, tokens, PROMPT_LENGTH)
        self.assertEqual(len(step_logits), tokens.shape[1] - PROMPT_LENGTH + 1)
        for k in range(len(step_logits)):
            with self.subTest(step=k):
                self.assertTrue(torch.allclose(step_logits[k], full_logits[:, PROMPT_LENGTH + k - 1], atol=QWEN3_0_6B_LOGIT_TOLERANCE))


if __name__ == "__main__":
    unittest.main()
