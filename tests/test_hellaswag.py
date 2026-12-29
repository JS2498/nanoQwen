"""CPU tests for the HellaSwag scorer. No model or dataset download."""
import math
import unittest

import torch
import torch.nn as nn

from nanoqwen.eval_hellaswag import build_item, score_endings

VOCAB_SIZE = 10  # vocabulary of the stub model


class StubLM(nn.Module):
    """Fake language model with a fixed, hand-checkable rule: after token t it predicts (t + 1) % 10.

    Args (forward):
        idx: [N, T] long token ids.

    Returns (forward):
        logits: [N, T, VOCAB_SIZE]. 10.0 on the predicted next token, 0.0 elsewhere.
        loss: None (like our models when no targets are given).
    """

    def forward(self, idx):
        logits = torch.zeros(*idx.shape, VOCAB_SIZE)
        predicted_next = (idx + 1) % VOCAB_SIZE
        logits.scatter_(-1, predicted_next.unsqueeze(-1), 10.0)
        return logits, None


class CharTokenizer:
    """Fake tokenizer: one token per character, so lengths can be counted by hand.

    Args (encode):
        text: str.

    Returns (encode):
        list[int]: the character codes of `text`.
    """

    def encode(self, text):
        return [ord(char) for char in text]


def make_scoring_batch():
    """Build 4 rows of context [1, 2, 3] + a 4-token ending: row 2 fully follows StubLM's rule,
    row 0 only on its first ending token (so an exact score catches a mis-shifted mask).

    Returns:
        tokens: [4, 7] long. Context then ending, no padding.
        ending_mask: [4, 7] long. 0 on the 3 context tokens, 1 on the 4 ending tokens.
    """
    context = [1, 2, 3]
    endings = [
        [4, 9, 9, 9],  # first ending token right (3 -> 4), the other three wrong
        [3, 3, 3, 3],
        [4, 5, 6, 7],  # 3 -> 4 -> 5 -> 6 -> 7: exactly what StubLM predicts
        [9, 8, 7, 6],
    ]
    tokens = torch.tensor([context + ending for ending in endings])
    ending_mask = torch.tensor([[0] * len(context) + [1] * len(ending) for ending in endings])
    return tokens, ending_mask


class TestScoreEndings(unittest.TestCase):
    def test_picks_the_ending_the_model_predicts(self):
        tokens, ending_mask = make_scoring_batch()
        scores = score_endings(StubLM(), tokens, ending_mask)

        # StubLM puts logit 10 on its predicted token and 0 on the other 9 tokens,
        # so the softmax denominator is Z = e^10 + 9 * e^0.
        softmax_denominator = math.exp(10) + 9
        loss_right_token = -math.log(math.exp(10) / softmax_denominator)  # ~0.00041
        loss_wrong_token = -math.log(1 / softmax_denominator)             # ~10.00041
        # Row 0's ending [4, 9, 9, 9]: first token right (3 -> 4), the other three wrong.
        expected_row0 = (1 * loss_right_token + 3 * loss_wrong_token) / 4  # ~7.50041

        self.assertEqual(scores.shape, (4,))
        self.assertEqual(torch.argmin(scores).item(), 2)  # row 2 has the lowest score
        self.assertAlmostEqual(scores[0].item(), expected_row0, places=4)
    
    def test_padding_is_ignored(self):
        tokens, ending_mask = make_scoring_batch()
        scores_unpadded = score_endings(StubLM(), tokens, ending_mask)
        # Append 3 garbage tokens to every row, with mask 0 (as padding would be).
        tokens_padded = torch.cat([tokens, torch.full((4, 3), 8)], dim=1)
        ending_mask_padded = torch.cat([ending_mask, torch.zeros(4, 3, dtype=ending_mask.dtype)], dim=1)
        scores_padded = score_endings(StubLM(), tokens_padded, ending_mask_padded)

        self.assertTrue(torch.allclose(scores_unpadded, scores_padded))


class TestBuildItem(unittest.TestCase):
    def test_shapes_mask_and_label(self):
        item = {"ctx": "ab", "endings": ["c", "dd", "e", "fff"], "label": "3"}
        tokens, ending_mask, label = build_item(CharTokenizer(), item)
        # Work these out by hand first: each ending gets a leading space (" c" is 2 chars).
        self.assertEqual(tokens.shape, (4, 6))
        self.assertEqual(ending_mask.sum(dim=1).tolist(), [2, 3, 2, 4])
        self.assertEqual(label, 3)
        self.assertTrue(torch.all(ending_mask[0, 4:] == 0))  # row 0's padding is 0


if __name__ == "__main__":
    unittest.main()
