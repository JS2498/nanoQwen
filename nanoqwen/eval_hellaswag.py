"""HellaSwag zero-shot eval (acc_norm) for nanoQwen models.

Each item: a context and 4 endings. The model "answers" by scoring each ending with its
mean next-token loss (only over the ending's tokens) and picking the lowest.

    python -m nanoqwen.eval_hellaswag --model gpt2-hf          # expect ~0.295 (GPT-2 124M)
    python -m nanoqwen.eval_hellaswag --model random-gpt2      # expect ~0.25 (chance)
"""
import argparse
import math

import torch
import torch.nn.functional as F


def score_endings(model, tokens: torch.Tensor, ending_mask: torch.Tensor) -> torch.Tensor:
    """Score each candidate ending by the model's mean next-token loss on its tokens.

    Args:
        model: language model; model(tokens) returns (logits [N, T, V], loss or None).
        tokens: [N, T] long. Each row is context tokens then ending tokens, right-padded.
        ending_mask: [N, T]. 1 on ending tokens, 0 on context and padding.

    Returns:
        [N] float: mean loss over each row's ending tokens. Lower = more likely ending.
    """
    logits = model(tokens)[0]                        # [N, T, V]
    next_token_logits = logits[:, :-1]               # [N, T-1, V]: position t predicts token t+1
    next_tokens = tokens[:, 1:]                      # [N, T-1]: the tokens being predicted
    next_token_mask = ending_mask[:, 1:]             # [N, T-1]: 1 where the predicted token is an ending token

    next_token_logits = next_token_logits.transpose(1, 2)   # [N, V, T-1]: cross_entropy wants classes in dim 1
    token_losses = F.cross_entropy(next_token_logits, next_tokens, reduction="none")  # [N, T-1]
    mean_ending_loss = (token_losses * next_token_mask).sum(dim=1) / next_token_mask.sum(dim=1)  # [N]

    return mean_ending_loss


def build_item(tokenizer, item: dict) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Turn one HellaSwag item into padded token rows, an ending mask and the label.

    Args:
        tokenizer: anything with encode(text) -> list[int] (GPT-2 tokenizer, or a test stub).
        item: {"ctx": str, "endings": [str] * 4, "label": "0".."3"}.

    Returns:
        tokens: [4, T] long. Row i = context ids + ids of " " + ending i, right-padded with 0.
        ending_mask: [4, T] long. 1 on row i's ending tokens, 0 on context and padding.
        label: int, index of the correct ending.
    """
    context_ids = tokenizer.encode(item["ctx"])
    ending_ids_per_row = [tokenizer.encode(" " + ending) for ending in item["endings"]]  # leading space: " starts" != "starts"
    seq_len = max(len(context_ids) + len(ending_ids) for ending_ids in ending_ids_per_row)

    tokens = torch.zeros((4, seq_len), dtype=torch.long)
    ending_mask = torch.zeros((4, seq_len), dtype=torch.long)
    for row, ending_ids in enumerate(ending_ids_per_row):
        row_ids = context_ids + ending_ids
        tokens[row, : len(row_ids)] = torch.tensor(row_ids, dtype=torch.long)
        ending_mask[row, len(context_ids) : len(row_ids)] = 1  # only the ending tokens are scored

    label = int(item["label"])  # "3" -> 3; comparing "3" == 3 would always be False
    return tokens, ending_mask, label


@torch.no_grad()
def evaluate(model, tokenizer, device: str, limit: int | None = None) -> tuple[float, float, int]:
    """Measure HellaSwag acc_norm on the validation split.

    Args:
        model: language model to evaluate (see score_endings).
        tokenizer: tokenizer matching the model's vocabulary.
        device: "cuda" or "cpu".
        limit: score only the first `limit` items (None = all 10,042).

    Returns:
        accuracy: fraction of items where the lowest-loss ending is the labelled one.
        std_error: standard error of that accuracy, sqrt(p(1-p)/n).
        num_items: number of items scored.
    """
    from datasets import load_dataset

    dataset = load_dataset("Rowan/hellaswag", split="validation")
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))

    model.eval()
    num_correct = 0
    for item_index, item in enumerate(dataset):
        tokens, ending_mask, label = build_item(tokenizer, item)
        scores = score_endings(model, tokens.to(device), ending_mask.to(device))
        predicted_ending = torch.argmin(scores).item()
        if predicted_ending == label:
            num_correct += 1

        if (item_index + 1) % 1000 == 0:
            print(f"  {item_index + 1}/{len(dataset)}  acc_norm so far {num_correct / (item_index + 1):.4f}", flush=True)

    num_items = len(dataset)
    accuracy = num_correct / num_items
    std_error = math.sqrt(accuracy * (1 - accuracy) / num_items)
    return accuracy, std_error, num_items


def load_model(model_spec: str, device: str):
    """Build the model named by --model.

    Args:
        model_spec: "gpt2-hf" (real GPT-2 124M weights through our loader) or
            "random-gpt2" (untrained GPT-2, the chance baseline).
        device: "cuda" or "cpu".

    Returns:
        the model, on `device`.
    """
    from nanoqwen.gpt2 import GPT2, GPTConfig

    if model_spec == "gpt2-hf":
        model = GPT2.from_pretrained("gpt2")
    elif model_spec == "random-gpt2":
        torch.manual_seed(0)
        model = GPT2(GPTConfig())
    else:
        raise ValueError(f"unknown --model {model_spec!r}")
    return model.to(device)


if __name__ == "__main__":
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description="HellaSwag acc_norm (zero-shot, validation split)")
    parser.add_argument("--model", default="gpt2-hf", choices=["gpt2-hf", "random-gpt2"])
    parser.add_argument("--limit", type=int, default=None, help="score only the first N items")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    model = load_model(args.model, args.device)
    accuracy, std_error, num_items = evaluate(model, tokenizer, args.device, args.limit)
    print(f"hellaswag acc_norm: {accuracy:.4f} +- {std_error:.4f}  (n={num_items}, model={args.model})")
