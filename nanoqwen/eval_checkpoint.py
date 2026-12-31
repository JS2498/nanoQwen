"""Evaluate a pretraining checkpoint (or real GPT-2): val loss and bits-per-byte, HellaSwag, text samples.

Same val windows as training (HFTokenDataModule's fixed val windows), so the numbers are comparable
across R0, R1 and real GPT-2 124M. Run on a GPU (see kaggle/jobs/eval_pretrain.sh):
    python -m nanoqwen.eval_checkpoint --checkpoint ckpt/train_step_001900.pt --token-cache-dir ...
    python -m nanoqwen.eval_checkpoint --hf-gpt2 --token-cache-dir ...
"""
import argparse
import math

import torch

from nanoqwen.data import HFTokenDataModule
from nanoqwen.eval_hellaswag import evaluate as hellaswag_acc_norm
from nanoqwen.gpt2 import GPT2, GPTConfig
from nanoqwen.qwen3 import Qwen, QwenConfig
from nanoqwen.train import generate_text

SAMPLE_PROMPTS = [
    "The water cycle is the process by which",
    "In 1905, Albert Einstein",
]


def load_trained_model(checkpoint_path: str, vocab_size: int, device: str) -> tuple[torch.nn.Module, dict]:
    """Rebuild the model a checkpoint was trained with and load its weights.

    Args:
        checkpoint_path: a train_step_*.pt written by train.py.
        vocab_size: tokenizer vocabulary size (the data module's).
        device: "cuda" or "cpu".

    Returns:
        (model in eval mode, the training args saved in the checkpoint).
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    train_args = checkpoint["args"]
    if train_args["arch"] == "qwen3":
        config = QwenConfig(
            max_position_embeddings=train_args["block_size"], vocab_size=vocab_size,
            hidden_size=train_args["hidden_size"], n_head=train_args["n_head"], n_layer=train_args["n_layer"],
            n_kv_head=train_args["n_kv_head"], head_dim=train_args["head_dim"],
        )
        model = Qwen(config)
    else:
        config = GPTConfig(
            max_position_embeddings=train_args["block_size"], vocab_size=vocab_size,
            hidden_size=train_args["hidden_size"], n_head=train_args["n_head"], n_layer=train_args["n_layer"],
        )
        model = GPT2(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"loaded {checkpoint_path} (arch {train_args['arch']}, step {checkpoint['step'] + 1})")
    return model.to(device).eval(), train_args


@torch.no_grad()
def val_loss_and_bits_per_byte(
    model: torch.nn.Module, dm: HFTokenDataModule, num_batches: int, batch_size: int, block_size: int, device: str
) -> tuple[float, float, float]:
    """Mean val loss over the fixed val windows, and the same in bits per UTF-8 byte of text.

    Args:
        model: returns (logits, loss) when called with (inputs, targets).
        dm: data module; its val windows are the ones training evaluated on.
        num_batches, batch_size, block_size: num_batches * batch_size windows of block_size tokens.
        device: "cuda" or "cpu".

    Returns:
        (val loss in nats per token, bytes per token of those windows, bits per byte).
    """
    total_loss, num_target_tokens, num_target_bytes = 0.0, 0, 0
    for batch_index in range(num_batches):
        inputs, targets = dm.get_window_batch("val", batch_index, batch_size, block_size, device=device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            _, loss = model(inputs, targets)
        total_loss += loss.item() * targets.numel()
        num_target_tokens += targets.numel()
        num_target_bytes += sum(len(dm.decode(row.tolist()).encode("utf-8")) for row in targets)
    val_loss = total_loss / num_target_tokens
    bytes_per_token = num_target_bytes / num_target_tokens
    bits_per_byte = val_loss / math.log(2) / bytes_per_token
    return val_loss, bytes_per_token, bits_per_byte


def main() -> None:
    parser = argparse.ArgumentParser(description="val loss / bpb, HellaSwag and samples for one model")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", help="train_step_*.pt from train.py")
    source.add_argument("--hf-gpt2", action="store_true", help="real GPT-2 124M weights (reference)")
    parser.add_argument("--token-cache-dir", required=True)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--train-file-name", default="fineweb_edu_1m.txt")
    parser.add_argument("--train-split", type=float, default=0.99)
    parser.add_argument("--val-batches", type=int, default=50, help="x batch size 8 = the 400 windows training used")
    parser.add_argument("--skip-hellaswag", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    dm = HFTokenDataModule(
        model_name="gpt2", data_dir=args.data_dir, file_name=args.train_file_name,
        train_split=args.train_split, token_cache_dir=args.token_cache_dir,
    )
    if args.checkpoint:
        model, _ = load_trained_model(args.checkpoint, dm.vocab_size, args.device)
        name = args.checkpoint
    else:
        model, name = GPT2.from_pretrained("gpt2").to(args.device).eval(), "gpt2-hf"

    val_loss, bytes_per_token, bits_per_byte = val_loss_and_bits_per_byte(
        model, dm, args.val_batches, batch_size=8, block_size=model.config.max_position_embeddings, device=args.device
    )
    print(f"RESULT {name} | val_loss {val_loss:.4f} | ppl {math.exp(val_loss):.2f} "
          f"| bytes/token {bytes_per_token:.3f} | bpb {bits_per_byte:.4f}")

    if not args.skip_hellaswag:
        accuracy, std_error, num_items = hellaswag_acc_norm(model, dm.tokenizer, args.device)
        print(f"RESULT {name} | hellaswag acc_norm {accuracy:.4f} +- {std_error:.4f} (n={num_items})")

    for prompt in SAMPLE_PROMPTS:
        text = generate_text(model, dm, prompt, max_new_tokens=80, top_k=50, temperature=0.8,
                             device=args.device, seed=42)
        print(f"SAMPLE {name} | {text!r}")


if __name__ == "__main__":
    main()
