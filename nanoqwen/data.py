import json
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer


def _sanitize_name(name: str) -> str:
    return name.replace("/", "_").replace(" ", "_")


def _iter_line_batches(path: Path, batch_size: int = 1024) -> Iterator[list[str]]:
    batch: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            batch.append(line.rstrip("\n"))
            if len(batch) >= batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


class HFTokenDataModule:
    """HF-tokenizer data module with disk token cache + memmap batching.

    If val_file_name is provided, train/val are loaded from separate files.
    Otherwise, data is loaded from one file and split by train_split.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-0.6B",
        data_dir: str = "data",
        file_name: str = "input.txt",
        val_file_name: str | None = None,
        train_split: float = 0.9,
        token_cache_dir: str = "data/cache",
        rebuild_token_cache: bool = False,
        window_seed: int = 1337,
    ) -> None:
        if not (0.0 < train_split < 1.0):
            raise ValueError("train_split must be between 0 and 1")

        self.data_path = Path(data_dir) / file_name
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_path}")

        self.val_data_path = Path(data_dir) / val_file_name if val_file_name else None
        if self.val_data_path is not None and not self.val_data_path.exists():
            raise FileNotFoundError(f"Validation data file not found: {self.val_data_path}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # Use full tokenizer length (includes added/special tokens) for safe embedding size.
        self.vocab_size = len(self.tokenizer)
        self.train_split = train_split

        self.cache_dir = Path(token_cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Shuffled windowing. Pass the same window_seed on every rank (args.seed, not seed + rank):
        # all ranks must share one window order, so that their slices of it never overlap.
        self.window_seed = window_seed
        self._window_order_by_epoch: dict[int, np.ndarray] = {}

        if self.val_data_path is not None:
            train_bin, train_count = self._build_or_load_cache(self.data_path, "train", rebuild_token_cache)
            val_bin, val_count = self._build_or_load_cache(self.val_data_path, "val", rebuild_token_cache)
            self.train_data = np.memmap(train_bin, dtype=np.uint32, mode="r", shape=(train_count,))
            self.val_data = np.memmap(val_bin, dtype=np.uint32, mode="r", shape=(val_count,))
        else:
            full_bin, full_count = self._build_or_load_cache(self.data_path, "full", rebuild_token_cache)
            full_data = np.memmap(full_bin, dtype=np.uint32, mode="r", shape=(full_count,))
            split_idx = int(full_count * self.train_split)
            self.train_data = full_data[:split_idx]
            self.val_data = full_data[split_idx:]

        if len(self.train_data) < 2 or len(self.val_data) < 2:
            raise ValueError("Train/val split too small after tokenization")

        print(
            f"token_cache: train_tokens={len(self.train_data):,} | "
            f"val_tokens={len(self.val_data):,}"
        )

    def _cache_prefix(self, src_path: Path, split_name: str) -> Path:
        tok_name = _sanitize_name(self.tokenizer.name_or_path)
        stem = f"{src_path.stem}.{split_name}.{tok_name}"
        return self.cache_dir / stem

    def _build_or_load_cache(self, src_path: Path, split_name: str, rebuild: bool) -> tuple[Path, int]:
        prefix = self._cache_prefix(src_path, split_name)
        bin_path = prefix.with_suffix(".tokens.bin")
        meta_path = prefix.with_suffix(".tokens.meta.json")

        if (not rebuild) and bin_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            # The file name can lose the tokenizer name (with_suffix eats ".gpt2"), so check the meta.
            if meta.get("tokenizer") != self.tokenizer.name_or_path:
                raise ValueError(
                    f"Token cache {bin_path} was built with tokenizer {meta.get('tokenizer')!r}, "
                    f"not {self.tokenizer.name_or_path!r}. Use another --token-cache-dir or --rebuild-token-cache."
                )
            return bin_path, int(meta["num_tokens"])

        newline_ids = self.tokenizer.encode("\n", add_special_tokens=False)
        num_tokens = 0

        with bin_path.open("wb") as fout:
            for lines in _iter_line_batches(src_path, batch_size=1024):
                enc = self.tokenizer(lines, add_special_tokens=False, verbose=False)
                for ids in enc["input_ids"]:
                    if ids:
                        arr = np.asarray(ids, dtype=np.uint32)
                        arr.tofile(fout)
                        num_tokens += int(arr.size)
                    if newline_ids:
                        nl = np.asarray(newline_ids, dtype=np.uint32)
                        nl.tofile(fout)
                        num_tokens += int(nl.size)

        meta = {
            "source_file": str(src_path),
            "split_name": split_name,
            "tokenizer": self.tokenizer.name_or_path,
            "dtype": "uint32",
            "num_tokens": num_tokens,
            "bin_path": str(bin_path),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return bin_path, num_tokens

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def _window_order(self, epoch: int, num_train_windows: int) -> np.ndarray:
        """Return the shuffled order of train windows for one epoch (cached, same on every rank).

        Args:
            epoch: 0 for the first pass over the data, 1 for the second, ...
            num_train_windows: n, computed in get_window_batch.

        Returns:
            int64 array of shape [n]: a permutation of 0 .. n - 1.
        """
        if epoch not in self._window_order_by_epoch:
            generator = torch.Generator()
            generator.manual_seed(self.window_seed + epoch)
            self._window_order_by_epoch[epoch] = torch.randperm(num_train_windows, generator=generator).numpy()
        return self._window_order_by_epoch[epoch]

    def get_window_batch(
        self,
        split: str,
        batch_index: int,
        batch_size: int,
        block_size: int,
        device: str | torch.device = "cpu",
        rank: int = 0,
        world_size: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the batch_index-th batch of whole windows: shuffled for train, in file order for val.

        Window w covers inputs data[w*T : w*T + T] and targets data[w*T + 1 : w*T + T + 1]:
        inputs never overlap, and the last window needs one spare token for its final target.
        Nothing changes between calls (the shuffled order depends only on window_seed and the
        epoch), so the same arguments always give the same batch: that is what makes resume exact. In DDP, ranks take adjacent, non-overlapping slices of the same order.

        Args:
            split: "train" or "val".
            batch_index: global micro-batch counter. Train: step * grad_accum_steps + micro_step.
                Val: 0 .. eval_iters - 1, so every eval measures the same text.
            batch_size: B, windows per rank in this micro-batch.
            block_size: T, tokens per window.
            device: where to put the tensors.
            rank: this process's DDP rank.
            world_size: number of DDP processes.

        Returns:
            x: [B, T] int64 input ids.
            y: [B, T] int64 target ids: y[:, t] is the token after x[:, t].
        """
        if split not in {"train", "val"}:
            raise ValueError("split must be one of {'train', 'val'}")
        data = self.train_data if split == "train" else self.val_data
        num_windows = (len(data) - 1) // block_size  # whole windows that fit, keeping 1 spare token for the last target

        # Positions count windows handed out since step 0. Each batch_index hands out
        # world_size * batch_size of them; rank r takes the r-th group of batch_size.
        first_position = batch_index * world_size * batch_size + rank * batch_size

        # Map each position to a window id. Train: look it up in that epoch's shuffled order, computing the
        # epoch per row because one batch can cross an epoch boundary. Val: file order, wrapping at the end.
        positions = [first_position + i for i in range(batch_size)]
        if split == "train":
            epochs = [pos // num_windows for pos in positions]
            offsets = [pos % num_windows for pos in positions]
            window_ids = [self._window_order(ep, num_windows)[off] for ep, off in zip(epochs, offsets)]
        elif split == "val":
            window_ids = [position % num_windows for position in positions]

        x_np = np.empty((batch_size, block_size), dtype=np.int64)
        y_np = np.empty((batch_size, block_size), dtype=np.int64)

        # Window w starts at token w * T: inputs are its T tokens, targets the same span one token later.
        for i, window_id in enumerate(window_ids):
            window_start = window_id * block_size
            x_np[i] = data[window_start : window_start + block_size]
            y_np[i] = data[window_start + 1 : window_start + block_size + 1]

        x = torch.from_numpy(x_np)
        y = torch.from_numpy(y_np)
        return x.to(device), y.to(device)


__all__ = ["HFTokenDataModule"]
