from __future__ import annotations

import glob
from pathlib import Path
from typing import Iterable

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, TensorDataset


def _expand_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _first_text_column(column_names: list[str]) -> str:
    if "text" in column_names:
        return "text"
    if not column_names:
        raise ValueError("Dataset has no columns.")
    return column_names[0]


def _load_wikitext(root: Path, split: str, variant: str):
    data_dir = root / variant
    files = sorted(glob.glob(str(data_dir / f"{split}-*.parquet")))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {data_dir} for split={split!r}.")
    return load_dataset("parquet", data_files={split: files}, split=split)


def _load_c4(root: Path, split: str, shards: int):
    c4_en_dir = root if root.name == "en" else root / "en"
    if split == "train":
        pattern = "c4-train.*.json.gz"
    elif split in {"validation", "valid", "val"}:
        pattern = "c4-validation.*.json.gz"
        split = "validation"
    else:
        raise ValueError(f"Unsupported C4 split: {split!r}. Use train or validation.")
    files = sorted(glob.glob(str(c4_en_dir / pattern)))[:shards]
    if not files:
        raise FileNotFoundError(f"No C4 {pattern} shards found under {c4_en_dir}.")
    return load_dataset("json", data_files={split: files}, split=split)


def iter_texts(
    dataset_name: str,
    split: str,
    wikitext_root: str | Path,
    c4_root: str | Path,
    wikitext_variant: str,
    c4_shards: int,
) -> Iterable[str]:
    if dataset_name == "wikitext":
        ds = _load_wikitext(_expand_path(wikitext_root), split, wikitext_variant)
    elif dataset_name == "c4":
        ds = _load_c4(_expand_path(c4_root), split, c4_shards)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    text_column = _first_text_column(ds.column_names)
    for row in ds:
        text = row.get(text_column)
        if isinstance(text, str) and text.strip():
            yield text


def build_token_blocks(
    tokenizer,
    dataset_name: str,
    split: str,
    seq_len: int,
    num_sequences: int,
    wikitext_root: str | Path = "~/datasets/wikitext",
    c4_root: str | Path = "~/datasets/c4",
    wikitext_variant: str = "wikitext-103-raw-v1",
    c4_shards: int = 1,
) -> torch.Tensor:
    """Return fixed-length token blocks with no padding.

    Blocks are length `seq_len`. Loss is computed by predicting token t+1 from
    token t, so each block contributes `seq_len - 1` labels.
    """

    if seq_len < 2:
        raise ValueError("--seq-len must be at least 2.")
    if num_sequences < 1:
        raise ValueError("--num-sequences must be at least 1.")

    eos_id = tokenizer.eos_token_id
    token_buffer: list[int] = []
    blocks: list[list[int]] = []

    for text in iter_texts(
        dataset_name,
        split,
        wikitext_root,
        c4_root,
        wikitext_variant,
        c4_shards,
    ):
        token_buffer.extend(tokenizer.encode(text, add_special_tokens=False))
        if eos_id is not None:
            token_buffer.append(eos_id)

        while len(token_buffer) >= seq_len and len(blocks) < num_sequences:
            blocks.append(token_buffer[:seq_len])
            del token_buffer[:seq_len]

        if len(blocks) >= num_sequences:
            break

    if len(blocks) < num_sequences:
        raise RuntimeError(
            f"Only built {len(blocks)} token blocks; requested {num_sequences}. "
            "Use fewer sequences or a different dataset split."
        )

    return torch.tensor(blocks, dtype=torch.long)


def make_dataloader(blocks: torch.Tensor, batch_size: int) -> DataLoader:
    if batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")
    return DataLoader(TensorDataset(blocks), batch_size=batch_size, shuffle=False)
