#!/usr/bin/env python3
"""Corpus discovery, tokenization, and batching helpers.

The original project stored one document per line in ``train.txt``.  The
Common Pile download uses JSONL so that newlines inside a document
survive.  Both formats are supported here, and a directory can contain many
``*/train.jsonl`` shards which are tokenized into one contiguous ``u16`` cache.
"""

from __future__ import annotations

import json
import time
from array import array
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import torch
from tokenizers import Tokenizer

TEXT_SUFFIXES = (".jsonl", ".json", ".txt")


def discover_corpus(path: str | Path, split: str = "train") -> list[Path]:
    """Return the files that make up a corpus split.

    ``path`` may be a single file or a directory.  For a directory, the
    downloader layout ``<dir>/<source>/<split>.jsonl`` is preferred; otherwise
    any ``<split>.*`` file below the directory is used.
    """
    root = Path(path)
    if root.is_file():
        return [root]
    if not root.exists():
        raise SystemExit(f"Missing text corpus: {root}")
    preferred = sorted(root.glob(f"*/{split}.jsonl"))
    if preferred:
        return preferred
    preferred = sorted(root.glob(f"*/{split}.txt"))
    if preferred:
        return preferred
    files = sorted(
        candidate
        for suffix in TEXT_SUFFIXES
        for candidate in root.rglob(f"{split}{suffix}")
        if candidate.is_file()
    )
    if not files:
        raise SystemExit(
            f"No {split} corpus files found under {root}. Expected "
            f"*/{split}.jsonl or *{split}.txt."
        )
    return files


def iter_documents(path: Path) -> Iterable[str]:
    """Yield document text from a ``.jsonl`` or one-document-per-line file."""
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        if path.suffix in {".jsonl", ".json"}:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = row.get("text")
                if isinstance(text, str) and text.strip():
                    yield text
        else:
            for line in handle:
                text = line.strip()
                if text:
                    yield text


def cache_is_current(sources: list[Path], cache_path: Path, tokenizer_path: Path) -> bool:
    if not cache_path.is_file() or cache_path.stat().st_size < 2:
        return False
    cache_mtime = cache_path.stat().st_mtime
    newest_source = max(path.stat().st_mtime for path in sources)
    if tokenizer_path.is_file():
        newest_source = max(newest_source, tokenizer_path.stat().st_mtime)
    return cache_mtime >= newest_source


def tokenize_corpus(
    sources: list[Path],
    cache_path: Path,
    tokenizer: Tokenizer,
    tokenizer_path: Path | None = None,
    log: Callable[[str], None] = print,
) -> int:
    """Tokenize all ``sources`` into one uint16 cache with EOS between docs."""
    eos_id = tokenizer.token_to_id("<|eos|>")
    if eos_id is None:
        raise SystemExit("Tokenizer must contain <|eos|>.")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(cache_path.suffix + ".tmp")

    token_count = 0
    document_count = 0
    buffer = array("H")
    started = time.time()
    last_log = started
    batch: list[str] = []

    def flush_batch() -> None:
        nonlocal token_count, document_count, buffer
        if not batch:
            return
        for encoding in tokenizer.encode_batch(batch, add_special_tokens=False):
            ids = encoding.ids
            buffer.extend(ids)
            buffer.append(eos_id)
            token_count += len(ids) + 1
            document_count += 1
        batch.clear()
        if len(buffer) >= 2_000_000:
            buffer.tofile(handle)
            buffer = array("H")

    with temporary.open("wb") as handle:
        for source in sources:
            log(f"  tokenizing {source} ...")
            for text in iter_documents(source):
                batch.append(text)
                if len(batch) >= 256:
                    flush_batch()
                now = time.time()
                if now - last_log >= 20:
                    elapsed = max(1e-9, now - started)
                    log(
                        f"    {document_count:,} docs | {token_count / 1e9:.3f} B tokens | "
                        f"{token_count / elapsed:,.0f} tokens/s"
                    )
                    last_log = now
        flush_batch()
        if buffer:
            buffer.tofile(handle)

    temporary.replace(cache_path)
    elapsed = max(1e-9, time.time() - started)
    log(
        f"Tokenized {document_count:,} documents into {token_count:,} tokens "
        f"({token_count / elapsed:,.0f} tokens/s) -> {cache_path}"
    )
    return token_count


def load_or_build_tokens(
    text_path: str | Path,
    cache_path: Path,
    tokenizer: Tokenizer,
    tokenizer_path: Path | None = None,
    split: str = "train",
    log: Callable[[str], None] = print,
) -> np.memmap:
    """Discover a split, tokenize it if the cache is stale, and memory-map it."""
    sources = discover_corpus(text_path, split=split)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    current = tokenizer_path is not None and cache_is_current(sources, cache_path, tokenizer_path)
    if tokenizer_path is None:
        current = cache_path.is_file() and cache_path.stat().st_size >= 2
        current = current and cache_path.stat().st_mtime >= max(
            path.stat().st_mtime for path in sources
        )
    if not current:
        tokenize_corpus(sources, cache_path, tokenizer, tokenizer_path, log=log)
    tokens = np.memmap(cache_path, dtype=np.uint16, mode="r")
    if len(tokens) == 0:
        raise SystemExit(f"Token cache is empty: {cache_path}")
    return tokens


def get_batch(
    tokens: np.memmap,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a contiguous next-token batch with one allocation."""
    if len(tokens) <= seq_len:
        raise SystemExit("Corpus is too small for the requested sequence length.")
    starts = np.random.randint(0, len(tokens) - seq_len, size=batch_size)
    samples = np.empty((batch_size, seq_len), dtype=np.int64)
    for index, start in enumerate(starts):
        samples[index] = tokens[start : start + seq_len]
    batch = torch.from_numpy(samples)
    if device.type != "cpu":
        batch = batch.to(device)
    return batch, batch
