#!/usr/bin/env python3
"""Tokenize a downloaded corpus into contiguous uint16 caches.

The cache layout matches the trainers:

    <output>/train_tokens.u16
    <output>/validation_tokens.u16

Point ``--data`` at a downloaded directory such as ``data/common-pile-mix`` (which
contains ``<source>/train.jsonl`` files) or at one text/JSONL file.  Re-running
is cheap: the cache is rebuilt only when a source file or the tokenizer is
newer than the cache.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from tokenizers import Tokenizer

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scratch_transformer.dataset import load_or_build_tokens


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/common-pile-mix", help="Corpus file or directory.")
    parser.add_argument("--tokenizer", default="data/tokenizer_32k.json")
    parser.add_argument("--output", default="checkpoints/scratch/scratch-1b-common-pile")
    parser.add_argument("--splits", default="train,validation")
    parser.add_argument("--force", action="store_true", help="Rebuild even if the cache is current.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer_path = Path(args.tokenizer)
    if not tokenizer_path.is_file():
        raise SystemExit(f"Tokenizer not found: {tokenizer_path}. Run scratch_transformer/tokenization/train_tokenizer.py.")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    for split in [value.strip() for value in args.splits.split(",") if value.strip()]:
        cache_path = output / f"{split}_tokens.u16"
        if args.force:
            cache_path.unlink(missing_ok=True)
        started = time.time()
        print(f"== {split} ==", flush=True)
        tokens = load_or_build_tokens(
            args.data,
            cache_path,
            tokenizer,
            tokenizer_path,
            split=split,
        )
        print(
            f"{split}: {len(tokens):,} tokens, {len(tokens) * 2 / 1e9:.2f} GB cache "
            f"({time.time() - started:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
