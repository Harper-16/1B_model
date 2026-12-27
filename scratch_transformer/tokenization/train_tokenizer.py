#!/usr/bin/env python3
"""Train a byte-level BPE tokenizer on the downloaded corpus and chat data.

The upgraded 32k vocabulary is a speed feature: it packs more characters into
each token than the original 8k vocabulary, so the same 1B model sees more text
per training step.  The tokenizer is balanced across source directories so
YouTube transcripts do not drown out books, papers, or Stack Exchange code.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = [
    "<|pad|>",
    "<|unk|>",
    "<|bos|>",
    "<|eos|>",
    "<|end|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--text",
        action="append",
        default=None,
        help="Corpus file or directory; repeatable. Default: data/common-pile-mix",
    )
    parser.add_argument(
        "--chat-data",
        action="append",
        default=None,
        help="Conversation JSONL; repeatable. Default: data/chat_*.jsonl and data/*_mix.jsonl",
    )
    parser.add_argument("--output", default="data/tokenizer_32k.json")
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument(
        "--max-chars",
        type=int,
        default=300_000_000,
        help="Character budget sampled from the corpus for tokenizer training.",
    )
    parser.add_argument(
        "--chat-max-chars",
        type=int,
        default=8_000_000,
        help="Character budget for conversation data.",
    )
    return parser.parse_args()


def corpus_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    files = sorted(root.glob("*/train.jsonl"))
    if files:
        return files
    files = sorted(root.glob("*/train.txt"))
    if files:
        return files
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix in {".jsonl", ".txt"}
    )


def iter_text_file(path: Path, limit: int):
    chars = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        if path.suffix in {".jsonl", ".json"}:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    text = json.loads(line).get("text") or ""
                except json.JSONDecodeError:
                    continue
                if not text:
                    continue
                yield text
                chars += len(text)
                if chars >= limit:
                    return
        else:
            for line in handle:
                text = line.strip()
                if not text:
                    continue
                yield text
                chars += len(text)
                if chars >= limit:
                    return


def iter_chat_file(path: Path, limit: int):
    chars = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            for message in row.get("messages", []):
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    yield content.strip()
                    chars += len(content)
                    if chars >= limit:
                        return


def training_lines(args):
    roots = [Path(value) for value in (args.text or ["data/common-pile-mix"])]
    files = []
    for root in roots:
        files.extend(corpus_files(root))
    files = [path for path in files if path.is_file()]
    if not files:
        raise SystemExit(
            f"No corpus files found in {roots}. Run data_preparation/download_common_pile.py first."
        )

    # Give every source an equal slice of the tokenizer budget.  Small sources
    # simply stop early; the leftover budget is not needed for a stable BPE.
    per_file = max(1_000_000, args.max_chars // len(files))
    print(f"Tokenizer sample: {len(files)} files, up to {per_file:,} chars each")
    for path in files:
        print(f"  {path}")
        yield from iter_text_file(path, per_file)

    chat_paths = []
    if args.chat_data:
        chat_paths = [Path(value) for value in args.chat_data]
    else:
        chat_paths = sorted(Path("data").glob("chat_*.jsonl")) + sorted(
            Path("data").glob("*_mix.jsonl")
        )
    chat_paths = [path for path in chat_paths if path.is_file()]
    if chat_paths:
        per_chat = max(500_000, args.chat_max_chars // len(chat_paths))
        for path in chat_paths:
            print(f"  {path} (chat)")
            yield from iter_chat_file(path, per_chat)


def main():
    args = parse_args()
    if args.vocab_size <= len(SPECIAL_TOKENS) + 256:
        raise SystemExit("Choose a vocabulary size greater than the byte alphabet and special tokens.")

    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator(training_lines(args), trainer=trainer)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output))
    print(f"Saved {tokenizer.get_vocab_size():,}-token tokenizer to {output}")


if __name__ == "__main__":
    main()
