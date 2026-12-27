"""Chat-example loading and batching shared by the small and 1B fine-tuners."""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROLE_TOKENS = {
    "system": "<|system|>",
    "user": "<|user|>",
    "assistant": "<|assistant|>",
}


def load_examples(path: Path, tokenizer: Tokenizer, seq_len: int, history_turns: int = 2):
    if not path.is_file():
        raise SystemExit(f"Chat data not found: {path}.")
    token_ids = {name: tokenizer.token_to_id(token) for name, token in ROLE_TOKENS.items()}
    token_ids["end"] = tokenizer.token_to_id("<|end|>")
    token_ids["bos"] = tokenizer.token_to_id("<|bos|>")
    if any(value is None for value in token_ids.values()):
        raise SystemExit(
            "Tokenizer is missing chat special tokens; rebuild it with "
            "scratch_transformer/tokenization/train_tokenizer.py."
        )
    if history_turns < 1:
        raise SystemExit("--history-turns must be at least 1.")

    examples = []
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            messages = row.get("messages")
            if not isinstance(messages, list):
                continue

            # Each assistant answer is its own example. Retain whole message
            # boundaries and the same recent-turn window used by chat inference.
            history = []
            for message in messages:
                role = message.get("role")
                content = message.get("content")
                if role not in ROLE_TOKENS or not isinstance(content, str):
                    continue
                block = [token_ids[role], *tokenizer.encode(content).ids, token_ids["end"]]
                if role == "assistant" and len(block) > 2:
                    systems = [item for item in history if item[0] == token_ids["system"]]
                    turns = [item for item in history if item[0] != token_ids["system"]]
                    turns = turns[-(history_turns * 2):]
                    response = block[1:]
                    # Leave space for BOS, a minimal user message, and the
                    # assistant marker even when an answer is very long.
                    response = response[:max(2, seq_len - 4)]
                    response[-1] = token_ids["end"]

                    def make_prefix():
                        ids = [token_ids["bos"]]
                        for item in systems + turns:
                            ids.extend(item)
                        ids.append(token_ids["assistant"])
                        return ids

                    prefix = make_prefix()
                    while len(prefix) + len(response) > seq_len and len(turns) > 1:
                        turns.pop(0)
                        prefix = make_prefix()
                    if len(prefix) + len(response) > seq_len and systems:
                        systems = []
                        prefix = make_prefix()
                    if len(prefix) + len(response) > seq_len and turns:
                        latest = turns[-1]
                        max_block_tokens = max(2, seq_len - len(response) - len(prefix) + len(latest))
                        turns[-1] = latest[:max_block_tokens - 1] + [token_ids["end"]]
                        prefix = make_prefix()
                    if len(prefix) + len(response) > seq_len:
                        response = response[:max(2, seq_len - len(prefix))]
                        response[-1] = token_ids["end"]
                    if len(prefix) + len(response) <= seq_len and len(response) >= 2:
                        ids = prefix + response
                        labels = [-100] * len(prefix) + response
                        examples.append((ids, labels))
                history.append(block)

    if not examples:
        raise SystemExit("No usable assistant replies were found in the conversation data.")
    return examples


def make_batch(examples, batch_size, seq_len, pad_id, device):
    chosen = random.choices(examples, k=batch_size)
    inputs, labels = [], []
    for ids, targets in chosen:
        padding = seq_len - len(ids)
        inputs.append(ids + [pad_id] * padding)
        labels.append(targets + [-100] * padding)
    return torch.tensor(inputs, dtype=torch.long, device=device), torch.tensor(
        labels, dtype=torch.long, device=device
    )
