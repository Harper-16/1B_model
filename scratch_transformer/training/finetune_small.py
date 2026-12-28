#!/usr/bin/env python3
"""Chat fine-tune the small 15M Scratch Transformer on JSONL conversations."""

import argparse
import os
import random
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

# Allow running this file directly from anywhere inside the project.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scratch_transformer.training.chat_dataset import load_examples, make_batch
from scratch_transformer.transformer import ModelConfig, create_model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="JSONL conversation data to learn from.")
    parser.add_argument("--tokenizer", default="data/scratch_tokenizer.json")
    parser.add_argument("--pretrained", required=True, help="Starting scratch checkpoint; it is left unchanged.")
    parser.add_argument("--output", default="checkpoints/scratch/scratch-finetune-experiment")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--history-turns", type=int, default=2, help="Keep this many recent user/assistant exchanges in each training prompt.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--dropout", type=float, help="Dropout probability during fine-tuning; defaults to the checkpoint setting (0.1 for older checkpoints).")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--seed", type=int, default=4242)
    return parser.parse_args()


def save_checkpoint(path, model, optimizer, config, step):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
         "config": config.to_dict(), "step": step},
        temporary,
    )
    temporary.replace(path)


def main():
    args = parse_args()
    if min(args.steps, args.batch_size) < 1 or not 6 <= args.seq_len <= 512:
        raise SystemExit("Steps and batch size must be positive; sequence length must be 6–512 tokens.")
    torch.set_num_threads(max(1, min(args.threads, os.cpu_count() or 1)))
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = Tokenizer.from_file(args.tokenizer)
    examples = load_examples(Path(args.data), tokenizer, args.seq_len, args.history_turns)
    pad_id = tokenizer.token_to_id("<|pad|>")
    checkpoint = torch.load(args.pretrained, map_location="cpu", weights_only=True)
    config = ModelConfig.from_dict(checkpoint["config"])
    if args.dropout is not None:
        if not 0.0 <= args.dropout < 1.0:
            raise SystemExit("--dropout must be in the range [0, 1).")
        config.dropout = args.dropout
    if args.seq_len > config.max_seq_len:
        raise SystemExit(f"Sequence length exceeds model context ({config.max_seq_len}).")
    model = create_model(config).to(device)
    model.load_state_dict(checkpoint["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    output = Path(args.output)
    print(f"Loaded {model.parameter_count():,} pretrained-from-scratch parameters.")
    print(f"Assistant-turn examples: {len(examples):,}; history window: {args.history_turns} turns; dropout: {config.dropout:g}; device: {device}; steps: {args.steps:,}")

    model.train()
    for step in range(1, args.steps + 1):
        x, y = make_batch(examples, args.batch_size, args.seq_len, pad_id, device)
        loss = model(x, y)["loss"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 20 == 0:
            print(f"step {step:>5}/{args.steps} | chat loss {loss.item():.4f}")
        if step % args.save_interval == 0 or step == args.steps:
            save_checkpoint(output / "latest.pt", model, optimizer, config, step)

    final_path = output / "final.pt"
    save_checkpoint(final_path, model, optimizer, config, args.steps)
    print(f"Saved chat-trained model to {final_path.resolve()}")


if __name__ == "__main__":
    main()
