#!/usr/bin/env python3
"""Chat fine-tune the ~1B from-scratch Transformer on this machine (CPU, low RAM).

Same memory strategy as scratch_transformer/training/pretrain_1b.py: every parameter owns a tiny-state
Adafactor optimizer that steps inside a post-accumulate-grad hook, so each
gradient is applied and freed the moment it is produced. That keeps peak RSS
near the fp32 weight size (~4.4 GB) instead of the ~17 GB AdamW would need for
a 1B model, which cannot run on this 7.5 GB laptop.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

# Allow running this file directly from anywhere inside the project.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scratch_transformer.transformer import ModelConfig, create_model, set_attention_backend
from scratch_transformer.optimizer import build_adafactor_lite, set_lr as set_lr_lite
from scratch_transformer.training.chat_dataset import load_examples, make_batch

DEFAULT_DATA = [
    "data/chat_sft_greet.jsonl",
    "data/greet_fix.jsonl",
    "data/chat_sft.jsonl",
    "data/chat_polish.jsonl",
    "data/smoltalk_everyday.jsonl",
    "data/conversation_mix.jsonl",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", action="append", help="JSONL conversation file; repeatable.")
    parser.add_argument(
        "--tokenizer",
        help="Tokenizer JSON. Defaults to data/tokenizer_32k.json, then data/scratch_tokenizer.json.",
    )
    parser.add_argument(
        "--pretrained",
        help="Starting checkpoint. Defaults to checkpoints/scratch/scratch-1b-common-pile/final.pt.",
    )
    parser.add_argument("--output", default="checkpoints/scratch/scratch-1b-common-pile-chat")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--history-turns", type=int, default=2)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--cpu-affinity", default="auto", help="'auto' pins to the first --threads CPUs.")
    parser.add_argument(
        "--attention-backend",
        choices=("auto", "flash", "efficient", "math"),
        default="auto",
        help="SDPA kernel; auto uses FlashAttention-2 on CUDA and the fused CPU kernel when available.",
    )
    parser.add_argument("--save-interval", type=int, default=25)
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--resume", help="Checkpoint file to continue.")
    parser.add_argument("--seed", type=int, default=4242)
    return parser.parse_args()


def peak_or_rss_gb() -> float:
    rss_kb = 0
    with open("/proc/self/status") as handle:
        for line in handle:
            if line.startswith("VmRSS:"):
                rss_kb = int(line.split()[1])
                break
    return rss_kb / 1024 / 1024


@torch.no_grad()
def make_hook(optimizer: torch.optim.Optimizer):
    def hook(param: torch.Tensor) -> None:
        optimizer.step()
        param.grad = None

    return hook


def build_optimizers(model, lr: float, kind: str):
    """One factored optimizer per parameter, stepped inside backward."""
    if kind == "lite":
        return build_adafactor_lite(model, lr, weight_decay=0.0)
    optimizers = []
    for param in model.parameters():
        optimizer = torch.optim.Adafactor([param], lr=lr, weight_decay=0.0, foreach=False)
        param.register_post_accumulate_grad_hook(make_hook(optimizer))
        optimizers.append(optimizer)
    return optimizers


def set_lr(optimizers, lr: float, kind: str) -> None:
    if kind == "lite":
        set_lr_lite(optimizers, lr)
        return
    for optimizer in optimizers:
        optimizer.param_groups[0]["lr"] = lr


def load_checkpoint(path: Path) -> dict:
    """Memory-map the 4 GB checkpoint so loading does not double RAM usage."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except (TypeError, RuntimeError, ValueError):
        return torch.load(path, map_location="cpu", weights_only=True)


def save_checkpoint(
    path: Path, model, optimizers, config, step: int, seed: int, optimizer_kind: str
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "config": config.to_dict(),
            "step": step,
            "seed": seed,
            "optimizer_type": optimizer_kind,
            "optimizers": [optimizer.state_dict() for optimizer in optimizers],
        },
        temporary,
    )
    temporary.replace(path)


def detect_optimizer_kind(checkpoint: dict) -> str:
    kind = checkpoint.get("optimizer_type")
    if kind in {"lite", "torch", "adamw"}:
        return kind
    states = checkpoint.get("optimizers") or []
    if states and isinstance(states[0], dict) and "param_groups" in states[0]:
        return "torch"
    return "lite"


def main():
    args = parse_args()
    if min(args.steps, args.seq_len, args.batch_size) < 1:
        raise SystemExit("Steps, sequence length, and batch size must be positive.")
    torch.set_num_threads(max(1, min(args.threads, os.cpu_count() or 1)))
    if args.cpu_affinity != "none" and hasattr(os, "sched_setaffinity"):
        cpus = set(range(min(args.threads, os.cpu_count() or 1)))
        try:
            os.sched_setaffinity(0, cpus)
            print(f"Pinned process to CPUs {sorted(cpus)}", flush=True)
        except OSError as error:
            print(f"Could not set CPU affinity: {error}", flush=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    attention_backend = set_attention_backend(args.attention_backend)

    if args.tokenizer:
        tokenizer_path = Path(args.tokenizer)
    else:
        tokenizer_path = next(
            (candidate for candidate in (
                Path("data/tokenizer_32k.json"),
                Path("data/scratch_tokenizer.json"),
            ) if candidate.is_file()),
            Path("data/tokenizer_32k.json"),
        )
    if not tokenizer_path.is_file():
        raise SystemExit(f"Missing tokenizer: {tokenizer_path}.")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    pad_id = tokenizer.token_to_id("<|pad|>")

    data_paths = [Path(value) for value in (args.data or DEFAULT_DATA)]
    examples = []
    for path in data_paths:
        found = load_examples(path, tokenizer, args.seq_len, args.history_turns)
        examples.extend(found)
        print(f"  {path.name}: {len(found):,} assistant-turn examples", flush=True)
    if len(examples) < 100:
        raise SystemExit("Too few conversation examples to fine-tune on.")
    random.Random(args.seed).shuffle(examples)
    held_out = max(4, min(64, len(examples) // 100))
    validation, training = examples[:held_out], examples[held_out:]
    print(f"Total: {len(training):,} training / {len(validation):,} validation examples", flush=True)

    output = Path(args.output)
    checkpoint = None
    optimizer_kind = "lite"
    if args.resume:
        checkpoint = load_checkpoint(Path(args.resume))
        config = ModelConfig.from_dict(checkpoint["config"])
        config.dropout = 0.0
        model = create_model(config).to(device)
        model.load_state_dict(checkpoint["model"])
        start_step = int(checkpoint["step"])
        args.seed = int(checkpoint.get("seed", args.seed))
        optimizer_kind = detect_optimizer_kind(checkpoint)
    else:
        if args.pretrained:
            pretrained = Path(args.pretrained)
        else:
            pretrained = next(
                (candidate for candidate in (
                    Path("checkpoints/scratch/scratch-1b-common-pile/final.pt"),
                    Path("checkpoints/scratch/scratch-1b-common-pile/latest.pt"),
                    Path("checkpoints/scratch/scratch-1b/final.pt"),
                ) if candidate.is_file()),
                Path("checkpoints/scratch/scratch-1b-common-pile/final.pt"),
            )
        if not pretrained.is_file():
            raise SystemExit(f"Pretrained checkpoint not found: {pretrained}. Train it first.")
        checkpoint = load_checkpoint(pretrained)
        config = ModelConfig.from_dict(checkpoint["config"])
        config.dropout = 0.0
        model = create_model(config).to(device)
        model.load_state_dict(checkpoint["model"])
        del checkpoint
        checkpoint = None
        start_step = 0
    if args.seq_len > config.max_seq_len:
        raise SystemExit(f"Sequence length exceeds model context ({config.max_seq_len}).")

    optimizers = build_optimizers(model, args.learning_rate, optimizer_kind)
    if checkpoint is not None and checkpoint.get("optimizers"):
        for optimizer, state in zip(optimizers, checkpoint["optimizers"]):
            optimizer.load_state_dict(state)
        del checkpoint
    checkpoint = None

    print(
        f"Loaded {model.parameter_count():,} parameters; start step {start_step}; "
        f"rss {peak_or_rss_gb():.2f} GB; device {device.type}; "
        f"optimizer {optimizer_kind}; attention {attention_backend}",
        flush=True,
    )

    def evaluate() -> float:
        model.eval()
        losses = []
        with torch.no_grad():
            for _ in range(args.eval_batches):
                x, y = make_batch(validation, args.batch_size, args.seq_len, pad_id, device)
                losses.append(model(x, y)["loss"].item())
        model.train()
        return sum(losses) / len(losses)

    model.train()
    started = time.time()
    elapsed_per_step: list[float] = []
    for step in range(start_step + 1, args.steps + 1):
        progress = (step - start_step) / max(1, args.steps - start_step)
        warmup = min(1.0, step / max(1, args.warmup))
        lr = args.learning_rate * warmup * 0.5 * (1 + math.cos(math.pi * progress))
        lr = max(lr, args.learning_rate * 0.1)
        set_lr(optimizers, lr, optimizer_kind)

        step_start = time.time()
        x, y = make_batch(training, args.batch_size, args.seq_len, pad_id, device)
        loss = model(x, y)["loss"]
        if not torch.isfinite(loss):
            raise SystemExit(f"Loss became non-finite at step {step}; aborting.")
        loss.backward()  # per-parameter Adafactor steps run inside backward
        elapsed = time.time() - step_start
        elapsed_per_step.append(elapsed)

        if step == 1 or step % 10 == 0:
            avg = sum(elapsed_per_step[-20:]) / len(elapsed_per_step[-20:])
            remaining = avg * (args.steps - step)
            print(
                f"step {step:>5}/{args.steps} | chat loss {loss.item():.4f} | lr {lr:.2e} | "
                f"{avg:.1f}s/step | eta {remaining / 60:.0f}m | rss {peak_or_rss_gb():.2f} GB",
                flush=True,
            )
        if step % args.eval_interval == 0 or step == args.steps:
            print(f"  validation loss: {evaluate():.4f}", flush=True)
        if step % args.save_interval == 0 or step == args.steps:
            save_checkpoint(output / "latest.pt", model, optimizers, config, step, args.seed, optimizer_kind)
            print(f"  saved checkpoint at step {step} (rss {peak_or_rss_gb():.2f} GB)", flush=True)

    final_path = output / "final.pt"
    save_checkpoint(final_path, model, optimizers, config, args.steps, args.seed, optimizer_kind)
    total = time.time() - started
    print(
        f"Saved chat-trained model to {final_path.resolve()} "
        f"({total / 60:.1f} min for {args.steps - start_step} steps)",
        flush=True,
    )


if __name__ == "__main__":
    main()
