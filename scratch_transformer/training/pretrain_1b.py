#!/usr/bin/env python3
"""Pretrain the ~1B from-scratch Transformer on CPU (low RAM) or CUDA.

CPU path (this laptop)
----------------------
* 32k tokenizer: ~20% fewer tokens for the same text.
* RoPE tables cached per device/dtype instead of rebuilt in every layer.
* Native grouped-query attention when PyTorch supports it.
* Fused RMSNorm, optional ``torch.compile``, optional activation checkpointing.
* From-scratch factored Adafactor (``scratch_transformer/optimizer.py``) stepped from a
  post-accumulate-grad hook: gradients are consumed and freed one parameter at
  a time, so peak RSS stays near the fp32 weight size (~4.4 GB) instead of the
  ~17 GB AdamW would need for a 1B model.
* Defaults tuned for the i5-1335U: 8 threads pinned to CPUs 0-7.  Using all 12
  logical CPUs is ~2-3x slower because the E-cores contend for memory
  bandwidth.

CUDA path (the video's setup)
-----------------------------
Pass ``--device cuda`` to use a normal fused AdamW/Adafactor, gradient
accumulation, bf16/fp16 autocast, and FlashAttention through PyTorch SDPA.
Use ``--optimizer torch --amp --amp-dtype fp16`` on a 16 GB T4; use
``--optimizer adamw --amp --amp-dtype bf16`` on A100/H100 for full speed.

Note: a 1B fp32 model still needs ~4.4 GB just for weights.  Close Chrome,
Discord, and other large applications before CPU training; this laptop has
7.5 GB of RAM.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

# Allow running this file directly from anywhere inside the project.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scratch_transformer.dataset import get_batch, load_or_build_tokens
from scratch_transformer.optimizer import build_adafactor_lite, set_lr as set_lr_lite
from scratch_transformer.transformer import (
    ModelConfig,
    create_model,
    set_attention_backend,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-text", default="data/common-pile-mix")
    parser.add_argument("--validation-text", default="data/common-pile-mix")
    parser.add_argument("--tokenizer", default="data/tokenizer_32k.json")
    parser.add_argument("--output", default="checkpoints/scratch/scratch-1b-common-pile")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument(
        "--tokens",
        type=int,
        default=0,
        help="Train on this many tokens; overrides --steps (0 = use --steps).",
    )
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-2)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=0.0,
        help="Global gradient-norm clip for fused GPU optimizers (0 = off).",
    )
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--cpu-affinity",
        default="auto",
        help="'auto' pins to the first --threads logical CPUs; 'none' disables.",
    )
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=2)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--resume", help="Checkpoint file to continue, or 'auto' for <output>/latest.pt.")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--optimizer",
        choices=("auto", "lite", "torch", "adamw"),
        default="auto",
        help=(
            "auto = AdafactorLite on CPU, fused AdamW on CUDA. torch = per-parameter "
            "Adafactor on CPU, fused Adafactor on CUDA (use this to fit a T4)."
        ),
    )
    parser.add_argument("--compile", action="store_true", help="Use torch.compile (slower startup, faster steps).")
    parser.add_argument(
        "--grad-checkpointing",
        action="store_true",
        help="Recompute activations in backward to save RAM (slower, allows bigger batches).",
    )
    parser.add_argument("--amp", action="store_true", help="Low-precision autocast on CUDA.")
    parser.add_argument(
        "--amp-dtype",
        choices=("bf16", "fp16"),
        default="bf16",
        help="Autocast dtype. T4 GPUs need fp16; A100/H100 prefer bf16.",
    )
    parser.add_argument(
        "--attention-backend",
        choices=("auto", "flash", "efficient", "math"),
        default="auto",
        help=(
            "SDPA kernel. auto picks the fastest available backend (FlashAttention-2 "
            "on CUDA); flash forces the fused kernel, which also exists in recent "
            "CPU builds."
        ),
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--matmul-precision",
        choices=("highest", "high", "medium"),
        default="highest",
        help="CPU/GPU float32 matmul precision setting (highest is safest on CPU).",
    )
    parser.add_argument(
        "--time-limit-minutes",
        type=float,
        default=0,
        help="Stop and save after this many minutes (0 = no limit).",
    )
    # ~1.09B architecture with the 32k tokenizer:
    # 23 layers * 44.3M + 67.1M embedding = ~1.086B parameters.
    parser.add_argument("--dim", type=int, default=2048)
    parser.add_argument("--layers", type=int, default=23)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=5504)
    parser.add_argument("--dropout", type=float, default=0.0)
    return parser.parse_args()


def peak_or_rss_gb() -> float:
    rss_kb = 0
    with open("/proc/self/status") as handle:
        for line in handle:
            if line.startswith("VmRSS:"):
                rss_kb = int(line.split()[1])
                break
    return rss_kb / 1024 / 1024


def unwrap(model):
    return getattr(model, "_orig_mod", model)


@torch.no_grad()
def torch_hook(optimizer: torch.optim.Optimizer):
    def hook(param: torch.Tensor) -> None:
        optimizer.step()
        param.grad = None

    return hook


def build_per_param_optimizers(model, kind: str, lr: float, weight_decay: float):
    if kind == "lite":
        return build_adafactor_lite(model, lr, weight_decay)
    optimizers = []
    for param in model.parameters():
        optimizer = torch.optim.Adafactor(
            [param], lr=lr, weight_decay=weight_decay, foreach=False
        )
        param.register_post_accumulate_grad_hook(torch_hook(optimizer))
        optimizers.append(optimizer)
    return optimizers


def build_fused_optimizer(model, kind: str, lr: float, weight_decay: float):
    on_cuda = any(parameter.is_cuda for parameter in model.parameters())
    if kind == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.95),
            # fused=True is a single CUDA kernel: faster and lower peak memory
            # than foreach on a 1B model.  CPU falls back to the normal path.
            foreach=False,
            fused=on_cuda,
        )
    # Fused Adafactor keeps only factored second moments, which is what makes a
    # 1B model fit on a 16 GB T4.  foreach=False avoids large temporary tensors.
    return torch.optim.Adafactor(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        foreach=False,
    )


def set_lr(optimizers, lr: float, kind: str) -> None:
    if kind == "lite":
        set_lr_lite(optimizers, lr)
    elif isinstance(optimizers, list):
        for optimizer in optimizers:
            optimizer.param_groups[0]["lr"] = lr
    else:
        optimizers.param_groups[0]["lr"] = lr


def save_checkpoint(
    path: Path,
    model,
    optimizers,
    optimizer_kind: str,
    config: ModelConfig,
    step: int,
    seed: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    raw_model = unwrap(model)
    payload = {
        "model": raw_model.state_dict(),
        "config": config.to_dict(),
        "step": step,
        "seed": seed,
        "optimizer_type": optimizer_kind,
    }
    if isinstance(optimizers, list):
        payload["optimizers"] = [optimizer.state_dict() for optimizer in optimizers]
    else:
        payload["optimizer"] = optimizers.state_dict()
    torch.save(payload, temporary)
    temporary.replace(path)


def detect_optimizer_kind(checkpoint: dict) -> str:
    if checkpoint.get("optimizer_type") in {"lite", "torch", "adamw"}:
        return checkpoint["optimizer_type"]
    states = checkpoint.get("optimizers") or []
    if states and isinstance(states[0], dict) and "param_groups" in states[0]:
        return "torch"
    if "optimizer" in checkpoint:
        return "adamw"
    return "lite"


def main():
    args = parse_args()
    if min(args.steps, args.seq_len, args.batch_size, args.grad_accum) < 1:
        raise SystemExit("Steps, sequence length, batch size, and accumulation must be positive.")
    if args.seq_len > args.max_seq_len:
        raise SystemExit("--seq-len cannot exceed --max-seq-len.")
    if args.max_seq_len > 8192:
        raise SystemExit("--max-seq-len above 8192 is not supported by this RoPE cache.")
    torch.set_num_threads(max(1, min(args.threads, os.cpu_count() or 1)))
    torch.set_float32_matmul_precision(args.matmul_precision)
    if args.cpu_affinity != "none" and hasattr(os, "sched_setaffinity"):
        cpus = set(range(min(args.threads, os.cpu_count() or 1)))
        try:
            os.sched_setaffinity(0, cpus)
            print(f"Pinned process to CPUs {sorted(cpus)}", flush=True)
        except OSError as error:
            print(f"Could not set CPU affinity: {error}", flush=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested, but PyTorch cannot see a CUDA GPU.")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    attention_backend = set_attention_backend(args.attention_backend)
    use_amp = args.amp and device.type == "cuda"
    if args.amp and device.type != "cuda":
        print("Warning: --amp is ignored on CPU.", flush=True)
    amp_dtype = torch.float16 if args.amp_dtype == "fp16" else torch.bfloat16
    # fp16 needs loss scaling on T4-class GPUs; bf16 on A100/H100 does not.
    scaler = torch.amp.GradScaler(
        "cuda", enabled=use_amp and amp_dtype == torch.float16
    )

    tokenizer_path = Path(args.tokenizer)
    if not tokenizer_path.is_file():
        raise SystemExit(
            f"Missing tokenizer: {tokenizer_path}. Run "
            "scratch_transformer/tokenization/train_tokenizer.py --text data/common-pile-mix first."
        )
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer_vocab = tokenizer.get_vocab_size()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    train_tokens = load_or_build_tokens(
        args.train_text, output / "train_tokens.u16", tokenizer, tokenizer_path, split="train"
    )
    validation_tokens = load_or_build_tokens(
        args.validation_text,
        output / "validation_tokens.u16",
        tokenizer,
        tokenizer_path,
        split="validation",
    )
    for name, tokens in (("training", train_tokens), ("validation", validation_tokens)):
        if len(tokens) < args.seq_len:
            raise SystemExit(f"The {name} corpus is too small for sequence length {args.seq_len}.")

    if args.tokens:
        tokens_per_step = args.seq_len * args.batch_size
        if device.type == "cuda":
            tokens_per_step *= args.grad_accum
        args.steps = max(1, math.ceil(args.tokens / max(1, tokens_per_step)))
        print(
            f"Token budget {args.tokens:,} -> {args.steps:,} steps at "
            f"{tokens_per_step:,} tokens/step.",
            flush=True,
        )

    resume_path = None
    if args.resume == "auto":
        candidate = output / "latest.pt"
        if candidate.is_file():
            resume_path = candidate
    elif args.resume:
        resume_path = Path(args.resume)

    checkpoint = None
    optimizer_kind = args.optimizer
    if optimizer_kind == "auto":
        optimizer_kind = "lite" if device.type == "cpu" else "adamw"
    if resume_path is not None:
        # Memory-map like every other loader in this repo: a plain torch.load
        # would pull the 4.3 GB checkpoint into RAM on top of the freshly built
        # 4.3 GB model and swap this 7.5 GB box to death before the first step.
        try:
            checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True, mmap=True)
        except (TypeError, RuntimeError, ValueError):
            checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True)
        config = ModelConfig.from_dict(checkpoint["config"])
        if config.max_seq_len < args.max_seq_len:
            config.max_seq_len = args.max_seq_len
        if config.vocab_size != tokenizer_vocab:
            raise SystemExit(
                f"Checkpoint vocabulary ({config.vocab_size:,}) does not match tokenizer "
                f"({tokenizer_vocab:,}). Use the checkpoint's tokenizer or start a new run."
            )
        model = create_model(config).to(device)
        model.load_state_dict(checkpoint["model"])
        start_step = int(checkpoint["step"])
        args.seed = int(checkpoint.get("seed", args.seed))
        optimizer_kind = detect_optimizer_kind(checkpoint)
        print(
            f"Resuming {resume_path} at step {start_step:,} "
            f"(optimizer: {optimizer_kind})",
            flush=True,
        )
    else:
        if args.layers < 1 or args.dim < 1:
            raise SystemExit("Model dimensions must be positive.")
        if args.grad_accum > 1:
            print(
                "Warning: gradient accumulation is only used by fused GPU optimizers; "
                "the low-RAM CPU path steps once per micro-batch.",
                flush=True,
            )
        config = ModelConfig(
            vocab_size=tokenizer_vocab,
            dim=args.dim,
            layers=args.layers,
            heads=args.heads,
            kv_heads=args.kv_heads,
            hidden_dim=args.hidden_dim,
            max_seq_len=args.max_seq_len,
            dropout=args.dropout,
        )
        model = create_model(config).to(device)
        start_step = 0

    raw_model = unwrap(model)
    raw_model.grad_checkpointing = args.grad_checkpointing
    # On CPU, per-parameter optimizers are the low-RAM path.  On CUDA they are
    # slower and incompatible with fp16 loss scaling, so "torch" means a fused
    # Adafactor there (still only factored state, so it fits a 16 GB T4).
    per_param = device.type == "cpu" and optimizer_kind in {"lite", "torch"}
    if per_param:
        if args.grad_accum != 1:
            raise SystemExit("The low-RAM optimizers require --grad-accum 1.")
        if scaler.is_enabled():
            raise SystemExit(
                "fp16 loss scaling cannot be used with per-parameter optimizers. "
                "Use --optimizer torch on CUDA, or --amp-dtype bf16."
            )
        if args.grad_clip > 0:
            print(
                "Warning: --grad-clip is ignored by per-parameter optimizers "
                "(they step during backward).",
                flush=True,
            )
        optimizers = build_per_param_optimizers(
            model, optimizer_kind, args.learning_rate, args.weight_decay
        )
    else:
        optimizers = build_fused_optimizer(
            model, optimizer_kind, args.learning_rate, args.weight_decay
        )
    if checkpoint is not None:
        try:
            if per_param and checkpoint.get("optimizers"):
                for optimizer, state in zip(optimizers, checkpoint["optimizers"]):
                    optimizer.load_state_dict(state)
            elif not per_param and checkpoint.get("optimizer"):
                optimizers.load_state_dict(checkpoint["optimizer"])
        except Exception as error:
            raise SystemExit(
                f"Could not restore optimizer state ({error}). Start from a fresh "
                f"--output directory or use a compatible --optimizer."
            ) from error
        del checkpoint

    if args.compile:
        print("Compiling the model with torch.compile (this can take several minutes) ...", flush=True)
        model = torch.compile(model, mode="default")

    initialization = "resumed checkpoint" if resume_path else "randomly initialized"
    print(
        f"Architecture: {raw_model.parameter_count():,} parameters, {initialization}.",
        flush=True,
    )
    print(
        f"Device: {device}; rss: {peak_or_rss_gb():.2f} GB; vocab: {tokenizer_vocab:,}; "
        f"train tokens: {len(train_tokens):,}; validation tokens: {len(validation_tokens):,}",
        flush=True,
    )
    print(
        f"Steps: {args.steps:,} (from {start_step}); seq-len: {args.seq_len}; "
        f"batch: {args.batch_size} x accum {args.grad_accum} "
        f"({args.seq_len * args.batch_size * args.grad_accum} tokens/step); "
        f"optimizer: {optimizer_kind}; compile: {args.compile}; "
        f"amp: {args.amp} ({args.amp_dtype}); attention: {attention_backend}; "
        f"grad-clip: {args.grad_clip}; grad-checkpointing: {args.grad_checkpointing}",
        flush=True,
    )

    def forward_loss(x, y):
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                return model(x, y)["loss"]
        return model(x, y)["loss"]

    def evaluate() -> float:
        model.eval()
        losses = []
        with torch.no_grad():
            for _ in range(args.eval_batches):
                x, y = get_batch(validation_tokens, args.batch_size, args.seq_len, device)
                losses.append(forward_loss(x, y).item())
        model.train()
        return sum(losses) / len(losses)

    model.train()
    started = time.time()
    elapsed_per_step: list[float] = []
    last_saved_step = start_step
    step = start_step
    for step in range(start_step + 1, args.steps + 1):
        progress = (step - start_step) / max(1, args.steps - start_step)
        warmup = min(1.0, step / max(1, args.warmup))
        lr = args.learning_rate * warmup * 0.5 * (1 + math.cos(math.pi * progress))
        lr = max(lr, args.learning_rate * 0.1)
        set_lr(optimizers, lr, optimizer_kind)

        step_start = time.time()
        if per_param:
            x, y = get_batch(train_tokens, args.batch_size, args.seq_len, device)
            loss = forward_loss(x, y)
            if not torch.isfinite(loss):
                save_checkpoint(
                    output / "latest.pt",
                    model,
                    optimizers,
                    optimizer_kind,
                    config,
                    step - 1,
                    args.seed,
                )
                raise SystemExit(f"Loss became non-finite at step {step}; saved previous checkpoint.")
            loss.backward()  # per-parameter optimizer steps run inside backward
            loss_value = loss.item()
        else:
            optimizers.zero_grad(set_to_none=True)
            loss_value = 0.0
            for _ in range(args.grad_accum):
                x, y = get_batch(train_tokens, args.batch_size, args.seq_len, device)
                loss = forward_loss(x, y) / args.grad_accum
                if not torch.isfinite(loss):
                    raise SystemExit(f"Loss became non-finite at step {step}; aborting.")
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                loss_value += loss.item()
            if args.grad_clip > 0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizers)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if scaler.is_enabled():
                scaler.step(optimizers)
                scaler.update()
            else:
                optimizers.step()

        elapsed = time.time() - step_start
        elapsed_per_step.append(elapsed)
        if step == 1 or step % args.log_interval == 0:
            avg = sum(elapsed_per_step[-20:]) / len(elapsed_per_step[-20:])
            remaining = avg * (args.steps - step)
            tokens_per_second = (
                args.seq_len * args.batch_size * (args.grad_accum if not per_param else 1)
            ) / max(1e-9, avg)
            print(
                f"step {step:>6}/{args.steps} | loss {loss_value:.4f} | lr {lr:.2e} | "
                f"{avg:.1f}s/step | {tokens_per_second:,.1f} tok/s | "
                f"eta {remaining / 60:.0f}m | rss {peak_or_rss_gb():.2f} GB",
                flush=True,
            )
        if step % args.eval_interval == 0 or step == args.steps:
            print(f"  validation loss: {evaluate():.4f}", flush=True)
        if step % args.save_interval == 0 or step == args.steps:
            save_checkpoint(
                output / "latest.pt",
                model,
                optimizers,
                optimizer_kind,
                config,
                step,
                args.seed,
            )
            last_saved_step = step
            print(f"  saved checkpoint at step {step} (rss {peak_or_rss_gb():.2f} GB)", flush=True)
        if args.time_limit_minutes and (time.time() - started) / 60 >= args.time_limit_minutes:
            print("  time limit reached; stopping", flush=True)
            break

    if last_saved_step < step:
        save_checkpoint(
            output / "latest.pt",
            model,
            optimizers,
            optimizer_kind,
            config,
            step,
            args.seed,
        )
    final_path = output / "final.pt"
    save_checkpoint(
        final_path,
        model,
        optimizers,
        optimizer_kind,
        config,
        step,
        args.seed,
    )
    total = time.time() - started
    total_tokens = (
        (step - start_step)
        * args.seq_len
        * args.batch_size
        * (args.grad_accum if not per_param else 1)
    )
    print(
        f"Saved scratch-trained model to {final_path.resolve()} "
        f"({total / 60:.1f} min for {step - start_step} steps, "
        f"{total_tokens / max(1e-9, total):,.1f} tokens/s).",
        flush=True,
    )


if __name__ == "__main__":
    main()
