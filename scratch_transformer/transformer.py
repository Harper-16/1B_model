#!/usr/bin/env python3
"""A decoder-only Transformer language model initialized from random weights.

The architecture follows a modern small-LLM recipe and the Stanford CS336 course:

* rotary position embeddings (RoPE), cached per device/dtype,
* RMSNorm,
* SwiGLU feed-forward blocks,
* grouped-query attention (GQA) with native ``scaled_dot_product_attention``
  support when the installed PyTorch build provides it,
* selectable SDPA kernel: ``auto`` (PyTorch picks; FlashAttention-2 on CUDA),
  or forced ``flash`` / ``efficient`` / ``math`` for benchmarking,
* shared input/output embeddings.

The model also supports an optional KV cache and ``logits_to_keep`` so chat
generation does not recompute the whole prompt for every new token, and
optional activation checkpointing for low-RAM training.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

try:  # PyTorch >= 2.3 exposes backend selection through torch.nn.attention
    from torch.nn.attention import SDPBackend, sdpa_kernel
except ImportError:  # pragma: no cover - very old PyTorch
    SDPBackend = None
    sdpa_kernel = None


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    dim: int = 384
    layers: int = 8
    heads: int = 6
    kv_heads: int = 2
    hidden_dim: int = 1024
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    dropout: float = 0.1

    @classmethod
    def from_dict(cls, values: dict) -> "ModelConfig":
        accepted = cls.__dataclass_fields__.keys()
        return cls(**{key: value for key, value in values.items() if key in accepted})

    def to_dict(self) -> dict:
        return asdict(self)


def _sdpa_supports_gqa() -> bool:
    """Probe once whether this PyTorch build accepts ``enable_gqa`` on CPU."""
    try:
        q = torch.randn(1, 4, 2, 8)
        k = torch.randn(1, 2, 2, 8)
        v = torch.randn(1, 2, 2, 8)
        F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        return True
    except (TypeError, RuntimeError):
        return False


_NATIVE_GQA = _sdpa_supports_gqa()

# Attention backend selection.  ``auto`` lets PyTorch choose per shape (on CUDA
# that is FlashAttention-2 whenever the kernel fits).  ``flash`` forces the
# fused FlashAttention kernel, which is also available in recent CPU builds.
_ATTENTION_BACKENDS = {
    "auto": None,
    "flash": getattr(SDPBackend, "FLASH_ATTENTION", None),
    "efficient": getattr(SDPBackend, "EFFICIENT_ATTENTION", None),
    "math": getattr(SDPBackend, "MATH", None),
}
_ACTIVE_ATTENTION_BACKEND = None


def set_attention_backend(name: str) -> str:
    """Choose the SDPA kernel used by every attention layer.

    Returns the name that was applied.  Invalid or unavailable backends raise
    ``ValueError`` so a typo cannot silently fall back to the math kernel.
    """
    global _ACTIVE_ATTENTION_BACKEND
    if name not in _ATTENTION_BACKENDS:
        raise ValueError(
            f"Unknown attention backend {name!r}; choose from {sorted(_ATTENTION_BACKENDS)}."
        )
    backend = _ATTENTION_BACKENDS[name]
    if name != "auto" and backend is None:
        raise ValueError(f"The installed PyTorch build has no {name} SDPA backend.")
    _ACTIVE_ATTENTION_BACKEND = backend
    return name


def get_attention_backend() -> str:
    for name, backend in _ATTENTION_BACKENDS.items():
        if backend is _ACTIVE_ATTENTION_BACKEND:
            return name
    return "auto"


def _attend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None,
    is_causal: bool,
    dropout_p: float,
    enable_gqa: bool,
) -> torch.Tensor:
    """One SDPA call on the selected backend, with a safe dropout fallback."""
    backend = _ACTIVE_ATTENTION_BACKEND
    # The fused FlashAttention kernels reject non-zero dropout, so training
    # with dropout must use the math/auto path.
    if backend is None or (dropout_p and backend is _ATTENTION_BACKENDS["flash"]):
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            is_causal=is_causal,
            dropout_p=dropout_p,
            enable_gqa=enable_gqa,
        )
    with sdpa_kernel(backend):
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            is_causal=is_causal,
            dropout_p=dropout_p,
            enable_gqa=enable_gqa,
        )


class RotaryEmbedding(nn.Module):
    """Precomputed RoPE cos/sin tables, cached per device and dtype.

    Building the tables once per (device, dtype) instead of once per layer per
    forward pass removes a surprising amount of Python and small-tensor work
    from CPU training.
    """

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        self._cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    def _tables(self, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        key = (device.type, device.index, dtype)
        tables = self._cache.get(key)
        if tables is None:
            positions = torch.arange(self.max_seq_len, device=device, dtype=torch.float32)
            inv_freq = 1.0 / (
                self.theta
                ** (
                    torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32)
                    / self.head_dim
                )
            )
            frequencies = torch.outer(positions, inv_freq)
            phases = torch.cat((frequencies, frequencies), dim=-1)
            tables = (phases.cos().to(dtype), phases.sin().to(dtype))
            self._cache[key] = tables
        return tables

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply RoPE to ``[batch, heads, time, head_dim]`` q/k tensors."""
        time = q.shape[-2]
        needed = start_pos + time
        if needed > self.max_seq_len:
            # Generation can slide past the training context.  Grow the table
            # in geometric steps so a long chat does not rebuild it per token.
            self.max_seq_len = max(needed, self.max_seq_len * 2)
            self._cache.clear()
        cos, sin = self._tables(q.device, q.dtype)
        cos = cos[start_pos : start_pos + time][None, None, :, :]
        sin = sin[start_pos : start_pos + time][None, None, :, :]
        q_rot = q * cos + _rotate_half(q) * sin
        k_rot = k * cos + _rotate_half(k) * sin
        return q_rot, k_rot


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    left, right = x.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.dim = dim
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (self.dim,), self.weight, self.eps)
        scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x * scale.to(x.dtype)) * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.head_dim = config.dim // config.heads
        self.heads = config.heads
        self.kv_heads = config.kv_heads
        self.q_proj = nn.Linear(config.dim, config.heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.dim, config.kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.dim, config.kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.dim, config.dim, bias=False)
        self.dropout = config.dropout
        self.native_gqa = _NATIVE_GQA and self.kv_heads != self.heads

    def forward(
        self,
        x: torch.Tensor,
        rotary: RotaryEmbedding,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch, time, _ = x.shape
        q = self.q_proj(x).view(batch, time, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, time, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, time, self.kv_heads, self.head_dim).transpose(1, 2)

        q, k = rotary(q, k, start_pos)
        past_len = 0
        if past_kv is not None:
            past_len = past_kv[0].shape[-2]
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        new_cache = (k, v)

        # is_causal aligns masks top-left, which is only correct when the query
        # and key lengths match.  With a KV cache, a single new query may attend
        # to every cached key, so no mask is needed.  Chunked prefill with a
        # cache gets an explicit bottom-right mask.
        if time == 1 or past_len == 0:
            attn_mask = None
            is_causal = time > 1
        else:
            mask = torch.ones(time, k.shape[-2], dtype=torch.bool, device=x.device)
            attn_mask = mask.tril(diagonal=past_len)
            is_causal = False

        if self.native_gqa:
            attended = _attend(
                q,
                k,
                v,
                attn_mask=attn_mask,
                is_causal=is_causal,
                dropout_p=self.dropout if self.training else 0.0,
                enable_gqa=True,
            )
        else:
            if self.kv_heads != self.heads:
                repeat = self.heads // self.kv_heads
                k = k.repeat_interleave(repeat, dim=1)
                v = v.repeat_interleave(repeat, dim=1)
            attended = _attend(
                q,
                k,
                v,
                attn_mask=attn_mask,
                is_causal=is_causal,
                dropout_p=self.dropout if self.training else 0.0,
                enable_gqa=False,
            )
        attended = attended.transpose(1, 2).contiguous().view(batch, time, -1)
        return self.o_proj(attended), new_cache


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.dim, config.hidden_dim, bias=False)
        self.up_proj = nn.Linear(config.dim, config.hidden_dim, bias=False)
        self.down_proj = nn.Linear(config.hidden_dim, config.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attention_norm = RMSNorm(config.dim)
        self.attention = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.dim)
        self.feed_forward = SwiGLU(config)
        self.dropout = config.dropout

    def forward(
        self,
        x: torch.Tensor,
        rotary: RotaryEmbedding,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        start_pos: int = 0,
    ):
        attended, new_cache = self.attention(
            self.attention_norm(x), rotary, past_kv=past_kv, start_pos=start_pos
        )
        x = x + (F.dropout(attended, self.dropout, self.training) if self.dropout else attended)
        fed = self.feed_forward(self.ffn_norm(x))
        x = x + (F.dropout(fed, self.dropout, self.training) if self.dropout else fed)
        return x, new_cache


class ScratchTransformer(nn.Module):
    """GPT-style causal LM; every trainable weight starts from random initialization."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        if config.dim % config.heads or config.heads % config.kv_heads:
            raise ValueError("dim must divide heads, and heads must divide evenly across kv_heads.")
        if not 0.0 <= config.dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")
        if config.max_seq_len < 1:
            raise ValueError("max_seq_len must be positive.")
        self.config = config
        self.token_embeddings = nn.Embedding(config.vocab_size, config.dim)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.rotary = RotaryEmbedding(
            config.dim // config.heads, config.max_seq_len, config.rope_theta
        )
        self.layers = nn.ModuleList(TransformerBlock(config) for _ in range(config.layers))
        self.final_norm = RMSNorm(config.dim)
        # Optional activation checkpointing; enabled by the low-RAM trainers.
        self.grad_checkpointing = False
        self.apply(self._init_weights)
        # Share input/output embeddings to keep the laptop-sized model compact.
        self.lm_head = None

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        *,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        start_pos: int = 0,
        use_cache: bool = False,
        logits_to_keep: int | None = None,
    ):
        if input_ids.shape[-1] > self.config.max_seq_len:
            raise ValueError(
                f"Sequence has {input_ids.shape[-1]} tokens; limit is {self.config.max_seq_len}."
            )
        x = self.embedding_dropout(self.token_embeddings(input_ids))
        caches: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if use_cache else None
        for index, layer in enumerate(self.layers):
            past_kv = past_key_values[index] if past_key_values is not None else None
            if self.grad_checkpointing and self.training:
                x, new_cache = checkpoint(
                    layer, x, self.rotary, past_kv, start_pos, use_reentrant=False
                )
            else:
                x, new_cache = layer(x, self.rotary, past_kv=past_kv, start_pos=start_pos)
            if caches is not None:
                caches.append(new_cache)
        x = self.final_norm(x)
        if logits_to_keep is not None:
            x = x[:, -logits_to_keep:, :]
        logits = F.linear(x, self.token_embeddings.weight)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].contiguous().view(-1, self.config.vocab_size),
                labels[:, 1:].contiguous().view(-1),
                ignore_index=-100,
            )
        return {"logits": logits, "loss": loss, "past_key_values": caches}

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 40,
        stop_token_ids: set[int] | None = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        self.eval()
        if not use_cache:
            for _ in range(max_new_tokens):
                context = input_ids[:, -self.config.max_seq_len :]
                logits = self(context)["logits"][:, -1, :]
                next_token = self._sample(logits, temperature, top_k)
                input_ids = torch.cat((input_ids, next_token), dim=-1)
                if stop_token_ids and next_token.item() in stop_token_ids:
                    break
            return input_ids

        out = self(
            input_ids,
            use_cache=True,
            start_pos=0,
            logits_to_keep=1,
        )
        past = out["past_key_values"]
        position = input_ids.shape[1]
        logits = out["logits"][:, -1, :]
        for _ in range(max_new_tokens):
            next_token = self._sample(logits, temperature, top_k)
            input_ids = torch.cat((input_ids, next_token), dim=-1)
            if stop_token_ids and next_token.item() in stop_token_ids:
                break
            if position >= self.config.max_seq_len:
                # Slide the attention window: keep the newest keys and let RoPE
                # keep using absolute positions for the new query token.
                keep = self.config.max_seq_len - 1
                past = [(k[:, :, -keep:, :], v[:, :, -keep:, :]) for k, v in past]
            out = self(
                next_token,
                past_key_values=past,
                start_pos=position,
                use_cache=True,
                logits_to_keep=1,
            )
            past = out["past_key_values"]
            position += 1
            logits = out["logits"][:, -1, :]
        return input_ids

    @staticmethod
    def _sample(logits: torch.Tensor, temperature: float, top_k: int) -> torch.Tensor:
        if temperature <= 0:
            return logits.argmax(dim=-1, keepdim=True)
        logits = logits / temperature
        if top_k > 0:
            values, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
            logits[logits < values[:, [-1]]] = -float("inf")
        return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)


def create_model(config: dict | ModelConfig | None = None) -> ScratchTransformer:
    if config is None:
        parsed = ModelConfig()
    elif isinstance(config, ModelConfig):
        parsed = config
    else:
        parsed = ModelConfig.from_dict(config)
    return ScratchTransformer(parsed)
