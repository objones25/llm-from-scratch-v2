"""Decoder-only transformer: RMSNorm, RoPE (halves layout), grouped-query attention, SwiGLU, tied embeddings.

Submodules are kept separate (q_proj, k_proj, v_proj, out_proj, the SiLU gate activation, the norms,
the blocks) so a forward hook can see each output.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from packedlm.checks import require
from packedlm.config import ModelConfig

__all__ = ["KVCache", "Transformer", "apply_rope", "attend", "rope_tables"]

INIT_STD = 0.02


def rope_tables(offset: int, length: int, head_dim: int, theta: float, device: torch.device) -> tuple[Tensor, Tensor]:
    """cos and sin of shape (length, head_dim) for positions offset..offset+length-1, float32.

    The halves layout: frequency i rotates the pair (x[i], x[i + head_dim/2]), so both halves repeat.
    """
    require(offset >= 0, f"offset must not be negative, got {offset}")
    require(length >= 1, f"length must be at least 1, got {length}")
    positions = torch.arange(offset, offset + length, device=device, dtype=torch.float32)
    inv_freq = theta ** (-torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    angles = torch.outer(positions, inv_freq)
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos(), angles.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate x of shape (B, heads, T, head_dim) by the tables from rope_tables; returns x's dtype."""
    require(x.ndim == cos.ndim + 2, f"x must be (batch, heads) + tables {tuple(cos.shape)}, got shape {tuple(x.shape)}")
    require(cos.shape == (x.shape[2], x.shape[3]), f"tables {tuple(cos.shape)} do not fit x {tuple(x.shape)}")
    half = x.shape[-1] // 2
    xf = x.float()
    rotated = torch.cat((-xf[..., half:], xf[..., :half]), dim=-1)
    return (xf * cos + rotated * sin).to(x.dtype)


class KVCache:
    """Keys and values for every layer, filled front to back. ``length`` is the number of stored positions."""

    def __init__(self, n_layers: int, capacity: int) -> None:
        require(n_layers > 0, f"n_layers must be positive, got {n_layers}")
        require(capacity > 0, f"capacity must be positive, got {capacity}")
        self.capacity = capacity
        self.length = 0
        self._stored: list[tuple[Tensor, Tensor] | None] = [None] * n_layers

    @property
    def n_layers(self) -> int:
        return len(self._stored)

    def update(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """Write k and v (B, kv_heads, t, head_dim) after the stored positions; return all stored so far."""
        require(0 <= layer < self.n_layers, f"layer {layer} is outside {self.n_layers} layers")
        require(k.shape == v.shape, f"keys {tuple(k.shape)} and values {tuple(v.shape)} differ")
        t = k.shape[2]
        end = self.length + t
        require(end <= self.capacity, f"writing {t} positions at {self.length} overflows capacity {self.capacity}")
        stored = self._stored[layer]
        if stored is None:
            shape = (k.shape[0], k.shape[1], self.capacity, k.shape[3])
            stored = (k.new_zeros(shape), v.new_zeros(shape))
            self._stored[layer] = stored
        stored_k, stored_v = stored
        require(
            stored_k.shape[0] == k.shape[0], f"cache was filled with batch size {stored_k.shape[0]}, got {k.shape[0]}"
        )
        stored_k[:, :, self.length : end] = k
        stored_v[:, :, self.length : end] = v
        return stored_k[:, :, :end], stored_v[:, :, :end]

    def advance(self, t: int) -> None:
        """Mark t more positions as stored, once every layer has written them."""
        require(t >= 1, f"advance must be at least 1, got {t}")
        require(
            self.length + t <= self.capacity, f"advancing by {t} from {self.length} overflows capacity {self.capacity}"
        )
        self.length += t


def attend(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Causal grouped-query attention. q is (B, H, T, d); k and v are (B, KV, S, d) with S >= T.

    The T queries are the last T of the S positions. More than one query is only supported when
    S == T (nothing cached before them), where a plain causal mask is right; one query sees all S.
    """
    require(q.shape[1] % k.shape[1] == 0, f"{q.shape[1]} query heads do not group over {k.shape[1]} kv heads")
    t, s = q.shape[2], k.shape[2]
    require(t == 1 or t == s, f"{t} queries over {s} positions needs a mask this model does not build")
    return F.scaled_dot_product_attention(q, k, v, is_causal=t > 1, enable_gqa=True)


class Attention(nn.Module):
    def __init__(self, config: ModelConfig, layer: int) -> None:
        super().__init__()
        self.layer = layer
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.d_model // config.n_heads
        self.rope_theta = config.rope_theta
        self.q_proj = nn.Linear(config.d_model, config.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(config.n_heads * self.head_dim, config.d_model, bias=False)

    def forward(self, x: Tensor, offset: int, cache: KVCache | None) -> Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        cos, sin = rope_tables(offset, t, self.head_dim, self.rope_theta, x.device)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            k, v = cache.update(self.layer, k, v)
        out = attend(q, k, v)
        return self.out_proj(out.transpose(1, 2).reshape(b, t, self.n_heads * self.head_dim))


class MLP(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w_up = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w_down = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.act = nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        return self.w_down(self.act(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    def __init__(self, config: ModelConfig, layer: int) -> None:
        super().__init__()
        self.ln1 = nn.RMSNorm(config.d_model)
        self.attn = Attention(config, layer)
        self.ln2 = nn.RMSNorm(config.d_model)
        self.mlp = MLP(config)

    def forward(self, x: Tensor, offset: int, cache: KVCache | None) -> Tensor:
        x = x + self.attn(self.ln1(x), offset, cache)
        return x + self.mlp(self.ln2(x))


class Transformer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(Block(config, layer) for layer in range(config.n_layers))
        self.ln_f = nn.RMSNorm(config.d_model)
        self._init_weights()

    def _init_weights(self) -> None:
        output_std = INIT_STD / math.sqrt(2 * self.config.n_layers)
        for name, weight in self.named_parameters():
            if weight.ndim == 2:  # every Linear and the embedding; the norm weights stay at 1
                is_output = name.endswith(("out_proj.weight", "w_down.weight"))
                nn.init.normal_(weight, mean=0.0, std=output_std if is_output else INIT_STD)

    def forward(self, ids: Tensor, cache: KVCache | None = None) -> Tensor:
        """Normalized hidden states (B, T, d_model). With a cache, appends ids after the stored positions."""
        require(ids.ndim == 2, f"ids must be (batch, time), got shape {tuple(ids.shape)}")
        t = ids.shape[1]
        require(t >= 1, "ids must hold at least one position")
        offset = 0
        if cache is not None:
            require(
                cache.n_layers == self.config.n_layers,
                f"cache has {cache.n_layers} layers, model has {self.config.n_layers}",
            )
            offset = cache.length
            require(
                offset == 0 or t == 1,
                f"a cache that already holds {offset} positions takes one token at a time, got {t}",
            )
            require(
                offset + t <= cache.capacity,
                f"cache holds {offset} of {cache.capacity} positions; {cache.capacity - offset} more fits, got {t}",
            )
        x = self.token_emb(ids)
        for block in self.blocks:
            x = block(x, offset, cache)
        if cache is not None:
            cache.advance(t)
        return self.ln_f(x)

    def logits(self, hidden: Tensor) -> Tensor:
        """Project hidden states onto the vocabulary with the embedding matrix (tied weights)."""
        return F.linear(hidden, self.token_emb.weight)
