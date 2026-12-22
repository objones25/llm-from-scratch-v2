"""Health metrics on a probe batch and on gradients, for W&B charts.

Keys look like ``health/block_07/residual_norm``. Every value is a finite Python float. Each call gathers its
values as tensors and reads them from the device once.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from packedlm.checks import require
from packedlm.model import Block, Transformer, apply_rope, rope_tables

__all__ = ["block_health", "gradient_health"]

# Matches the old analysis: a gate is inactive when its post-SiLU size stays below this at every probe token.
INACTIVE_GATE_THRESHOLD = 1e-3

_BLOCK_METRICS = (
    "residual_norm",
    "input_output_cosine",
    "inactive_gate_share",
    "max_attention_logit",
    "attention_entropy",
    "q_proj_output_norm",
    "k_proj_output_norm",
    "v_proj_output_norm",
    "out_proj_output_norm",
    "w_down_output_norm",
)
# The projections whose output size is tracked: the ones an NVIDIA survey found growing more than 2x in a run that
# diverged (QKV, attention output, second FFN layer). Each maps to its slot in _BLOCK_METRICS.
_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "out_proj", "w_down")


def _key(block: int, metric: str) -> str:
    return f"health/block_{block:02d}/{metric}"


def _finite_floats(keys: list[str], values: list[float]) -> dict[str, float]:
    require(len(keys) == len(values), f"{len(keys)} keys for {len(values)} values")
    health: dict[str, float] = {}
    for key, value in zip(keys, values, strict=True):
        require(math.isfinite(value), f"{key} is {value}")
        health[key] = float(value)
    return health


def _token_norm_mean(x: Tensor) -> Tensor:
    return x.float().pow(2).sum(dim=-1).sqrt().mean()


def _attention_stats(block: Block, q: Tensor, k: Tensor) -> tuple[Tensor, Tensor]:
    """The largest q.k / sqrt(head_dim) over heads and over positions with key <= query, and the mean entropy (in
    nats) of the causal attention weights over rows, heads and queries, with RoPE applied as the model does."""
    attn = block.attn
    b, t = q.shape[0], q.shape[1]
    q_heads = q.float().view(b, t, attn.n_heads, attn.head_dim).transpose(1, 2)
    k_heads = k.float().view(b, t, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
    cos, sin = rope_tables(0, t, attn.head_dim, attn.rope_theta, q.device)
    q_heads, k_heads = apply_rope(q_heads, cos, sin), apply_rope(k_heads, cos, sin)
    k_heads = k_heads.repeat_interleave(attn.n_heads // attn.n_kv_heads, dim=1)
    future = ~torch.ones(t, t, dtype=torch.bool, device=q.device).tril()
    best = torch.full((), -math.inf, device=q.device)
    entropy_sum = torch.zeros((), device=q.device)
    for row in range(b):  # one row at a time keeps the (heads, T, T) score tensor small
        scores = q_heads[row] @ k_heads[row].transpose(-1, -2) / math.sqrt(attn.head_dim)
        masked = scores.masked_fill(future, -math.inf)
        best = torch.maximum(best, masked.amax())
        # xlogy(p, p) = p ln p, and 0 for the masked p = 0, so the future positions add nothing.
        weights = masked.softmax(dim=-1)
        entropy_sum = entropy_sum - torch.xlogy(weights, weights).sum(dim=-1).mean()
    return best, entropy_sum / b


def block_health(model: Transformer, probe_ids: Tensor) -> dict[str, float]:
    """Per-block residual norm, input/output cosine, inactive gate share, largest attention logit, attention entropy
    and the mean token norm of each projection in _PROJECTIONS, plus the final-norm output size, from one forward
    pass of ``probe_ids`` (batch, time).

    Runs without gradients on the plain module (hooks added after ``torch.compile`` are not seen). Gradients,
    train/eval flags and RNG state are left as they were, and the hooks are removed even if the forward raises.
    The metrics are computed in float32 whatever autocast is active.
    """
    require(not hasattr(model, "_orig_mod"), "block_health needs the plain module, not a torch.compile wrapper")
    require(probe_ids.ndim == 2, f"probe_ids must be (batch, time), got shape {tuple(probe_ids.shape)}")
    n_blocks = len(model.blocks)
    slots: list[list[Tensor | None]] = [[None] * len(_BLOCK_METRICS) for _ in range(n_blocks)]
    final: list[Tensor] = []
    handles: list[torch.utils.hooks.RemovableHandle] = []
    modes = [(module, module.training) for module in model.modules()]

    def fp32() -> torch.autocast:
        return torch.autocast(device_type=probe_ids.device.type, enabled=False)

    def watch_block(index: int, block: Block) -> None:
        captured: dict[str, Tensor] = {}

        def on_block(_module: nn.Module, args: tuple[Any, ...], output: Tensor) -> None:
            with fp32():
                x_in = cast(Tensor, args[0])
                slots[index][0] = _token_norm_mean(output)
                slots[index][1] = F.cosine_similarity(x_in.float(), output.float(), dim=-1).mean()

        def on_gate(_module: nn.Module, _args: tuple[Any, ...], output: Tensor) -> None:
            with fp32():
                peak = output.float().abs().amax(dim=(0, 1))
                slots[index][2] = (peak < INACTIVE_GATE_THRESHOLD).float().mean()

        def on_attn(_module: nn.Module, _args: tuple[Any, ...], _output: Tensor) -> None:
            with fp32():
                slots[index][3], slots[index][4] = _attention_stats(block, captured["q"], captured["k"])
            captured.clear()

        def watch_projection(name: str, layer: nn.Module) -> None:
            slot = _BLOCK_METRICS.index(f"{name}_output_norm")

            def on_projection(_module: nn.Module, _args: tuple[Any, ...], output: Tensor) -> None:
                if name in ("q_proj", "k_proj"):
                    captured[name[0]] = output
                with fp32():
                    slots[index][slot] = _token_norm_mean(output)

            handles.append(layer.register_forward_hook(on_projection))

        handles.extend(
            [
                block.register_forward_hook(on_block),
                block.mlp.act.register_forward_hook(on_gate),
                block.attn.register_forward_hook(on_attn),
            ]
        )
        layers = {"q_proj": block.attn.q_proj, "k_proj": block.attn.k_proj, "v_proj": block.attn.v_proj}
        layers |= {"out_proj": block.attn.out_proj, "w_down": block.mlp.w_down}
        require(tuple(layers) == _PROJECTIONS, f"projection hooks {tuple(layers)} do not match {_PROJECTIONS}")
        for name, layer in layers.items():
            watch_projection(name, layer)

    def on_final(_module: nn.Module, _args: tuple[Any, ...], output: Tensor) -> None:
        with fp32():
            final.append(_token_norm_mean(output))

    try:
        for index, module in enumerate(model.blocks):
            watch_block(index, cast(Block, module))
        handles.append(model.ln_f.register_forward_hook(on_final))
        model.eval()
        with torch.no_grad():
            model(probe_ids)
    finally:
        for handle in handles:
            handle.remove()
        for module, was_training in modes:
            module.training = was_training

    gathered: list[Tensor] = []
    keys: list[str] = []
    for index, slot in enumerate(slots):
        for metric, value in zip(_BLOCK_METRICS, slot, strict=True):
            require(value is not None, f"{_key(index, metric)} was not computed")
            gathered.append(cast(Tensor, value))
            keys.append(_key(index, metric))
    require(len(final) == 1, f"ln_f ran {len(final)} times, expected once")
    gathered.append(final[0])
    keys.append("health/final_norm_output")
    return _finite_floats(keys, _read_once(gathered))


def _read_once(scalars: list[Tensor]) -> list[float]:
    """The single device-to-host transfer of a call."""
    return cast(list[float], torch.stack(scalars).tolist())  # pyright: ignore[reportUnknownMemberType] -- torch types tolist() loosely


def _norm_of(tensors: list[Tensor]) -> Tensor:
    return torch.stack([t.float().pow(2).sum() for t in tensors]).sum().sqrt()


def _check_before(model: Transformer, before: Mapping[str, Tensor]) -> None:
    params = dict(model.named_parameters())
    unknown = sorted(set(before) - set(params))
    require(not unknown, f"before has names the model does not: {unknown}")
    missing = sorted(name for name in params if name.startswith("blocks.") and name not in before)
    require(not missing, f"before lacks block parameters: {missing}")
    for name, tensor in before.items():
        require(
            tensor.shape == params[name].shape,
            f"before[{name!r}] has shape {tuple(tensor.shape)}, the parameter has {tuple(params[name].shape)}",
        )


def gradient_health(
    model: Transformer, before: Mapping[str, Tensor] | None, *, grad_scale: float = 1.0
) -> dict[str, float]:
    """Per-block gradient norm; with ``before`` (parameter name -> weights before the step), also the per-block
    update-to-weight ratio ||w_after - w_before|| / ||w_before||, over all of the block's parameters together.

    ``before`` must hold every block parameter and no name the model lacks; other parameters may be left out.
    ``grad_scale`` is the factor gradient clipping multiplied the gradients by (1.0 when it did not clip); the
    gradient norms are divided by it, so they are the norms from before clipping.
    """
    require(0 < grad_scale <= 1, f"grad_scale must be in (0, 1], got {grad_scale}")
    if before is not None:
        _check_before(model, before)
    keys: list[str] = []
    gathered: list[Tensor] = []
    with torch.no_grad():
        for index, block in enumerate(model.blocks):
            named = [(f"blocks.{index}.{name}", p) for name, p in block.named_parameters()]
            for name, parameter in named:
                require(parameter.grad is not None, f"{name} has no gradient")
            gathered.append(_norm_of([cast(Tensor, p.grad) for _, p in named]) / grad_scale)
            keys.append(_key(index, "grad_norm"))
            if before is not None:
                moved = [p.float() - before[name].to(p.device).float() for name, p in named]
                start = [before[name].to(p.device) for name, p in named]
                gathered.append(_norm_of(moved) / _norm_of(start))
                keys.append(_key(index, "update_to_weight"))
    return _finite_floats(keys, _read_once(gathered))
