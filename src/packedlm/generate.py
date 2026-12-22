"""Greedy decoding with the KV cache."""

from collections.abc import Sequence

import torch

from packedlm.checks import require
from packedlm.model import KVCache, Transformer

__all__ = ["generate_greedy"]


def generate_greedy(model: Transformer, ids: Sequence[int], max_new_tokens: int, end_id: int) -> list[int]:
    """Return up to ``max_new_tokens`` new token ids, most likely first, stopping before ``end_id``.

    The end token is not part of the result. The model's weights, gradients and train/eval flag are left alone.
    """
    require(len(ids) >= 1, "the prompt needs at least one token")
    require(max_new_tokens >= 1, f"max_new_tokens must be at least 1, got {max_new_tokens}")
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    new_ids: list[int] = []
    try:
        with torch.no_grad():
            cache = KVCache(model.config.n_layers, capacity=len(ids) + max_new_tokens)
            step_input = torch.tensor([list(ids)], dtype=torch.long, device=device)
            for _ in range(max_new_tokens):
                hidden = model(step_input, cache)
                token = int(model.logits(hidden[:, -1]).argmax(dim=-1))
                if token == end_id:
                    break
                new_ids.append(token)
                step_input = torch.tensor([[token]], dtype=torch.long, device=device)
    finally:
        model.train(was_training)
    return new_ids
