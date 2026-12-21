"""Validation losses.

``packed_loss`` is the loss the new run optimizes. ``old_protocol_loss`` reimplements the old run's
``evaluate`` (one document per row, cut at the sequence length, mean of the batch means) so the base model can
be compared with the old one on the same terms.
"""

import math
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import Tensor

from packedlm.batches import IGNORE_INDEX
from packedlm.checks import require
from packedlm.model import Transformer
from packedlm.optim import summed_loss
from packedlm.shards import TokenStore

__all__ = ["old_protocol_loss", "packed_loss"]


@contextmanager
def _evaluating(model: Transformer) -> Generator[None]:
    """No gradients and eval mode, with the train flag put back afterwards even if the body raises."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        model.train(was_training)


def _read_scalars(values: list[Tensor]) -> list[float]:
    """The one device-to-host transfer of an evaluation."""
    return cast(list[float], torch.stack(values).tolist())  # pyright: ignore[reportUnknownMemberType] -- torch stubs


def packed_loss(model: Transformer, store: TokenStore, *, seq_len: int, rows_per_batch: int) -> float:
    """Summed cross entropy over every target in the store's complete windows, divided by the target count.

    Targets are the positions the store flags (all of them for pretraining data, assistant turns for chat data).
    The tail that does not fill a window is left out, as in training.
    """
    require(seq_len >= 1, f"seq_len must be at least 1, got {seq_len}")
    require(rows_per_batch >= 1, f"rows_per_batch must be at least 1, got {rows_per_batch}")
    n_windows = (store.manifest.n_tokens - 1) // seq_len
    if n_windows < 1:
        raise ValueError(f"the store has {store.manifest.n_tokens} tokens: no complete window of {seq_len}")
    device = next(model.parameters()).device
    sums: list[Tensor] = []
    n_targets = 0
    with _evaluating(model):
        for first in range(0, n_windows, rows_per_batch):
            windows = [store.window(i, seq_len) for i in range(first, min(first + rows_per_batch, n_windows))]
            ids = np.stack([tokens[:-1].astype(np.int64) for tokens, _ in windows])
            targets = np.stack(
                [np.where(flags[1:], tokens[1:].astype(np.int64), IGNORE_INDEX) for tokens, flags in windows]
            )
            n_targets += int((targets != IGNORE_INDEX).sum())  # counted on the CPU batch: no device read
            sums.append(summed_loss(model, torch.as_tensor(ids).to(device), torch.as_tensor(targets).to(device)))
    if n_targets == 0:
        raise ValueError("the store has no targets")
    return _finite(sum(_read_scalars(sums)) / n_targets)


def old_protocol_loss(
    model: Transformer, unpacked: Path, *, end_id: int, seq_len: int = 2048, batch_size: int = 32
) -> float:
    """The old run's validation loss on ``unpacked.npz``.

    Each document is one row, cut at ``seq_len``; the last ``len(documents) % batch_size`` documents are dropped
    (the old loader used ``drop_last=True``); every batch's loss is the mean over its targets, and the result is
    the mean of the batch means. Target ``t+1`` of a row is scored unless it equals ``end_id``, which the old
    collate function used as padding and masked everywhere. Rows are padded only to the longest in the batch,
    not to ``seq_len``: attention is causal, so the padding cannot change an earlier position.
    """
    require(seq_len >= 2, f"seq_len must be at least 2, got {seq_len}")
    require(batch_size >= 1, f"batch_size must be at least 1, got {batch_size}")
    with np.load(unpacked) as data:
        tokens = np.asarray(data["tokens"], dtype=np.int64)
        offsets = np.asarray(data["offsets"], dtype=np.int64)
    n_batches = (len(offsets) - 1) // batch_size
    if n_batches < 1:
        raise ValueError(f"{unpacked} has {len(offsets) - 1} documents: fewer documents than one batch of {batch_size}")
    device = next(model.parameters()).device
    means: list[Tensor] = []
    with _evaluating(model):
        for batch in range(n_batches):
            rows = [
                tokens[offsets[i] : min(offsets[i + 1], offsets[i] + seq_len)]
                for i in range(batch * batch_size, (batch + 1) * batch_size)
            ]
            ids = np.full((batch_size, max(len(row) for row in rows)), end_id, dtype=np.int64)
            targets = np.full_like(ids, IGNORE_INDEX)
            for index, row in enumerate(rows):
                ids[index, : len(row)] = row
                if len(row) >= 2:
                    targets[index, : len(row) - 1] = np.where(row[1:] == end_id, IGNORE_INDEX, row[1:])
            n_targets = int((targets != IGNORE_INDEX).sum())
            if n_targets == 0:
                raise ValueError(f"batch {batch} of {unpacked} has no targets")
            loss = summed_loss(model, torch.as_tensor(ids).to(device), torch.as_tensor(targets).to(device))
            means.append(loss / n_targets)
    return _finite(sum(_read_scalars(means)) / n_batches)


def _finite(value: float) -> float:
    require(math.isfinite(value), f"validation loss is not finite: {value}")
    return value
