"""Step number to batch.

A batch is a pure function of the store, the sizes, the seed and the step, so resuming training needs only
the step. The windows of a pass are visited in one seeded permutation: each is used once and the tail that
does not fill a step is left out.
"""

import numpy as np
import torch
from torch import Tensor

from packedlm.checks import require
from packedlm.shards import TokenStore

IGNORE_INDEX = -100


class BatchPlan:
    def __init__(self, store: TokenStore, seq_len: int, rows_per_step: int, seed: int) -> None:
        require(seq_len >= 1, f"seq_len must be at least 1, got {seq_len}")
        require(rows_per_step >= 1, f"rows_per_step must be at least 1, got {rows_per_step}")
        self._store = store
        self._seq_len = seq_len
        self._rows_per_step = rows_per_step
        # Window i holds tokens i * seq_len .. (i + 1) * seq_len, the last one being only a label.
        self.n_windows = (store.manifest.n_tokens - 1) // seq_len
        self.steps_per_pass = self.n_windows // rows_per_step
        if self.steps_per_pass < 1:
            raise ValueError(
                f"store is too small: {self.n_windows} windows of {seq_len} tokens, but one step needs {rows_per_step}"
            )
        self._order = np.random.default_rng(seed).permutation(self.n_windows)
        require(len(self._order) == self.n_windows, "permutation lost windows")

    def step(self, step: int) -> tuple[Tensor, Tensor]:
        """Return ids and targets, both ``(rows_per_step, seq_len)`` int64; targets are -100 where not trained."""
        if not 0 <= step < self.steps_per_pass:
            raise IndexError(f"step {step} is outside the pass of {self.steps_per_pass} steps")
        windows = self._order[step * self._rows_per_step : (step + 1) * self._rows_per_step]
        require(len(windows) == self._rows_per_step, "short batch")
        ids = np.empty((self._rows_per_step, self._seq_len), dtype=np.int64)
        targets = np.empty((self._rows_per_step, self._seq_len), dtype=np.int64)
        for row, window in enumerate(windows):
            tokens, flags = self._store.window(int(window), self._seq_len)
            ids[row] = tokens[:-1]
            targets[row] = np.where(flags[1:], tokens[1:].astype(np.int64), IGNORE_INDEX)
        return torch.as_tensor(ids), torch.as_tensor(targets)
