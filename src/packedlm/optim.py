"""Loss, learning-rate schedule, optimizer groups and one training step.

The schedule and the optimizer settings are held fixed from the old run. The one change is the loss: it is
averaged over every target in a step, so micro-batches with fewer targets do not count for more per token.
"""

import dataclasses
import math
from dataclasses import dataclass
from typing import Literal, cast

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import LinearCrossEntropyOptions
from torch.optim import AdamW

from packedlm.batches import IGNORE_INDEX
from packedlm.checks import require
from packedlm.model import Transformer

__all__ = [
    "PRETRAIN_CONFIG",
    "StepResult",
    "TrainConfig",
    "learning_rate",
    "make_optimizer",
    "sft_config",
    "summed_loss",
    "training_step",
]

ADAMW_EPS = 1e-8  # the old run's saved optimizer shows this value

# Chunks the vocabulary projection so the full (tokens, vocab) logits are never held at once. The defaults
# resolve the chunk size from the shapes, and accumulate in float32 under bf16.
_LOSS_OPTIONS = LinearCrossEntropyOptions()


@dataclass(frozen=True)
class TrainConfig:
    stage: Literal["pretrain", "sft"]
    steps: int
    micro_batches: int
    rows_per_micro_batch: int
    seq_len: int
    lr_max: float
    lr_min: float
    warmup_steps: int
    weight_decay: float
    beta1: float
    beta2: float
    grad_clip_norm: float
    seed: int

    def __post_init__(self) -> None:
        require(self.stage in ("pretrain", "sft"), f"stage must be 'pretrain' or 'sft', got {self.stage!r}")
        for name in ("steps", "micro_batches", "rows_per_micro_batch", "seq_len"):
            value = getattr(self, name)
            require(value >= 1, f"{name} must be positive, got {value}")
        require(self.lr_max > 0, f"lr_max must be positive, got {self.lr_max}")
        require(self.lr_min >= 0, f"lr_min must not be negative, got {self.lr_min}")
        require(self.lr_min <= self.lr_max, f"lr_min {self.lr_min} must not exceed lr_max {self.lr_max}")
        require(
            0 <= self.warmup_steps < self.steps,
            f"warmup_steps must be in [0, steps), got {self.warmup_steps} with steps {self.steps}",
        )
        require(self.weight_decay >= 0, f"weight_decay must not be negative, got {self.weight_decay}")
        require(0 < self.beta1 < 1, f"beta1 must be in (0, 1), got {self.beta1}")
        require(0 < self.beta2 < 1, f"beta2 must be in (0, 1), got {self.beta2}")
        require(self.grad_clip_norm > 0, f"grad_clip_norm must be positive, got {self.grad_clip_norm}")
        require(self.seed >= 0, f"seed must not be negative, got {self.seed}")


@dataclass(frozen=True)
class StepResult:
    loss: float  # mean over the step's targets
    grad_norm: float  # before clipping
    lr: float
    n_targets: int


PRETRAIN_CONFIG = TrainConfig(
    stage="pretrain",
    steps=18_500,
    micro_batches=8,
    rows_per_micro_batch=32,
    seq_len=2_048,
    lr_max=3e-4,
    lr_min=3e-5,
    warmup_steps=200,
    weight_decay=0.1,
    beta1=0.9,
    beta2=0.95,
    grad_clip_norm=1.0,
    seed=42,
)


def sft_config(steps: int) -> TrainConfig:
    """The SFT config; ``steps`` is one pass over the data, ``BatchPlan.steps_per_pass``, known only after prepare."""
    return dataclasses.replace(PRETRAIN_CONFIG, stage="sft", steps=steps, lr_max=3e-5, lr_min=3e-6, warmup_steps=50)


def learning_rate(step: int, cfg: TrainConfig) -> float:
    """Linear warmup to ``lr_max``, then cosine to ``lr_min`` at the end of the run."""
    require(0 <= step < cfg.steps, f"step {step} is outside the run of {cfg.steps} steps")
    if step < cfg.warmup_steps:
        return cfg.lr_max * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / (cfg.steps - cfg.warmup_steps)
    return cfg.lr_min + 0.5 * (1 + math.cos(math.pi * progress)) * (cfg.lr_max - cfg.lr_min)


def summed_loss(model: Transformer, ids: Tensor, targets: Tensor) -> Tensor:
    """Cross entropy summed over the positions whose target is not ``IGNORE_INDEX``."""
    require(ids.shape == targets.shape, f"ids {tuple(ids.shape)} and targets {tuple(targets.shape)} differ")
    hidden = model(ids)
    return F.linear_cross_entropy(
        hidden.reshape(-1, hidden.shape[-1]),
        model.token_emb.weight,
        targets.reshape(-1),
        reduction="sum",
        ignore_index=IGNORE_INDEX,
        options=_LOSS_OPTIONS,
    )


def make_optimizer(model: Transformer, cfg: TrainConfig) -> AdamW:
    """AdamW with weight decay on parameters of 2 or more dimensions, the tied embedding included."""
    params = list(model.parameters())
    matrices = [p for p in params if p.ndim >= 2]
    others = [p for p in params if p.ndim < 2]
    require(len(matrices) > 0 and len(others) > 0, "expected both matrix and vector parameters")
    return AdamW(
        [
            {"params": matrices, "weight_decay": cfg.weight_decay},
            {"params": others, "weight_decay": 0.0},
        ],
        lr=cfg.lr_max,
        betas=(cfg.beta1, cfg.beta2),
        eps=ADAMW_EPS,
    )


def training_step(
    model: Transformer,
    optimizer: AdamW,
    ids: Tensor,
    targets: Tensor,
    step: int,
    cfg: TrainConfig,
    *,
    n_targets: int | None = None,
) -> StepResult:
    """One optimizer step over ``micro_batches`` equal parts of the batch.

    Each part's summed loss is divided by the target count of the whole step, so the accumulated gradient is
    that of one large batch. A non-finite loss or gradient norm raises before the optimizer changes anything.

    ``n_targets`` is the number of non-ignored targets. A caller that holds the batch on the CPU can count them
    there and pass the count, which saves the device read that counting ``targets`` would cost.
    """
    rows = cfg.micro_batches * cfg.rows_per_micro_batch
    require(ids.shape == (rows, cfg.seq_len), f"expected {rows} rows of seq_len {cfg.seq_len}, got {tuple(ids.shape)}")
    require(targets.shape == ids.shape, f"targets {tuple(targets.shape)} differ from ids {tuple(ids.shape)}")
    if n_targets is None:
        n_targets = int((targets != IGNORE_INDEX).sum())  # a device read when targets are on the GPU
    if n_targets == 0:
        raise ValueError("step has no targets: every position is ignored")
    require(0 < n_targets <= targets.numel(), f"n_targets {n_targets} is outside 1..{targets.numel()}")

    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), dtype=torch.float32, device=ids.device)
    for ids_part, targets_part in zip(ids.chunk(cfg.micro_batches), targets.chunk(cfg.micro_batches), strict=True):
        part_sum = summed_loss(model, ids_part, targets_part)
        (part_sum / n_targets).backward()  # pyright: ignore[reportUnknownMemberType] -- torch stubs
        total += part_sum.detach().float()

    # Not error_if_nonfinite=True: that reads the norm on the host inside clip_grad_norm_, and the loss would need a
    # second read. One transfer carries both, and the check below keeps a non-finite gradient from the optimizer.
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm, error_if_nonfinite=False)
    host_values = cast(list[float], torch.stack([total / n_targets, grad_norm.float()]).tolist())  # pyright: ignore[reportUnknownMemberType] -- torch stubs
    loss, grad_norm_value = host_values
    for name, value in (("loss", loss), ("gradient norm", grad_norm_value)):
        if not math.isfinite(value):
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(f"{name} is not finite at step {step}: {value}")

    lr = learning_rate(step, cfg)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.step()  # pyright: ignore[reportUnknownMemberType] -- torch stubs
    return StepResult(loss=loss, grad_norm=grad_norm_value, lr=lr, n_targets=n_targets)
