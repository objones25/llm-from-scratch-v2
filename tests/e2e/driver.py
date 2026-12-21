"""Runs a small pretraining job in its own process, for the end-to-end resume test.

W&B is replaced by a file of metric lines, so nothing touches the network. With ``--kill-at N`` the process
sends itself SIGKILL as step N (counting from 0) is about to start, so N steps have completed and nothing has
a chance to save or clean up, exactly as with ``kill -9``.
"""

import argparse
import json
import os
import signal
import sys
from pathlib import Path
from typing import Any

import wandb

from packedlm import train as train_module
from packedlm.config import ModelConfig
from packedlm.optim import TrainConfig
from packedlm.train import RunOptions, TrainPaths, train

MODEL = ModelConfig(vocab_size=32768, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=128, rope_theta=10000.0)
CFG = TrainConfig(
    stage="pretrain",
    steps=30,
    micro_batches=2,
    rows_per_micro_batch=2,
    seq_len=64,
    lr_max=3e-3,
    lr_min=3e-4,
    warmup_steps=3,
    weight_decay=0.1,
    beta1=0.9,
    beta2=0.95,
    grad_clip_norm=1.0,
    seed=42,
)
OPTIONS = RunOptions(
    checkpoint_every=10,
    validate_every=10,
    health_every=10,
    sample_every=10,
    probe_rows=2,
    sample_tokens=8,
    old_seq_len=64,
    old_batch_size=2,
)


class _FileRun:
    def __init__(self, run_id: str, metrics_path: Path) -> None:
        self.id, self.name, self.url = run_id, "e2e", None
        self._path = metrics_path

    def define_metric(self, *args: Any, **kwargs: Any) -> None:
        pass

    def log(self, metrics: dict[str, float]) -> None:
        with self._path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(metrics) + "\n")

    def alert(self, title: str, text: str, level: str | None = None) -> None:
        pass

    def finish(self, exit_code: int | None = None) -> None:
        pass


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--kill-at", type=int, default=None)
    args = parser.parse_args()

    wandb.init = lambda **kwargs: _FileRun(kwargs["id"], args.metrics)  # pyright: ignore[reportAttributeAccessIssue]
    if args.kill_at is not None:
        real_step = train_module.training_step

        def kill_before_step(*step_args: Any, **kwargs: Any) -> Any:
            if step_args[4] == args.kill_at:
                os.kill(os.getpid(), signal.SIGKILL)
            return real_step(*step_args, **kwargs)

        train_module.training_step = kill_before_step
    train(CFG, MODEL, TrainPaths(args.data, args.checkpoints, args.validation), options=OPTIONS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
