"""Write, verify, find and prune training checkpoints.

Layout of one directory:

- ``step_<n>.pt``: weights, optimizer, RNG state and run state, written under ``step_<n>.pt.tmp`` and renamed.
- ``latest.json`` and ``best.json``: the file name, step and SHA-256 of one checkpoint each. A pointer is
  replaced atomically, after the file it names is complete, so a pointer never names a partial file.

``save`` order: write the temporary file, fsync it, read it back to hash it, rename it, then write
``best.json`` (when ``is_best``), then ``latest.json``, fsyncing the directory after each rename, then
delete files no pointer names. Best goes first so that a kill between the two pointer writes leaves ``best.json`` naming the newest file, which is the
file ``load_newest`` resumes from; the other order could resume from a state whose ``best_val_loss`` is
better than anything ``best.json`` points to.

Only files this class writes are ever deleted. Nothing is deleted before a checkpoint named by a pointer
has been verified and loaded, or a save has finished.
"""

from __future__ import annotations

import json
import logging
import math
import os
import pickle
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from packedlm.checks import bounded, expect, require
from packedlm.shards import sha256_file, write_text_atomic

__all__ = [
    "RETRY_WAIT_S",
    "CheckpointError",
    "CheckpointMismatch",
    "CheckpointStore",
    "CheckpointWriteError",
    "TrainState",
]

logger = logging.getLogger(__name__)

LATEST = "latest"
BEST = "best"
POINTER_NAMES = (LATEST, BEST)
COMPILE_PREFIX = "_orig_mod."
# Three attempts in total, so two waits. Short: a network volume that is briefly full or stalled.
RETRY_WAIT_S = (2.0, 10.0)
MAX_ATTEMPTS = len(RETRY_WAIT_S) + 1
DIRECTORY_ENTRIES_MAX = 10_000

_WEIGHTS_NAME = re.compile(r"step_(\d+)\.pt")
_OWN_NAME = re.compile(r"step_\d+\.pt(\.tmp)?|latest\.json\.tmp|best\.json\.tmp")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_PAYLOAD_KEYS = {"model", "optimizer", "train_state", "rng"}


class CheckpointError(Exception):
    """A checkpoint cannot be used: nothing verifies, or a file is not what this code wrote."""


class CheckpointMismatch(CheckpointError):
    """A verified checkpoint belongs to a different config, dataset, model or optimizer."""


class CheckpointWriteError(CheckpointError):
    """A checkpoint could not be written after all attempts. The previous checkpoints are untouched."""


@dataclass(frozen=True)
class TrainState:
    step: int
    best_val_loss: float
    config_hash: str
    data_digest: str
    wandb_run_id: str
    wall_seconds: float = 0.0  # training time of this run so far, across all its starts


@dataclass(frozen=True)
class _Pointer:
    file: str
    step: int
    sha256: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


class _PointerState:
    """What reading one pointer file found: absent, unreadable, or a pointer."""

    def __init__(self, name: str, path: Path) -> None:
        self.name = name
        self.path = path
        self.exists = path.exists()
        self.pointer: _Pointer | None = None
        if self.exists:
            self.pointer = _read_pointer(path)

    @property
    def unreadable(self) -> bool:
        return self.exists and self.pointer is None


def _read_pointer(path: Path) -> _Pointer | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        logger.error(  # obs: allow LOG006 (expected OSError or ValueError; the message carries its text)
            "pointer %s is unreadable: %s", path.name, error
        )
        return None
    problem = _pointer_problem(raw)
    if problem is not None:
        logger.error("pointer %s is unreadable: %s", path.name, problem)
        return None
    return _Pointer(file=raw["file"], step=raw["step"], sha256=raw["sha256"])


def _pointer_problem(raw: object) -> str | None:
    if not isinstance(raw, dict) or set(raw) != {"file", "step", "sha256"}:  # pyright: ignore[reportUnknownArgumentType]
        return "expected an object with file, step and sha256"
    file, step, digest = raw["file"], raw["step"], raw["sha256"]  # pyright: ignore[reportUnknownVariableType]
    if not isinstance(file, str) or _WEIGHTS_NAME.fullmatch(file) is None:
        return "file is not a step_<n>.pt name"
    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        return "step is not a non-negative integer"
    if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
        return "sha256 is not 64 hex digits"
    return None


def _fsync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _rng_state() -> dict[str, Any]:
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    return {"cpu": torch.get_rng_state(), "cuda": cuda}


def _is_byte_tensor(value: object) -> bool:
    return isinstance(value, Tensor) and value.dtype == torch.uint8 and value.ndim == 1


class CheckpointStore:
    def __init__(self, directory: Path, *, sleep: Callable[[float], None] = time.sleep) -> None:
        require(directory.is_dir(), f"checkpoint directory {directory} does not exist")
        self._directory = directory
        self._sleep = sleep
        # The newest step this store has loaded or saved. A save at or below it would go back in time.
        self._step_floor = -1

    def save(self, state: TrainState, model: nn.Module, optimizer: Optimizer, *, is_best: bool) -> None:
        require(state.step >= 0, f"step must not be negative, got {state.step}")
        require(not math.isnan(state.best_val_loss), "best_val_loss is NaN")
        require(state.config_hash != "", "config_hash is empty")
        require(state.data_digest != "", "data_digest is empty")
        require(state.wall_seconds >= 0, f"wall_seconds must not be negative, got {state.wall_seconds}")
        require(state.step > self._step_floor, f"save at step {state.step} does not move past step {self._step_floor}")
        weights = model.state_dict()
        require(
            not any(key.startswith(COMPILE_PREFIX) for key in weights),
            f"state dict has {COMPILE_PREFIX!r} keys: pass the plain module, not the torch.compile wrapper",
        )

        name = f"step_{state.step}.pt"
        final = self._directory / name
        temporary = final.with_name(name + ".tmp")
        payload = {
            "model": weights,
            "optimizer": optimizer.state_dict(),
            "train_state": asdict(state),
            "rng": _rng_state(),
        }
        digest = self._write_verified(payload, temporary)
        os.replace(temporary, final)
        _fsync_directory(self._directory)

        pointer = _Pointer(file=name, step=state.step, sha256=digest)
        # Each rename is made durable before the next step: a lost pointer rename must never be
        # paired with a surviving deletion of the file that pointer used to name.
        if is_best:
            write_text_atomic(self._directory / f"{BEST}.json", pointer.to_json())
            _fsync_directory(self._directory)
        write_text_atomic(self._directory / f"{LATEST}.json", pointer.to_json())
        _fsync_directory(self._directory)
        self._step_floor = state.step
        logger.info("saved checkpoint %s (step %d, best=%s, sha256 %s)", name, state.step, is_best, digest)
        self._prune()

    def load_newest(
        self, model: nn.Module, optimizer: Optimizer, *, config_hash: str, data_digest: str
    ) -> TrainState | None:
        """Resume from the highest-step checkpoint whose hash verifies, or return None if none was ever saved.

        Model, optimizer and RNG are changed only after every check has passed.
        """
        pointers = [_PointerState(which, self._directory / f"{which}.json") for which in POINTER_NAMES]
        if not any(p.exists for p in pointers):
            self._warn_about_unnamed_step_files()
            return None

        chosen = self._newest_verified(pointers)
        path = self._directory / chosen.file
        try:
            raw = torch.load(path, map_location="cpu", weights_only=True)
        except pickle.UnpicklingError as error:
            raise CheckpointError(f"{chosen.file} holds more than tensors and plain values: {error}") from error
        payload = _parse_payload(raw, path)
        state = payload.state
        if state.step != chosen.step:
            raise CheckpointError(f"{chosen.file} holds step {state.step} but its pointer says {chosen.step}")
        if state.config_hash != config_hash:
            raise CheckpointMismatch(
                f"{chosen.file} was written with config_hash {state.config_hash}, this run has {config_hash}"
            )
        if state.data_digest != data_digest:
            raise CheckpointMismatch(
                f"{chosen.file} was written with data_digest {state.data_digest}, this run has {data_digest}"
            )
        cuda_to_restore = _check_fits(payload, model, optimizer, chosen.file)

        optimizer.load_state_dict(payload.optimizer)
        model.load_state_dict(payload.model)
        torch.set_rng_state(payload.rng_cpu)
        if cuda_to_restore:
            torch.cuda.set_rng_state_all(payload.rng_cuda)
        self._step_floor = state.step
        logger.info("resuming from %s at step %d", chosen.file, state.step)
        self._prune()
        return state

    def _write_verified(self, payload: dict[str, Any], temporary: Path) -> str:
        """Write ``temporary`` completely, then hash what is on disk. Retries write errors only."""
        last_error: OSError | None = None
        for attempt in range(MAX_ATTEMPTS):
            if attempt > 0:
                self._sleep(RETRY_WAIT_S[attempt - 1])
            try:
                with temporary.open("wb") as file:
                    torch.save(payload, file)
                    file.flush()
                    os.fsync(file.fileno())
                return sha256_file(temporary)
            except OSError as error:
                last_error = error
                logger.warning(  # obs: allow LOG006 (expected OSError, retried; the last one is chained on the final raise)
                    "writing %s failed on attempt %d of %d: %s", temporary.name, attempt + 1, MAX_ATTEMPTS, error
                )
                temporary.unlink(missing_ok=True)
        raise CheckpointWriteError(f"could not write {temporary.name} in {MAX_ATTEMPTS} attempts") from expect(
            last_error, "the retry loop ended without an error"
        )

    def _newest_verified(self, pointers: list[_PointerState]) -> _Pointer:
        found = {p.pointer.file: p.pointer for p in pointers if p.pointer is not None}
        for pointer in sorted(found.values(), key=lambda p: p.step, reverse=True):
            path = self._directory / pointer.file
            try:
                matches = sha256_file(path) == pointer.sha256
            except OSError as error:
                logger.error(  # obs: allow LOG006 (expected OSError; the message carries its text)
                    "checkpoint %s cannot be read: %s", pointer.file, error
                )
                continue
            if matches:
                return pointer
            logger.error("checkpoint %s is damaged: its SHA-256 differs from its pointer", pointer.file)
        raise CheckpointError(f"checkpoint pointers exist in {self._directory} but none verified")

    def _warn_about_unnamed_step_files(self) -> None:
        for path in self._own_files():
            logger.warning(
                "%s found but no pointer file exists: no save ever completed, so it is not a checkpoint and is kept",
                path.name,
            )

    def _own_files(self) -> list[Path]:
        entries = bounded(sorted(self._directory.iterdir()), DIRECTORY_ENTRIES_MAX, "checkpoint directory")
        return [p for p in entries if _OWN_NAME.fullmatch(p.name) and p.is_file() and not p.is_symlink()]

    def _prune(self) -> None:
        """Delete files this class wrote that no readable pointer names, unless a pointer is unreadable."""
        pointers = [_PointerState(which, self._directory / f"{which}.json") for which in POINTER_NAMES]
        if any(p.unreadable for p in pointers):
            logger.warning("a pointer file is unreadable, so no checkpoint file is deleted")
            return
        named = {p.pointer.file for p in pointers if p.pointer is not None}
        for path in self._own_files():
            if path.name not in named:
                logger.info("removing %s: no pointer names it", path.name)
                path.unlink()


@dataclass(frozen=True)
class _Payload:
    model: dict[str, Tensor]
    optimizer: dict[str, Any]
    state: TrainState
    rng_cpu: Tensor
    rng_cuda: list[Tensor]


def _parse_payload(raw: object, path: Path) -> _Payload:
    if not isinstance(raw, dict) or set(cast("dict[str, Any]", raw)) != _PAYLOAD_KEYS:
        raise CheckpointError(f"{path.name} does not hold {sorted(_PAYLOAD_KEYS)}")
    fields = cast("dict[str, Any]", raw)
    try:
        state = TrainState(**fields["train_state"])
        rng_cpu: Any = fields["rng"]["cpu"]
        rng_cuda: list[Any] = list(fields["rng"]["cuda"])
    except (TypeError, KeyError) as error:
        raise CheckpointError(f"{path.name} has a malformed train_state or rng entry: {error}") from error
    if not (_is_byte_tensor(rng_cpu) and all(_is_byte_tensor(s) for s in rng_cuda)):
        raise CheckpointError(f"{path.name} has RNG states that are not byte tensors")
    model, optimizer = fields["model"], fields["optimizer"]
    if not (isinstance(model, dict) and isinstance(optimizer, dict)):
        raise CheckpointError(f"{path.name} has a model or optimizer entry that is not a dict")
    return _Payload(
        cast("dict[str, Tensor]", model),
        cast("dict[str, Any]", optimizer),
        state,
        rng_cpu,
        cast("list[Tensor]", rng_cuda),
    )


def _check_fits(payload: _Payload, model: nn.Module, optimizer: Optimizer, name: str) -> bool:
    """Raise CheckpointMismatch unless the payload loads into this model and optimizer. Returns whether to set CUDA RNG."""
    current = model.state_dict()
    if payload.model.keys() != current.keys():
        raise CheckpointMismatch(f"{name} and the model have different parameter names")
    for key, tensor in current.items():
        saved = payload.model[key]
        if saved.shape != tensor.shape or saved.dtype != tensor.dtype:
            raise CheckpointMismatch(
                f"{name}: {key} is {tuple(saved.shape)} {saved.dtype}, the model has {tuple(tensor.shape)} {tensor.dtype}"
            )

    saved_groups = payload.optimizer["param_groups"]
    if len(saved_groups) != len(optimizer.param_groups):
        raise CheckpointMismatch(
            f"{name} has {len(saved_groups)} optimizer groups, this optimizer has {len(optimizer.param_groups)}"
        )
    saved_state = payload.optimizer["state"]
    for saved_group, group in zip(saved_groups, optimizer.param_groups, strict=True):
        if len(saved_group["params"]) != len(group["params"]):
            raise CheckpointMismatch(f"{name} has an optimizer group of a different size")
        for param_id, param in zip(saved_group["params"], group["params"], strict=True):
            for entry, value in saved_state.get(param_id, {}).items():
                if isinstance(value, Tensor) and value.ndim > 0 and value.shape != param.shape:
                    raise CheckpointMismatch(f"{name}: optimizer {entry} for parameter {param_id} has the wrong shape")

    saved_devices = len(payload.rng_cuda)
    if saved_devices == 0:
        return False
    if not torch.cuda.is_available():
        logger.warning(
            "%s holds CUDA RNG state for %d devices; this machine has no CUDA, so it is not restored",
            name,
            saved_devices,
        )
        return False
    devices = len(torch.cuda.get_rng_state_all())
    if devices != saved_devices:
        raise CheckpointMismatch(f"{name} holds CUDA RNG state for {saved_devices} devices, this machine has {devices}")
    return True
