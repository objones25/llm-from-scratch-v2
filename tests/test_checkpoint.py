"""Checkpoints: verified writes, newest-verified resume, and kills at every point between file operations."""

import hashlib
import json
import logging
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn
from torch.optim import AdamW

from packedlm import checkpoint
from packedlm.checkpoint import (
    RETRY_WAIT_S,
    CheckpointError,
    CheckpointMismatch,
    CheckpointStore,
    CheckpointWriteError,
    TrainState,
)
from packedlm.checks import CheckFailed

CONFIG = "config-hash-a"
DATA = "data-digest-a"
LOGGER_NAME = "packedlm.checkpoint"


class Kill(BaseException):
    """Stands in for SIGKILL: not an Exception, so no `except Exception` cleanup in the code under test runs."""


def make_state(step: int, best_val_loss: float = float("inf")) -> TrainState:
    return TrainState(
        step=step, best_val_loss=best_val_loss, config_hash=CONFIG, data_digest=DATA, wandb_run_id="run-1"
    )


def make_training(seed: int = 0) -> tuple[nn.Module, AdamW]:
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 2))
    weights = [p for p in model.parameters() if p.ndim >= 2]
    biases = [p for p in model.parameters() if p.ndim < 2]
    optimizer = AdamW([{"params": weights, "weight_decay": 0.1}, {"params": biases, "weight_decay": 0.0}], lr=1e-2)
    return model, optimizer


def train_step(model: nn.Module, optimizer: AdamW) -> None:
    # Draws from the global torch RNG, so a resume that restores the wrong RNG state diverges.
    loss = model(torch.randn(5, 4)).pow(2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def snapshot(model: nn.Module, optimizer: AdamW) -> dict[str, Any]:
    return {"model": model.state_dict(), "optimizer": optimizer.state_dict()}


def deep_copy(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {k: deep_copy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(deep_copy(v) for v in value)
    return value


def same(a: Any, b: Any) -> bool:
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def weight_files(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.glob("step_*.pt"))


def read_pointer(directory: Path, which: str) -> dict[str, Any]:
    return json.loads((directory / f"{which}.json").read_text())


def flip_byte(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    path.write_bytes(bytes(data))


def save_each(
    directory: Path, store: CheckpointStore, model: nn.Module, optimizer: AdamW, schedule: list[tuple[int, bool]]
) -> list[list[str]]:
    """Train one step and save at each (step, is_best); returns the weight files present after each save."""
    history: list[list[str]] = []
    for step, is_best in schedule:
        train_step(model, optimizer)
        store.save(make_state(step), model, optimizer, is_best=is_best)
        history.append(weight_files(directory))
    return history


def write_files(directory: Path, names: list[str]) -> None:
    for name in names:
        (directory / name).write_bytes(b"not a checkpoint")


def assert_nothing_or_the_new_checkpoint(
    directory: Path,
    loaded: TrainState | None,
    loaded_into: tuple[nn.Module, AdamW],
    expected: dict[str, Any],
    files_before: list[str],
) -> None:
    if loaded is None:
        assert not (directory / "latest.json").exists()
        assert not (directory / "best.json").exists()
        assert sorted(p.name for p in directory.iterdir()) == files_before  # nothing found without a pointer is deleted
    else:
        assert loaded.step == 1
        assert same(snapshot(*loaded_into), expected)


def load_fresh(store: CheckpointStore, **overrides: str) -> tuple[TrainState | None, nn.Module, AdamW]:
    model, optimizer = make_training(seed=123)
    ids = {"config_hash": CONFIG, "data_digest": DATA} | overrides
    return store.load_newest(model, optimizer, **ids), model, optimizer


def train_and_save(store: CheckpointStore, steps: dict[int, bool]) -> dict[int, dict[str, Any]]:
    """Train one tiny model, saving at each (step, is_best) in order; returns what was saved at each step."""
    model, optimizer = make_training()
    saved: dict[int, dict[str, Any]] = {}
    done = 0
    for step, is_best in steps.items():
        for _ in range(step - done):
            train_step(model, optimizer)
        done = step
        store.save(make_state(step, best_val_loss=1.0 / step), model, optimizer, is_best=is_best)
        saved[step] = deep_copy(snapshot(model, optimizer))
    return saved


def test_round_trip_restores_weights_optimizer_and_rng(tmp_path):
    store = CheckpointStore(tmp_path)
    model, optimizer = make_training()
    for _ in range(3):
        train_step(model, optimizer)
    expected = deep_copy(snapshot(model, optimizer))
    state = make_state(3, best_val_loss=0.1 + 0.2)
    store.save(state, model, optimizer, is_best=True)
    draws_after_save = torch.rand(4)

    torch.manual_seed(999)
    loaded, model2, optimizer2 = load_fresh(CheckpointStore(tmp_path))

    assert loaded == state
    assert same(snapshot(model2, optimizer2), expected)
    assert torch.equal(torch.rand(4), draws_after_save)


def test_round_trip_keeps_best_val_loss_of_infinity(tmp_path):
    model, optimizer = make_training()
    CheckpointStore(tmp_path).save(make_state(1), model, optimizer, is_best=False)

    loaded, _, _ = load_fresh(CheckpointStore(tmp_path))

    assert loaded is not None
    assert loaded.best_val_loss == float("inf")


def test_next_step_after_resume_matches_an_uninterrupted_run_bit_for_bit(tmp_path):
    model_a, optimizer_a = make_training()
    for _ in range(6):
        train_step(model_a, optimizer_a)

    model_b, optimizer_b = make_training()
    for _ in range(3):
        train_step(model_b, optimizer_b)
    CheckpointStore(tmp_path).save(make_state(3), model_b, optimizer_b, is_best=False)
    torch.manual_seed(31337)  # the resumed process starts with unrelated RNG state
    loaded, model_c, optimizer_c = load_fresh(CheckpointStore(tmp_path))
    for _ in range(3):
        train_step(model_c, optimizer_c)

    assert loaded is not None
    assert same(snapshot(model_c, optimizer_c), snapshot(model_a, optimizer_a))


def test_pointer_files_hold_name_step_and_the_sha256_of_the_file_on_disk(tmp_path):
    model, optimizer = make_training()
    CheckpointStore(tmp_path).save(make_state(7), model, optimizer, is_best=True)

    expected = {
        "file": "step_7.pt",
        "step": 7,
        "sha256": hashlib.sha256((tmp_path / "step_7.pt").read_bytes()).hexdigest(),
    }

    assert read_pointer(tmp_path, "latest") == expected
    assert read_pointer(tmp_path, "best") == expected


def test_hash_covers_the_bytes_on_disk_not_the_bytes_torch_wrote(tmp_path, monkeypatch):
    real_save = torch.save

    def save_then_append(obj, f, *args, **kwargs):
        real_save(obj, f, *args, **kwargs)
        f.write(b"bytes torch never wrote")

    monkeypatch.setattr(torch, "save", save_then_append)
    model, optimizer = make_training()
    CheckpointStore(tmp_path).save(make_state(1), model, optimizer, is_best=True)

    assert (
        read_pointer(tmp_path, "latest")["sha256"] == hashlib.sha256((tmp_path / "step_1.pt").read_bytes()).hexdigest()
    )


def test_saved_file_loads_with_weights_only_on_cpu(tmp_path):
    model, optimizer = make_training()
    CheckpointStore(tmp_path).save(make_state(1), model, optimizer, is_best=True)

    payload = torch.load(tmp_path / "step_1.pt", map_location="cpu", weights_only=True)

    assert set(payload) == {"model", "optimizer", "train_state", "rng"}


class _Unsafe:
    """An object weights_only loading must refuse to rebuild."""


def test_a_file_with_a_pickled_object_is_refused_even_when_its_hash_verifies(tmp_path):
    path = tmp_path / "step_1.pt"
    torch.save({"model": _Unsafe()}, path)
    pointer = {"file": "step_1.pt", "step": 1, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (tmp_path / "latest.json").write_text(json.dumps(pointer))

    with pytest.raises(CheckpointError, match="more than tensors"):
        load_fresh(CheckpointStore(tmp_path))


def test_step_zero_can_be_saved_and_loaded(tmp_path):
    model, optimizer = make_training()
    CheckpointStore(tmp_path).save(make_state(0), model, optimizer, is_best=True)

    loaded, _, _ = load_fresh(CheckpointStore(tmp_path))

    assert loaded == make_state(0)


def test_keeps_at_most_two_weight_files(tmp_path):
    store = CheckpointStore(tmp_path)
    model, optimizer = make_training()
    schedule = [(1, True), (2, False), (3, False), (4, True), (5, False), (6, False)]

    history = save_each(tmp_path, store, model, optimizer, schedule)

    assert history == [
        ["step_1.pt"],
        ["step_1.pt", "step_2.pt"],
        ["step_1.pt", "step_3.pt"],
        ["step_4.pt"],
        ["step_4.pt", "step_5.pt"],
        ["step_4.pt", "step_6.pt"],
    ]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["best.json", "latest.json", "step_4.pt", "step_6.pt"]


def test_prune_leaves_files_this_class_did_not_write(tmp_path):
    keep = ["notes.txt", "step_abc.pt", "step_5.pt.bak", "other.tmp", "step_.pt", "xstep_5.pt", "step_5.pt.tmp.old"]
    write_files(tmp_path, keep)
    (tmp_path / "step_9.pt.d").mkdir()
    model, optimizer = make_training()

    CheckpointStore(tmp_path).save(make_state(1), model, optimizer, is_best=True)

    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [*keep, "step_9.pt.d", "best.json", "latest.json", "step_1.pt"]
    )


def test_flipped_byte_in_latest_falls_back_to_best_and_logs_error(tmp_path, caplog):
    saved = train_and_save(CheckpointStore(tmp_path), {1: True, 2: False})
    flip_byte(tmp_path / "step_2.pt")

    with caplog.at_level(logging.ERROR, logger=LOGGER_NAME):
        loaded, model, optimizer = load_fresh(CheckpointStore(tmp_path))

    assert loaded is not None
    assert loaded.step == 1
    assert same(snapshot(model, optimizer), saved[1])
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "step_2.pt" in errors[0]


def test_flipped_byte_in_best_is_not_used_when_latest_is_newer(tmp_path):
    saved = train_and_save(CheckpointStore(tmp_path), {1: True, 2: False})
    flip_byte(tmp_path / "step_1.pt")

    loaded, model, optimizer = load_fresh(CheckpointStore(tmp_path))

    assert loaded is not None
    assert loaded.step == 2
    assert same(snapshot(model, optimizer), saved[2])


def test_raises_when_checkpoints_exist_but_none_verify(tmp_path, caplog):
    train_and_save(CheckpointStore(tmp_path), {1: True, 2: False})
    flip_byte(tmp_path / "step_1.pt")
    flip_byte(tmp_path / "step_2.pt")

    with caplog.at_level(logging.ERROR, logger=LOGGER_NAME), pytest.raises(CheckpointError, match="none verified"):
        load_fresh(CheckpointStore(tmp_path))

    named = " ".join(r.getMessage() for r in caplog.records if r.levelno == logging.ERROR)
    assert "step_1.pt" in named
    assert "step_2.pt" in named


def test_raises_when_the_file_a_pointer_names_is_missing(tmp_path):
    train_and_save(CheckpointStore(tmp_path), {1: True})
    (tmp_path / "step_1.pt").unlink()

    with pytest.raises(CheckpointError, match="none verified"):
        load_fresh(CheckpointStore(tmp_path))


def test_raises_when_the_file_is_truncated(tmp_path):
    train_and_save(CheckpointStore(tmp_path), {1: True})
    path = tmp_path / "step_1.pt"
    path.write_bytes(path.read_bytes()[:100])

    with pytest.raises(CheckpointError, match="none verified"):
        load_fresh(CheckpointStore(tmp_path))


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "[]",
        json.dumps({"file": "step_1.pt", "step": 1}),
        json.dumps({"file": "../step_1.pt", "step": 1, "sha256": "0" * 64}),
        json.dumps({"file": "step_1.pt", "step": "1", "sha256": "0" * 64}),
        json.dumps({"file": "step_1.pt", "step": 1, "sha256": "zz"}),
    ],
)
def test_unreadable_latest_pointer_falls_back_to_best_and_logs_error(tmp_path, caplog, content):
    saved = train_and_save(CheckpointStore(tmp_path), {1: True, 2: False})
    (tmp_path / "latest.json").write_text(content)

    with caplog.at_level(logging.ERROR, logger=LOGGER_NAME):
        loaded, model, optimizer = load_fresh(CheckpointStore(tmp_path))

    assert loaded is not None
    assert loaded.step == 1
    assert same(snapshot(model, optimizer), saved[1])
    assert any("latest.json" in r.getMessage() for r in caplog.records if r.levelno == logging.ERROR)
    assert weight_files(tmp_path) == ["step_1.pt", "step_2.pt"]  # nothing is pruned while a pointer is unreadable


def test_raises_when_the_only_pointer_is_unreadable(tmp_path):
    train_and_save(CheckpointStore(tmp_path), {1: False})
    (tmp_path / "latest.json").write_text("not json")

    with pytest.raises(CheckpointError, match="none verified"):
        load_fresh(CheckpointStore(tmp_path))


def test_raises_on_different_config_hash(tmp_path):
    train_and_save(CheckpointStore(tmp_path), {1: True})

    with pytest.raises(CheckpointMismatch, match="config_hash"):
        load_fresh(CheckpointStore(tmp_path), config_hash="another-config")


def test_raises_on_different_data_digest(tmp_path):
    train_and_save(CheckpointStore(tmp_path), {1: True})

    with pytest.raises(CheckpointMismatch, match="data_digest"):
        load_fresh(CheckpointStore(tmp_path), data_digest="another-data")


def test_mismatch_in_the_newest_file_never_falls_back_to_an_older_matching_one(tmp_path):
    model, optimizer = make_training()
    store = CheckpointStore(tmp_path)
    store.save(make_state(1), model, optimizer, is_best=True)
    store.save(replace(make_state(2), config_hash="the-new-config"), model, optimizer, is_best=False)

    with pytest.raises(CheckpointMismatch, match="config_hash"):
        load_fresh(CheckpointStore(tmp_path))


def test_failed_load_changes_neither_model_optimizer_nor_rng_nor_files(tmp_path):
    train_and_save(CheckpointStore(tmp_path), {1: True})
    (tmp_path / "step_9.pt").write_bytes(b"orphan")
    model, optimizer = make_training(seed=5)
    train_step(model, optimizer)
    before = deep_copy(snapshot(model, optimizer))
    rng_before = torch.get_rng_state()

    with pytest.raises(CheckpointMismatch):
        CheckpointStore(tmp_path).load_newest(model, optimizer, config_hash="x", data_digest=DATA)

    assert same(snapshot(model, optimizer), before)
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert weight_files(tmp_path) == ["step_1.pt", "step_9.pt"]


def _wider_model() -> tuple[nn.Module, AdamW]:
    model = nn.Sequential(nn.Linear(4, 9), nn.Tanh(), nn.Linear(9, 2))
    return model, AdamW(model.parameters(), lr=1e-2)


def _one_group_optimizer() -> tuple[nn.Module, AdamW]:
    model, _ = make_training()
    return model, AdamW(model.parameters(), lr=1e-2)


def _float64_model() -> tuple[nn.Module, AdamW]:
    model, _ = make_training()
    model = model.double()
    weights = [p for p in model.parameters() if p.ndim >= 2]
    biases = [p for p in model.parameters() if p.ndim < 2]
    return model, AdamW([{"params": weights}, {"params": biases}], lr=1e-2)


@pytest.mark.parametrize("build", [_wider_model, _one_group_optimizer, _float64_model])
def test_a_model_or_optimizer_that_does_not_fit_raises_and_changes_nothing(tmp_path, build):
    train_and_save(CheckpointStore(tmp_path), {2: True})
    model, optimizer = build()
    before = deep_copy(snapshot(model, optimizer))
    rng_before = torch.get_rng_state()

    with pytest.raises(CheckpointMismatch):
        CheckpointStore(tmp_path).load_newest(model, optimizer, config_hash=CONFIG, data_digest=DATA)

    assert same(snapshot(model, optimizer), before)
    assert torch.equal(torch.get_rng_state(), rng_before)


def test_no_pointer_means_none_and_a_step_file_is_warned_about_not_deleted(tmp_path, caplog):
    (tmp_path / "step_4.pt").write_bytes(b"maybe a partial write")
    (tmp_path / "step_5.pt.tmp").write_bytes(b"partial")

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        loaded, _, _ = load_fresh(CheckpointStore(tmp_path))

    assert loaded is None
    assert weight_files(tmp_path) == ["step_4.pt"]
    assert (tmp_path / "step_5.pt.tmp").exists()
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("step_4.pt" in w for w in warnings)


def test_empty_directory_means_none_without_a_warning(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        loaded, _, _ = load_fresh(CheckpointStore(tmp_path))

    assert loaded is None
    assert caplog.records == []


def test_orphans_are_removed_after_a_verified_load(tmp_path):
    train_and_save(CheckpointStore(tmp_path), {1: True, 2: False})
    write_files(tmp_path, ["step_7.pt", "step_8.pt.tmp", "latest.json.tmp", "best.json.tmp"])

    loaded, _, _ = load_fresh(CheckpointStore(tmp_path))

    assert loaded is not None
    assert sorted(p.name for p in tmp_path.iterdir()) == ["best.json", "latest.json", "step_1.pt", "step_2.pt"]


def test_crash_before_pointer_update_resumes_from_previous_and_removes_orphan(tmp_path):
    saved = train_and_save(CheckpointStore(tmp_path), {1: True})
    model, optimizer = make_training()
    train_step(model, optimizer)
    store = CheckpointStore(tmp_path)

    with kill_when(lambda event: event == "replace:step_2.pt.tmp:after"), pytest.raises(Kill):
        store.save(make_state(2), model, optimizer, is_best=True)

    assert weight_files(tmp_path) == ["step_1.pt", "step_2.pt"]
    loaded, model2, optimizer2 = load_fresh(CheckpointStore(tmp_path))
    assert loaded is not None
    assert loaded.step == 1
    assert same(snapshot(model2, optimizer2), saved[1])
    assert weight_files(tmp_path) == ["step_1.pt"]


def test_failed_write_leaves_previous_checkpoint_usable(tmp_path, monkeypatch):
    saved = train_and_save(CheckpointStore(tmp_path), {1: True})
    waits: list[float] = []
    store = CheckpointStore(tmp_path, sleep=waits.append)
    model, optimizer = make_training()
    train_step(model, optimizer)
    attempts: list[bool] = []

    def failing_save(obj, f, *args, **kwargs):
        attempts.append(Path(f.name).exists() and Path(f.name).stat().st_size > 0)  # partial file left by last try?
        f.write(b"partial bytes")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(torch, "save", failing_save)

    with pytest.raises(CheckpointWriteError) as raised:
        store.save(make_state(2), model, optimizer, is_best=True)

    assert isinstance(raised.value.__cause__, OSError)
    assert attempts == [False, False, False]
    assert waits == list(RETRY_WAIT_S)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["best.json", "latest.json", "step_1.pt"]
    monkeypatch.undo()
    loaded, model2, optimizer2 = load_fresh(CheckpointStore(tmp_path))
    assert loaded is not None
    assert loaded.step == 1
    assert same(snapshot(model2, optimizer2), saved[1])


def test_write_succeeds_on_the_third_attempt(tmp_path, monkeypatch):
    real_save = torch.save
    calls: list[int] = []

    def partial_then_fail(obj, f):
        f.write(b"partial")
        raise OSError(5, "I/O error")

    plan = iter([partial_then_fail, partial_then_fail, real_save])

    def flaky_save(obj, f, *args, **kwargs):
        calls.append(1)
        next(plan)(obj, f)

    monkeypatch.setattr(torch, "save", flaky_save)
    waits: list[float] = []
    model, optimizer = make_training()

    CheckpointStore(tmp_path, sleep=waits.append).save(make_state(1), model, optimizer, is_best=True)

    assert len(calls) == 3
    assert waits == list(RETRY_WAIT_S)
    loaded, _, _ = load_fresh(CheckpointStore(tmp_path))
    assert loaded is not None
    assert loaded.step == 1


def test_a_bug_in_the_write_is_not_retried(tmp_path, monkeypatch):
    calls: list[int] = []

    def buggy_save(obj, f, *args, **kwargs):
        calls.append(1)
        raise TypeError("not a write error")

    monkeypatch.setattr(torch, "save", buggy_save)
    waits: list[float] = []
    model, optimizer = make_training()

    with pytest.raises(TypeError, match="not a write error"):
        CheckpointStore(tmp_path, sleep=waits.append).save(make_state(1), model, optimizer, is_best=True)

    assert len(calls) == 1
    assert waits == []
    assert not (tmp_path / "latest.json").exists()


def test_retry_waits_are_short_and_bounded():
    assert len(RETRY_WAIT_S) == 2
    assert all(0 < wait <= 30 for wait in RETRY_WAIT_S)


def test_rejects_a_state_dict_where_only_some_keys_carry_the_compile_prefix(tmp_path):
    model = nn.Sequential(nn.Linear(2, 2))
    model.add_module("_orig_mod", nn.Linear(2, 2))
    optimizer = AdamW(model.parameters())

    with pytest.raises(CheckFailed, match="_orig_mod"):
        CheckpointStore(tmp_path).save(make_state(1), model, optimizer, is_best=True)


def test_rejects_a_torch_compile_state_dict(tmp_path):
    class Wrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._orig_mod = nn.Linear(2, 2)

    model = Wrapper()
    optimizer = AdamW(model.parameters())

    with pytest.raises(CheckFailed, match="_orig_mod"):
        CheckpointStore(tmp_path).save(make_state(1), model, optimizer, is_best=True)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("step", [1, 2])
def test_a_save_that_does_not_move_forward_is_rejected(tmp_path, step):
    store = CheckpointStore(tmp_path)
    model, optimizer = make_training()
    store.save(make_state(2), model, optimizer, is_best=True)

    with pytest.raises(CheckFailed, match="step"):
        store.save(make_state(step), model, optimizer, is_best=True)


def test_resuming_from_the_older_file_lets_the_run_save_the_same_steps_again(tmp_path):
    train_and_save(CheckpointStore(tmp_path), {1: True, 2: False})
    flip_byte(tmp_path / "step_2.pt")
    store = CheckpointStore(tmp_path)
    loaded, model, optimizer = load_fresh(store)
    assert loaded is not None

    train_step(model, optimizer)
    store.save(make_state(2), model, optimizer, is_best=False)

    again, _, _ = load_fresh(CheckpointStore(tmp_path))
    assert again is not None
    assert again.step == 2


@pytest.mark.parametrize(
    "state",
    [
        TrainState(step=-1, best_val_loss=1.0, config_hash="c", data_digest="d", wandb_run_id="r"),
        TrainState(step=1, best_val_loss=float("nan"), config_hash="c", data_digest="d", wandb_run_id="r"),
        TrainState(step=1, best_val_loss=1.0, config_hash="", data_digest="d", wandb_run_id="r"),
        TrainState(step=1, best_val_loss=1.0, config_hash="c", data_digest="", wandb_run_id="r"),
        TrainState(step=1, best_val_loss=1.0, config_hash="c", data_digest="d", wandb_run_id="r", wall_seconds=-1.0),
    ],
)
def test_save_rejects_an_invalid_train_state(tmp_path, state):
    model, optimizer = make_training()

    with pytest.raises(CheckFailed):
        CheckpointStore(tmp_path).save(state, model, optimizer, is_best=True)

    assert list(tmp_path.iterdir()) == []


def test_wall_seconds_survive_a_save_and_load(tmp_path):
    model, optimizer = make_training()
    state = TrainState(
        step=1, best_val_loss=1.0, config_hash=CONFIG, data_digest=DATA, wandb_run_id="run-1", wall_seconds=123.5
    )
    CheckpointStore(tmp_path).save(state, model, optimizer, is_best=False)

    loaded, _, _ = load_fresh(CheckpointStore(tmp_path))

    assert loaded is not None
    assert loaded.wall_seconds == pytest.approx(123.5)


# --- CUDA RNG wiring, with fakes: the real CUDA path needs a GPU ---


@pytest.fixture
def fake_cuda(monkeypatch):
    calls: dict[str, Any] = {"set": []}
    states = [torch.full((5,), 7, dtype=torch.uint8), torch.full((5,), 9, dtype=torch.uint8)]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [s.clone() for s in states])
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda new: calls["set"].append(new))
    return calls, states


def test_cuda_rng_states_of_every_device_are_saved_and_restored(tmp_path, fake_cuda):
    calls, states = fake_cuda
    model, optimizer = make_training()
    CheckpointStore(tmp_path).save(make_state(1), model, optimizer, is_best=True)

    load_fresh(CheckpointStore(tmp_path))

    assert len(calls["set"]) == 1
    assert all(torch.equal(a, b) for a, b in zip(calls["set"][0], states, strict=True))
    assert len(calls["set"][0]) == 2


def test_a_cuda_checkpoint_opens_on_a_machine_without_cuda(tmp_path, fake_cuda, monkeypatch, caplog):
    model, optimizer = make_training()
    CheckpointStore(tmp_path).save(make_state(1), model, optimizer, is_best=True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    calls, _ = fake_cuda

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        loaded, _, _ = load_fresh(CheckpointStore(tmp_path))

    assert loaded is not None
    assert calls["set"] == []
    assert any("CUDA" in r.getMessage() for r in caplog.records)


def test_a_different_number_of_cuda_devices_raises_and_changes_nothing(tmp_path, fake_cuda, monkeypatch):
    model, optimizer = make_training()
    CheckpointStore(tmp_path).save(make_state(1), model, optimizer, is_best=True)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [torch.zeros(5, dtype=torch.uint8)])
    model2, optimizer2 = make_training(seed=3)
    before = deep_copy(snapshot(model2, optimizer2))

    with pytest.raises(CheckpointMismatch, match="CUDA"):
        CheckpointStore(tmp_path).load_newest(model2, optimizer2, config_hash=CONFIG, data_digest=DATA)

    assert same(snapshot(model2, optimizer2), before)


# --- kills at every point between file operations ---

# A killed process never closes the pointer file write_text_atomic had open; the simulated kill leaves it to the GC.
killed_file_is_left_open = pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")

SWEEP_POINTS = 48  # events counted below; test_the_sweep_covers_every_event keeps this honest


@contextmanager
def kill_when(should_kill: Callable[[str], bool], events: list[str] | None = None) -> Iterator[None]:
    """Raise Kill before and after every file operation whose label `should_kill` accepts."""
    patches = pytest.MonkeyPatch()

    def label(kind: str, args: tuple[Any, ...]) -> str:
        first = args[0] if args else ""
        if kind == "replace":
            return f"replace:{Path(first).name}"
        if kind == "unlink":
            return f"unlink:{Path(first).name}"
        if kind == "save":
            return f"save:{Path(args[1].name).name}"
        return kind

    def hit(full: str) -> None:
        if events is not None:
            events.append(full)
        if should_kill(full):
            raise Kill(full)

    def wrap(owner: Any, name: str, kind: str) -> None:
        real = getattr(owner, name)

        def inner(*args: Any, **kwargs: Any) -> Any:
            tag = label(kind, args)
            hit(f"{tag}:before")
            result = real(*args, **kwargs)
            hit(f"{tag}:after")
            return result

        patches.setattr(owner, name, inner)

    wrap(os, "replace", "replace")
    wrap(os, "fsync", "fsync")
    wrap(os, "unlink", "unlink")
    wrap(torch, "save", "save")
    try:
        yield
    finally:
        patches.undo()


def _count_events(directory: Path, *, is_best: bool, with_history: bool) -> list[str]:
    model, optimizer = make_training()
    store = CheckpointStore(directory)
    if with_history:
        train_and_save(store, {1: True, 2: False})
    events: list[str] = []
    with kill_when(lambda _: False, events):
        store.save(make_state(3), model, optimizer, is_best=is_best)
    return events


@pytest.mark.parametrize("is_best", [True, False])
@pytest.mark.parametrize("with_history", [True, False])
def test_the_sweep_covers_every_event(tmp_path, is_best, with_history):
    events = _count_events(tmp_path, is_best=is_best, with_history=with_history)

    assert len(events) <= SWEEP_POINTS
    assert len(events) >= 12  # file write, rename, two pointer writes: a sweep over fewer events is not sweeping


@killed_file_is_left_open
@pytest.mark.parametrize("kill_index", range(SWEEP_POINTS))
@pytest.mark.parametrize("is_best", [True, False])
def test_kill_anywhere_in_save_resumes_from_the_previous_or_the_new_checkpoint(tmp_path, kill_index, is_best):
    saved = train_and_save(CheckpointStore(tmp_path), {1: True, 2: False})
    model, optimizer = make_training()
    for _ in range(3):
        train_step(model, optimizer)
    saved[3] = deep_copy(snapshot(model, optimizer))
    counter = {"n": -1}

    def kill_at_index(_: str) -> bool:
        counter["n"] += 1
        return counter["n"] == kill_index

    store = CheckpointStore(tmp_path)
    try:
        with kill_when(kill_at_index):
            store.save(make_state(3, best_val_loss=1 / 3), model, optimizer, is_best=is_best)
    except Kill:
        pass  # SIGKILL equivalent; when kill_index is past the last event the save simply completes
    loaded, model2, optimizer2 = load_fresh(CheckpointStore(tmp_path))

    assert loaded is not None
    assert loaded.step in (2, 3), "resumed from a checkpoint older than the last good one"
    assert same(snapshot(model2, optimizer2), saved[loaded.step])
    leftovers = {p.name for p in tmp_path.iterdir()} - {"latest.json", "best.json"}
    named_after = {p["file"] for p in _readable_pointers(tmp_path)}
    assert leftovers == named_after, "orphans survived a verified load"

    store2 = CheckpointStore(tmp_path)
    load_fresh(store2)
    store2.save(make_state(4), model2, optimizer2, is_best=False)
    assert len(weight_files(tmp_path)) <= 2
    assert not list(tmp_path.glob("*.tmp"))


def _readable_pointers(directory: Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted(directory.glob("*.json"))]


@killed_file_is_left_open
@pytest.mark.parametrize("kill_index", range(SWEEP_POINTS))
@pytest.mark.parametrize("is_best", [True, False])
def test_kill_anywhere_in_the_first_save_means_none_or_the_new_checkpoint(tmp_path, kill_index, is_best):
    model, optimizer = make_training()
    train_step(model, optimizer)
    expected = deep_copy(snapshot(model, optimizer))
    counter = {"n": -1}

    def kill_at_index(_: str) -> bool:
        counter["n"] += 1
        return counter["n"] == kill_index

    try:
        with kill_when(kill_at_index):
            CheckpointStore(tmp_path).save(make_state(1), model, optimizer, is_best=is_best)
    except Kill:
        pass  # SIGKILL equivalent

    files_before = sorted(p.name for p in tmp_path.iterdir())
    loaded, model2, optimizer2 = load_fresh(CheckpointStore(tmp_path))

    assert_nothing_or_the_new_checkpoint(tmp_path, loaded, (model2, optimizer2), expected, files_before)


def _record_directory_operations(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    events: list[str] = []
    real_replace, real_unlink, real_fsync_directory = os.replace, os.unlink, checkpoint._fsync_directory

    def replace(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        real_replace(src, dst, *args, **kwargs)
        events.append(f"replace:{Path(src).name}")

    def unlink(path: Any, *args: Any, **kwargs: Any) -> None:
        real_unlink(path, *args, **kwargs)
        events.append(f"unlink:{Path(path).name}")

    def fsync_directory(directory: Path) -> None:
        real_fsync_directory(directory)
        events.append("fsync-directory")

    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(os, "unlink", unlink)
    monkeypatch.setattr(checkpoint, "_fsync_directory", fsync_directory)
    return events


def test_every_pointer_rename_is_made_durable_before_the_next_pointer_or_any_deletion(tmp_path, monkeypatch):
    train_and_save(CheckpointStore(tmp_path), {1: True, 2: False})
    model, optimizer = make_training()
    store = CheckpointStore(tmp_path)
    events = _record_directory_operations(monkeypatch)

    store.save(make_state(3), model, optimizer, is_best=True)

    assert events == [
        "replace:step_3.pt.tmp",
        "fsync-directory",
        "replace:best.json.tmp",
        "fsync-directory",
        "replace:latest.json.tmp",
        "fsync-directory",
        "unlink:step_1.pt",
        "unlink:step_2.pt",
    ]


def test_a_latest_only_save_makes_the_pointer_durable_before_deleting_the_old_file(tmp_path, monkeypatch):
    train_and_save(CheckpointStore(tmp_path), {1: True, 2: False})
    model, optimizer = make_training()
    store = CheckpointStore(tmp_path)
    events = _record_directory_operations(monkeypatch)

    store.save(make_state(3), model, optimizer, is_best=False)

    assert events == [
        "replace:step_3.pt.tmp",
        "fsync-directory",
        "replace:latest.json.tmp",
        "fsync-directory",
        "unlink:step_2.pt",
    ]


@killed_file_is_left_open
def test_a_kill_between_the_two_pointer_updates_never_leaves_best_behind_the_state_that_resumes(tmp_path):
    train_and_save(CheckpointStore(tmp_path), {1: True})
    model, optimizer = make_training()
    train_step(model, optimizer)

    # Kill right after the first pointer replace. That pointer must be best: the state that resumes then already has a best.json naming it.
    with (
        kill_when(lambda event: event.startswith("replace:") and event.endswith(".json.tmp:after")),
        pytest.raises(Kill),
    ):
        CheckpointStore(tmp_path).save(make_state(2, best_val_loss=0.5), model, optimizer, is_best=True)

    loaded, _, _ = load_fresh(CheckpointStore(tmp_path))
    assert loaded is not None
    assert loaded.step == 2
    assert read_pointer(tmp_path, "best")["file"] == "step_2.pt"
