import dataclasses
import json
import logging
import signal
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import wandb
from safetensors.torch import load_file

from packedlm import budget
from packedlm import train as train_module
from packedlm.batches import BatchPlan
from packedlm.checks import CheckFailed
from packedlm.config import ModelConfig
from packedlm.convert import export_weights
from packedlm.model import Transformer
from packedlm.obslog.json_formatter import JSONFormatter
from packedlm.optim import TrainConfig
from packedlm.shards import PRETRAIN, SFT, ShardWriter, TokenStore
from packedlm.train import (
    PREFETCH_DEPTH,
    RunAlreadyFinished,
    RunOptions,
    TrainPaths,
    _check_store,  # pyright: ignore[reportPrivateUsage]
    _Prefetcher,  # pyright: ignore[reportPrivateUsage]
    _real_token_share,  # pyright: ignore[reportPrivateUsage]
    _throughput_event,  # pyright: ignore[reportPrivateUsage]
    _throughput_is_low,  # pyright: ignore[reportPrivateUsage]
    _trim_samples,  # pyright: ignore[reportPrivateUsage]
    train,
)

END = 1
# The tests use a 512-entry tokenizer (scripts/make_tiny_tokenizer.py): training only encodes and decodes sample
# prompts with it, and at the real 32,768 entries the output layer made each training test take seconds.
TOKENIZER = Path(__file__).resolve().parent / "fixtures" / "tiny_tokenizer.json"
VOCAB = 512
MODEL = ModelConfig(vocab_size=VOCAB, d_model=16, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=24, rope_theta=10000.0)
CFG = TrainConfig(
    stage="pretrain",
    steps=6,
    micro_batches=2,
    rows_per_micro_batch=2,
    seq_len=8,
    lr_max=1e-2,
    lr_min=1e-3,
    warmup_steps=1,
    weight_decay=0.1,
    beta1=0.9,
    beta2=0.95,
    grad_clip_norm=1.0,
    seed=7,
)
SFT_CFG = dataclasses.replace(CFG, stage="sft")
OPTIONS = RunOptions(
    checkpoint_every=2,
    validate_every=3,
    health_every=3,
    sample_every=10**6,
    probe_rows=1,
    old_seq_len=8,
    old_batch_size=2,
    tokenizer_path=TOKENIZER,
)


def _documents(count: int, length: int, seed: int) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    return [[int(t) for t in rng.integers(2, VOCAB, size=length)] for _ in range(count)]


def _build_store(directory: Path, kind: str, documents: list[list[int]], flags: list[list[bool]] | None = None) -> None:
    with ShardWriter(
        directory, kind=kind, vocab_size=VOCAB, end_id=END, source_revision="r", tokenizer_sha256="t"
    ) as writer:
        for index, document in enumerate(documents):
            writer.add(document, None if flags is None else flags[index])


def _conversations(count: int, seed: int) -> tuple[list[list[int]], list[list[bool]]]:
    documents = _documents(count, 20, seed)
    return documents, [[False] * 10 + [True] * 10 for _ in documents]


@pytest.fixture(scope="module")
def inputs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Read-only data directories; no test writes into them."""
    root = tmp_path_factory.mktemp("inputs")
    _build_store(root / "pretrain", PRETRAIN, _documents(100, 10, 1))
    chats, chat_flags = _conversations(60, 2)
    _build_store(root / "chat", SFT, chats, chat_flags)
    _build_store(root / "filler", PRETRAIN, [[END] * 30 for _ in range(10)])
    validation = root / "validation"
    _build_store(validation / "packed", PRETRAIN, _documents(20, 10, 3))
    val_chats, val_flags = _conversations(6, 4)
    _build_store(validation / "sft", SFT, val_chats, val_flags)
    unpacked = _documents(4, 10, 5)
    np.savez(
        validation / "unpacked.npz",
        ids=np.array(["a", "b", "c", "d"]),
        tokens=np.array([t for d in unpacked for t in d], dtype=np.uint16),
        offsets=np.arange(0, 50, 10, dtype=np.int64),
    )
    torch.manual_seed(11)
    export_weights(Transformer(MODEL), TOKENIZER, root / "init")
    return {name: root / name for name in ("pretrain", "chat", "filler", "validation", "init")}


class FakeRun:
    def __init__(self, run_id: str) -> None:
        self.id, self.name, self.url = run_id, "fake", None
        self.logged: list[dict[str, float]] = []
        self.finished: list[int | None] = []
        self.alerts: list[tuple[str, str]] = []

    def define_metric(self, *args: Any, **kwargs: Any) -> None:
        pass

    def log(self, metrics: dict[str, float]) -> None:
        self.logged.append(dict(metrics))

    def alert(self, title: str, text: str, level: str | None = None) -> None:  # noqa: ARG002 -- the real signature
        self.alerts.append((title, text))

    def finish(self, exit_code: int | None = None) -> None:
        self.finished.append(exit_code)


@pytest.fixture
def wandb_runs(monkeypatch: pytest.MonkeyPatch) -> list[tuple[dict[str, Any], FakeRun]]:
    """Stands in for wandb.init; each call is recorded with the run it returned."""
    calls: list[tuple[dict[str, Any], FakeRun]] = []

    def fake_init(**kwargs: Any) -> FakeRun:
        run = FakeRun(kwargs["id"])
        calls.append((kwargs, run))
        return run

    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setattr(wandb, "init", fake_init)
    return calls


class _Killed(BaseException):
    """Stands in for kill -9: nothing in train() may catch it or save because of it."""


def _hook_training_step(monkeypatch: pytest.MonkeyPatch, index: int, *, before: Any = None, after: Any = None) -> None:
    """Wrap training_step: ``before(model)`` runs ahead of step ``index`` and ``after()`` once it has finished."""
    real = train_module.training_step

    def hooked(*args: Any, **kwargs: Any) -> Any:
        if args[4] == index and before is not None:
            before(args[0])
        result = real(*args, **kwargs)
        if args[4] == index and after is not None:
            after()
        return result

    monkeypatch.setattr(train_module, "training_step", hooked)


def _poison(model: Transformer) -> None:
    with torch.no_grad():
        model.token_emb.weight.fill_(float("nan"))


def _kill(_model: Transformer) -> None:
    raise _Killed


def _make_close_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    """_Prefetcher.close stops its thread as usual, then reports that the thread would not stop."""
    real_close = _Prefetcher.close

    def failing_close(self: _Prefetcher) -> None:
        real_close(self)
        raise CheckFailed("thread stuck")

    monkeypatch.setattr(_Prefetcher, "close", failing_close)


def _batch_step_failing_at(fail_at: int) -> Any:
    real = BatchPlan.step

    def step(self: BatchPlan, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        if step == fail_at:
            raise OSError("shard unreadable")
        return real(self, step)

    return step


def _paths(inputs: dict[str, Path], tmp_path: Path, *, data: str = "pretrain", init: bool = False) -> TrainPaths:
    return TrainPaths(
        data=inputs[data],
        checkpoints=tmp_path / "run",
        validation=inputs["validation"],
        init=inputs["init"] if init else None,
    )


def _pointer(directory: Path, name: str) -> dict[str, Any]:
    return json.loads((directory / f"{name}.json").read_text())


def _weights(directory: Path) -> dict[str, torch.Tensor]:
    return load_file(directory / "final" / "model.safetensors")


def _losses(run: FakeRun) -> dict[int, float]:
    return {int(m["step"]): m["train/loss"] for m in run.logged if "train/loss" in m}


def _sample_steps(directory: Path) -> list[int]:
    return [json.loads(line)["step"] for line in (directory / "samples.jsonl").read_text().splitlines()]


# --- exact resume ----------------------------------------------------------------------------------------------


def test_interrupted_run_equals_uninterrupted_run_bit_for_bit(inputs, tmp_path, wandb_runs):
    straight = _paths(inputs, tmp_path / "a")
    broken = _paths(inputs, tmp_path / "b")

    train(CFG, MODEL, straight, options=OPTIONS)
    train(CFG, MODEL, broken, stop_after_step=3, options=OPTIONS)
    train(CFG, MODEL, broken, options=OPTIONS)

    whole, resumed = _weights(straight.checkpoints), _weights(broken.checkpoints)
    assert whole.keys() == resumed.keys()
    assert all(torch.equal(whole[name], resumed[name]) for name in whole)
    straight_losses = _losses(wandb_runs[0][1])
    resumed_losses = _losses(wandb_runs[2][1])
    assert sorted(resumed_losses) == [4, 5, 6]
    assert all(resumed_losses[step] == straight_losses[step] for step in resumed_losses)


def test_resume_stays_bit_exact_with_validation_and_sampling_at_every_checkpoint(inputs, tmp_path, wandb_runs):
    """The smoke stage validates and samples every 100 steps; neither may use or move any RNG the steps depend on.

    One run validates and samples after every step, stops after step 2 and resumes. It must end identical to a run
    that never validates, samples or stops: an evaluation that moved an RNG would show within the first leg (after
    step 1), across the checkpoint (after step 2) or within the resumed leg (after step 3).
    """
    cfg = dataclasses.replace(CFG, steps=4)
    eval_options = dataclasses.replace(OPTIONS, checkpoint_every=2, validate_every=1, sample_every=1, sample_tokens=3)
    quiet_options = dataclasses.replace(OPTIONS, checkpoint_every=2, validate_every=10**6, sample_every=10**6)
    quiet = _paths(inputs, tmp_path / "quiet")
    broken = _paths(inputs, tmp_path / "broken")

    train(cfg, MODEL, quiet, options=quiet_options)
    train(cfg, MODEL, broken, stop_after_step=2, options=eval_options)
    train(cfg, MODEL, broken, options=eval_options)

    without, resumed = _weights(quiet.checkpoints), _weights(broken.checkpoints)
    assert without.keys() == resumed.keys()
    assert all(torch.equal(without[name], resumed[name]) for name in without)
    quiet_losses, resumed_losses = _losses(wandb_runs[0][1]), _losses(wandb_runs[2][1])
    assert sorted(resumed_losses) == [3, 4]
    assert all(resumed_losses[step] == quiet_losses[step] for step in resumed_losses)


def test_the_wandb_run_is_named_for_its_stage_and_untagged_unless_told_otherwise(inputs, tmp_path, wandb_runs):
    train(CFG, MODEL, _paths(inputs, tmp_path), options=OPTIONS)

    kwargs = wandb_runs[0][0]
    assert (kwargs["name"], kwargs["tags"]) == ("pretrain", None)


def test_a_smoke_run_gets_its_own_wandb_name_and_a_smoke_tag(inputs, tmp_path, wandb_runs):
    options = dataclasses.replace(OPTIONS, wandb_name="smoke", wandb_tags=("smoke",))

    train(CFG, MODEL, _paths(inputs, tmp_path), options=options)

    kwargs = wandb_runs[0][0]
    assert (kwargs["name"], kwargs["tags"]) == ("smoke", ["smoke"])


def test_main_passes_the_wandb_name_and_tags_through(tmp_path, monkeypatch):
    seen: list[RunOptions] = []

    def fake_train(cfg: TrainConfig, model_cfg: ModelConfig, paths: TrainPaths, **kwargs: Any) -> Any:
        seen.append(kwargs["options"])
        return train_module.TrainState(2, 1.0, "h", "d", "r")

    monkeypatch.setattr(train_module, "train", fake_train)
    monkeypatch.setattr(train_module, "configure", lambda **_: {})
    argv = ["pretrain", "--data", "d", "--checkpoints", str(tmp_path / "c"), "--validation", "v"]

    train_module.main(argv)
    train_module.main([*argv, "--wandb-name", "smoke", "--wandb-tag", "smoke", "--wandb-tag", "gpu"])

    assert [(o.wandb_name, o.wandb_tags) for o in seen] == [(None, ()), ("smoke", ("smoke", "gpu"))]


def test_resumed_run_keeps_its_wandb_id(inputs, tmp_path, wandb_runs):
    paths = _paths(inputs, tmp_path)

    train(CFG, MODEL, paths, stop_after_step=2, options=OPTIONS)
    train(CFG, MODEL, paths, options=OPTIONS)

    (first, _), (second, _) = wandb_runs
    assert first["id"] == second["id"]
    assert second["resume"] == "allow"


def test_a_run_resumed_from_its_final_checkpoint_completes_the_export(inputs, tmp_path, wandb_runs):
    paths = _paths(inputs, tmp_path)
    train(CFG, MODEL, paths, options=OPTIONS)
    expected = _weights(paths.checkpoints)
    (paths.checkpoints / "DONE.json").unlink()  # the kill came after the last checkpoint, before the export finished
    (paths.checkpoints / "final" / "model.safetensors").unlink()

    train(CFG, MODEL, paths, options=OPTIONS)

    assert json.loads((paths.checkpoints / "DONE.json").read_text())["step"] == 6
    resumed = _weights(paths.checkpoints)
    assert all(torch.equal(expected[name], resumed[name]) for name in expected)
    assert len(wandb_runs) == 2


# --- stopping --------------------------------------------------------------------------------------------------


def test_sigterm_saves_a_checkpoint_and_exits_cleanly(inputs, tmp_path, wandb_runs, monkeypatch):
    _hook_training_step(monkeypatch, 1, after=lambda: signal.raise_signal(signal.SIGTERM))
    handler_before = signal.getsignal(signal.SIGTERM)
    paths = _paths(inputs, tmp_path)

    state = train(CFG, MODEL, paths, options=dataclasses.replace(OPTIONS, checkpoint_every=100))

    assert state.step == 2
    assert _pointer(paths.checkpoints, "latest")["step"] == 2
    assert not (paths.checkpoints / "DONE.json").exists()
    assert wandb_runs[0][1].finished == [None]
    assert signal.getsignal(signal.SIGTERM) is handler_before


def test_sigterm_during_validation_still_saves_that_step(inputs, tmp_path, wandb_runs, monkeypatch):
    real_loss = train_module.packed_loss

    def loss_then_terminate(*args: Any, **kwargs: Any) -> float:
        signal.raise_signal(signal.SIGTERM)
        return real_loss(*args, **kwargs)

    monkeypatch.setattr(train_module, "packed_loss", loss_then_terminate)
    paths = _paths(inputs, tmp_path)

    state = train(CFG, MODEL, paths, options=dataclasses.replace(OPTIONS, checkpoint_every=100))

    assert state.step == 3
    assert _pointer(paths.checkpoints, "latest")["step"] == 3


def test_non_finite_loss_stops_without_overwriting_latest(inputs, tmp_path, wandb_runs, monkeypatch):
    _hook_training_step(monkeypatch, 2, before=_poison)
    paths = _paths(inputs, tmp_path)
    options = dataclasses.replace(OPTIONS, checkpoint_every=1)

    with pytest.raises(FloatingPointError, match="not finite at step 2"):
        train(CFG, MODEL, paths, options=options)

    assert _pointer(paths.checkpoints, "latest")["step"] == 2
    assert not (paths.checkpoints / "step_3.pt").exists()
    assert not (paths.checkpoints / "DONE.json").exists()
    assert wandb_runs[0][1].finished == [1]


# --- inputs that must be refused -------------------------------------------------------------------------------


def test_pretraining_rejects_data_with_filler(inputs, tmp_path, wandb_runs):
    with pytest.raises(ValueError, match="real-token share"):
        train(CFG, MODEL, _paths(inputs, tmp_path, data="filler"), options=OPTIONS)

    assert wandb_runs == []


def test_sft_requires_initial_weights(inputs, tmp_path, wandb_runs):
    with pytest.raises(ValueError, match="needs initial weights"):
        train(SFT_CFG, MODEL, _paths(inputs, tmp_path, data="chat"), options=OPTIONS)


def test_pretraining_refuses_initial_weights(inputs, tmp_path, wandb_runs):
    with pytest.raises(ValueError, match="only the sft stage takes them"):
        train(CFG, MODEL, _paths(inputs, tmp_path, init=True), options=OPTIONS)


def test_a_run_longer_than_one_pass_of_the_data_is_refused_before_it_starts(inputs, tmp_path, wandb_runs):
    too_long = dataclasses.replace(CFG, steps=10_000)

    with pytest.raises(ValueError, match="one pass"):
        train(too_long, MODEL, _paths(inputs, tmp_path), options=OPTIONS)


def test_data_of_the_other_stage_is_refused(inputs, tmp_path, wandb_runs):
    with pytest.raises(ValueError, match="was given sft data"):
        train(CFG, MODEL, _paths(inputs, tmp_path, data="chat"), options=OPTIONS)


def test_finished_run_refuses_to_train_again(inputs, tmp_path, wandb_runs):
    paths = _paths(inputs, tmp_path)
    train(CFG, MODEL, paths, options=OPTIONS)

    with pytest.raises(RunAlreadyFinished, match=r"DONE\.json"):
        train(CFG, MODEL, paths, options=OPTIONS)

    assert len(wandb_runs) == 1


def test_stop_after_step_must_be_positive(inputs, tmp_path, wandb_runs):
    with pytest.raises(ValueError, match="stop_after_step"):
        train(CFG, MODEL, _paths(inputs, tmp_path), stop_after_step=0, options=OPTIONS)


# --- what a finished run leaves ---------------------------------------------------------------------------------


def test_a_finished_pretraining_run_writes_done_weights_and_a_best_checkpoint(inputs, tmp_path, wandb_runs):
    paths = _paths(inputs, tmp_path)

    state = train(CFG, MODEL, paths, options=OPTIONS)

    done = json.loads((paths.checkpoints / "DONE.json").read_text())
    assert set(done) == {"step", "final_val_loss", "best_val_loss", "wandb_run_id"}
    assert done["step"] == 6
    assert done["wandb_run_id"] == wandb_runs[0][1].id
    assert done["best_val_loss"] <= done["final_val_loss"]
    last_validation = [m for m in wandb_runs[0][1].logged if "val/packed_loss" in m][-1]
    assert done["final_val_loss"] == last_validation["val/packed_loss"]
    assert last_validation["step"] == 6
    assert done["best_val_loss"] == state.best_val_loss
    assert _pointer(paths.checkpoints, "latest")["step"] == 6
    assert (paths.checkpoints / "best.json").exists()
    exported = {p.name for p in (paths.checkpoints / "final").iterdir()}
    assert {"config.json", "model.safetensors", "tokenizer.json"} <= exported


def test_every_step_logs_the_metrics_in_the_design_table(inputs, tmp_path, wandb_runs):
    train(CFG, MODEL, _paths(inputs, tmp_path), options=OPTIONS)

    per_step = [m for m in wandb_runs[0][1].logged if "train/loss" in m]
    assert [m["step"] for m in per_step] == [1, 2, 3, 4, 5, 6]
    expected = {
        "train/loss",
        "train/lr",
        "train/grad_norm",
        "train/tokens_per_s",
        "train/step_time_s",
        "train/data_wait_s",
        "train/real_token_share",
    }
    assert expected <= set(per_step[0])
    assert per_step[0]["train/real_token_share"] == pytest.approx(1.0)
    assert per_step[0]["train/lr"] == pytest.approx(1e-2)


def test_every_step_writes_one_json_log_record_with_the_numbers_the_smoke_stage_reads(inputs, tmp_path, wandb_runs):
    log_path = tmp_path / "train.log.jsonl"
    handler = logging.FileHandler(log_path)
    handler.setFormatter(JSONFormatter())
    step_logger = logging.getLogger("packedlm.train")
    old_level = step_logger.level
    step_logger.addHandler(handler)
    step_logger.setLevel(logging.INFO)
    try:
        train(CFG, MODEL, _paths(inputs, tmp_path), options=OPTIONS)
    finally:
        step_logger.removeHandler(handler)
        step_logger.setLevel(old_level)
        handler.close()

    records = [json.loads(line) for line in log_path.read_text().splitlines()]
    steps = [r for r in records if r["message"] == "step"]
    assert [r["step"] for r in steps] == [1, 2, 3, 4, 5, 6]
    wandb_steps = [m for m in wandb_runs[0][1].logged if "train/loss" in m]
    for record, logged in zip(steps, wandb_steps, strict=True):
        assert record["loss"] == logged["train/loss"]
        assert record["tokens_per_s"] == logged["train/tokens_per_s"]
        assert {"lr", "grad_norm", "step_time_s", "data_wait_s"} <= set(record)
        assert record["level"] == "INFO"
    # the launcher's smoke stage reads exactly these lines
    assert budget.step_losses(log_path.read_text().splitlines(), first=1, last=6) == {
        r["step"]: r["loss"] for r in steps
    }
    assert all(isinstance(r["timestamp"], str) for r in steps)  # the smoke stage times steps from these
    assert budget.step_losses(log_path.read_text().splitlines(), first=1, last=6)


def test_each_validation_logs_how_long_validation_and_sampling_took(inputs, tmp_path, wandb_runs):
    log_path = tmp_path / "train.log.jsonl"
    handler = logging.FileHandler(log_path)
    handler.setFormatter(JSONFormatter())
    step_logger = logging.getLogger("packedlm.train")
    old_level = step_logger.level
    step_logger.addHandler(handler)
    step_logger.setLevel(logging.INFO)
    options = dataclasses.replace(OPTIONS, validate_every=3, sample_every=2, sample_tokens=2)
    try:
        train(CFG, MODEL, _paths(inputs, tmp_path), options=options)
    finally:
        step_logger.removeHandler(handler)
        step_logger.setLevel(old_level)
        handler.close()

    records = [json.loads(line) for line in log_path.read_text().splitlines()]
    evaluations = [r for r in records if r["message"] == "evaluation"]
    assert [r["step"] for r in evaluations] == [2, 3, 4, 6]  # sampled at 2, 4, 6 and validated at 3, 6
    by_step = {r["step"]: r for r in evaluations}
    assert by_step[2]["validate_s"] == pytest.approx(0.0)
    assert by_step[3]["sample_s"] == pytest.approx(0.0)
    assert min(by_step[2]["sample_s"], by_step[3]["validate_s"], by_step[6]["validate_s"], by_step[6]["sample_s"]) > 0.0


def test_health_validation_and_old_protocol_losses_are_logged_on_their_steps(inputs, tmp_path, wandb_runs):
    train(CFG, MODEL, _paths(inputs, tmp_path), options=OPTIONS)

    logged = wandb_runs[0][1].logged
    health = [m for m in logged if any(k.startswith("health/") for k in m)]
    validation = [m for m in logged if "val/packed_loss" in m]
    assert [m["step"] for m in health] == [3, 6]
    assert [m["step"] for m in validation] == [3, 6]
    assert all("val/old_protocol_loss" in m for m in validation)
    assert "health/block_01/update_to_weight" in health[0]
    assert "health/block_01/grad_norm" in health[0]


def test_sft_validates_on_the_smoltalk_store_and_samples_chat_answers(inputs, tmp_path, wandb_runs):
    paths = _paths(inputs, tmp_path, data="chat", init=True)
    options = dataclasses.replace(OPTIONS, sample_every=3, sample_tokens=3)

    train(SFT_CFG, MODEL, paths, options=options)

    logged = wandb_runs[0][1].logged
    assert [m["step"] for m in logged if "val/smoltalk_loss" in m] == [3, 6]
    assert not any("val/packed_loss" in m for m in logged)
    lines = [json.loads(line) for line in (paths.checkpoints / "samples.jsonl").read_text().splitlines()]
    assert [line["step"] for line in lines] == [3, 6]
    assert len(lines[0]["answers"]) == 8


# --- samples ---------------------------------------------------------------------------------------------------


def test_samples_are_not_duplicated_after_resume(inputs, tmp_path, wandb_runs, monkeypatch):
    real_step = train_module.training_step
    paths = _paths(inputs, tmp_path)
    options = dataclasses.replace(OPTIONS, checkpoint_every=3, validate_every=2, sample_every=2, sample_tokens=3)
    _hook_training_step(monkeypatch, 5, before=_kill)
    with pytest.raises(_Killed):
        train(CFG, MODEL, paths, options=options)
    before = _sample_steps(paths.checkpoints)
    monkeypatch.setattr(train_module, "training_step", real_step)

    train(CFG, MODEL, paths, options=options)

    assert before == [2, 4]  # step 4 was sampled, but only step 3 was saved
    assert _sample_steps(paths.checkpoints) == [2, 4, 6]


def test_trim_samples_drops_later_steps_and_a_torn_last_line(tmp_path):
    path = tmp_path / "samples.jsonl"
    path.write_text('{"step": 2, "answers": []}\n{"step": 4, "answers": []}\n{"step": 6, "ans')

    _trim_samples(path, resumed_step=4)

    assert path.read_text() == '{"step": 2, "answers": []}\n{"step": 4, "answers": []}\n'


def test_trim_samples_leaves_a_clean_file_alone_and_ignores_a_missing_one(tmp_path):
    path = tmp_path / "samples.jsonl"
    text = '{"step": 2, "answers": []}\n'
    path.write_text(text)
    before = path.stat().st_mtime_ns

    _trim_samples(path, resumed_step=2)
    _trim_samples(tmp_path / "absent.jsonl", resumed_step=2)

    assert path.read_text() == text
    assert path.stat().st_mtime_ns == before


def test_trim_samples_adds_the_newline_a_complete_last_line_is_missing(tmp_path):
    path = tmp_path / "samples.jsonl"
    path.write_text('{"step": 2, "answers": []}')

    _trim_samples(path, resumed_step=2)

    assert path.read_text() == '{"step": 2, "answers": []}\n'


# --- alerts and optional inputs --------------------------------------------------------------------------------


def test_throughput_below_seventy_percent_of_the_baseline_is_a_warning_and_training_goes_on(
    inputs, tmp_path, wandb_runs, caplog
):
    options = dataclasses.replace(OPTIONS, throughput_baseline=1e12)

    with caplog.at_level(logging.WARNING):
        state = train(CFG, MODEL, _paths(inputs, tmp_path), options=options)

    assert state.step == 6
    assert any("below 70%" in r.getMessage() for r in caplog.records)


def test_no_throughput_warning_without_a_baseline(inputs, tmp_path, wandb_runs, caplog):
    with caplog.at_level(logging.WARNING):
        train(CFG, MODEL, _paths(inputs, tmp_path), options=OPTIONS)

    assert not any("throughput" in r.getMessage() for r in caplog.records)


def test_an_attention_logit_past_1000_is_a_warning_and_training_goes_on(
    inputs, tmp_path, wandb_runs, caplog, monkeypatch
):
    monkeypatch.setattr(
        train_module, "block_health", lambda _model, _probe: {"health/block_00/max_attention_logit": 1500.0}
    )

    with caplog.at_level(logging.WARNING):
        state = train(CFG, MODEL, _paths(inputs, tmp_path), options=OPTIONS)

    assert state.step == 6
    assert any("attention logit" in r.getMessage() for r in caplog.records)


def test_spend_is_logged_only_when_a_price_is_given(inputs, tmp_path, wandb_runs):
    train(CFG, MODEL, _paths(inputs, tmp_path / "free"), options=OPTIONS)
    train(CFG, MODEL, _paths(inputs, tmp_path / "paid"), options=dataclasses.replace(OPTIONS, dollars_per_hour=2.0))

    free, paid = wandb_runs[0][1].logged, wandb_runs[1][1].logged
    assert not any("train/spend_usd" in m for m in free)
    assert all(m["train/spend_usd"] >= 0 for m in paid if "train/loss" in m)


# --- the loader thread -----------------------------------------------------------------------------------------


class _FakePlan:
    def __init__(self, fail_at: int | None = None) -> None:
        self.calls: list[int] = []
        self.fail_at = fail_at
        self.third_call = threading.Event()
        self.fourth_call = threading.Event()

    def step(self, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        self.calls.append(step)
        if len(self.calls) == PREFETCH_DEPTH + 1:
            self.third_call.set()
        if len(self.calls) == PREFETCH_DEPTH + 2:
            self.fourth_call.set()
        if step == self.fail_at:
            raise OSError("shard unreadable")
        return torch.full((2, 4), step), torch.full((2, 4), step)


def test_the_loader_runs_at_most_two_batches_ahead_and_yields_steps_in_order():
    plan = _FakePlan()
    loader = _Prefetcher(plan, first=0, last=10, end_id=END)  # pyright: ignore[reportArgumentType]
    try:
        assert plan.third_call.wait(timeout=5)
        assert not plan.fourth_call.wait(timeout=0.2)
        steps = [loader.get().step for _ in range(3)]
    finally:
        loader.close()

    assert steps == [0, 1, 2]
    assert PREFETCH_DEPTH == 2


def test_an_error_in_the_loader_thread_is_raised_in_the_main_loop_and_the_thread_ends():
    loader = _Prefetcher(_FakePlan(fail_at=1), first=0, last=5, end_id=END)  # pyright: ignore[reportArgumentType]
    try:
        assert loader.get().step == 0
        with pytest.raises(OSError, match="shard unreadable"):
            loader.get()
    finally:
        loader.close()

    assert not any(t.name == "batch-prefetch" for t in threading.enumerate())


def test_closing_the_loader_early_stops_its_thread_even_when_it_is_blocked():
    loader = _Prefetcher(_FakePlan(), first=0, last=100, end_id=END)  # pyright: ignore[reportArgumentType]
    loader.get()

    loader.close()

    assert not any(t.name == "batch-prefetch" for t in threading.enumerate())


def test_closing_the_loader_early_stops_the_producer_at_once():
    plan = _FakePlan()
    loader = _Prefetcher(plan, first=0, last=1000, end_id=END)  # pyright: ignore[reportArgumentType]
    loader.get()

    loader.close()

    assert len(plan.calls) <= PREFETCH_DEPTH + 2


def test_the_loader_refuses_an_empty_range_and_its_thread_cannot_keep_the_process_alive():
    with pytest.raises(CheckFailed, match="is empty"):
        _Prefetcher(_FakePlan(), first=3, last=3, end_id=END)  # pyright: ignore[reportArgumentType]

    loader = _Prefetcher(_FakePlan(), first=0, last=5, end_id=END)  # pyright: ignore[reportArgumentType]
    try:
        thread = next(t for t in threading.enumerate() if t.name == "batch-prefetch")
        assert thread.daemon
    finally:
        loader.close()


def test_asking_for_a_batch_after_the_last_one_reports_a_finished_loader(monkeypatch):
    monkeypatch.setattr(train_module, "LOADER_POLL_S", 0.05)
    loader = _Prefetcher(_FakePlan(), first=0, last=2, end_id=END)  # pyright: ignore[reportArgumentType]
    try:
        loader.get()
        loader.get()
        with pytest.raises(RuntimeError, match="ended without a batch"):
            loader.get()
    finally:
        loader.close()


def test_a_loader_error_inside_train_stops_the_run_and_finishes_wandb_as_failed(
    inputs, tmp_path, wandb_runs, monkeypatch
):
    monkeypatch.setattr(BatchPlan, "step", _batch_step_failing_at(2))

    with pytest.raises(OSError, match="shard unreadable"):
        train(CFG, MODEL, _paths(inputs, tmp_path), options=OPTIONS)

    assert wandb_runs[0][1].finished == [1]
    assert not any(t.name == "batch-prefetch" for t in threading.enumerate())


# --- command line ----------------------------------------------------------------------------------------------


def test_main_returns_zero_after_a_clean_stop_and_passes_the_arguments_through(tmp_path, monkeypatch):
    seen: dict[str, Any] = {}

    def fake_train(cfg: TrainConfig, model_cfg: ModelConfig, paths: TrainPaths, **kwargs: Any) -> Any:
        seen.update(cfg=cfg, paths=paths, **kwargs)
        return train_module.TrainState(2, 1.0, "h", "d", "r")

    monkeypatch.setattr(train_module, "train", fake_train)
    monkeypatch.setattr(train_module, "configure", lambda **_: {})
    argv = ["pretrain", "--data", "d", "--checkpoints", str(tmp_path / "c"), "--validation", "v"]

    code = train_module.main(
        [*argv, "--stop-after-step", "5", "--throughput-baseline", "100.5", "--dollars-per-hour", "2.19"]
    )

    assert code == 0
    assert seen["cfg"].stage == "pretrain"
    assert seen["stop_after_step"] == 5
    assert seen["options"].throughput_baseline == pytest.approx(100.5)
    assert seen["options"].dollars_per_hour == pytest.approx(2.19)
    assert seen["paths"] == TrainPaths(Path("d"), tmp_path / "c", Path("v"), None)


def test_main_sends_the_json_log_to_train_log_jsonl_in_the_run_folder(tmp_path, monkeypatch):
    configured: dict[str, Any] = {}

    def fake_configure(**kwargs: Any) -> dict[str, Any]:
        configured.update(kwargs)
        return {}

    def fake_train(*_args: Any, **_kwargs: Any) -> Any:
        return train_module.TrainState(2, 1.0, "h", "d", "r")

    monkeypatch.setattr(train_module, "train", fake_train)
    monkeypatch.setattr(train_module, "configure", fake_configure)

    train_module.main(["pretrain", "--data", "d", "--checkpoints", str(tmp_path / "c"), "--validation", "v"])

    assert (configured["fmt"], configured["level"]) == ("json", "INFO")
    assert configured["log_file"] == str(tmp_path / "c" / "train.log.jsonl")


def test_require_cuda_refuses_to_train_on_the_cpu(inputs, tmp_path, wandb_runs, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(CheckFailed, match="CUDA"):
        train(CFG, MODEL, _paths(inputs, tmp_path), options=dataclasses.replace(OPTIONS, require_cuda=True))

    assert wandb_runs == []  # refused before any run was started


def test_main_passes_require_cuda_through(tmp_path, monkeypatch):
    seen: dict[str, Any] = {}

    def fake_train(cfg: TrainConfig, model_cfg: ModelConfig, paths: TrainPaths, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return train_module.TrainState(2, 1.0, "h", "d", "r")

    monkeypatch.setattr(train_module, "train", fake_train)
    monkeypatch.setattr(train_module, "configure", lambda **_: {})
    argv = ["pretrain", "--data", "d", "--checkpoints", str(tmp_path / "c"), "--validation", "v"]

    train_module.main(argv)
    assert seen["options"].require_cuda is False
    train_module.main([*argv, "--require-cuda"])
    assert seen["options"].require_cuda is True


def test_main_exits_3_when_the_loss_is_not_finite(tmp_path, monkeypatch):
    def fake_train(*args: Any, **kwargs: Any) -> Any:
        raise FloatingPointError("loss is not finite at step 9: nan")

    monkeypatch.setattr(train_module, "train", fake_train)
    monkeypatch.setattr(train_module, "configure", lambda **_: {})

    code = train_module.main(["pretrain", "--data", "d", "--checkpoints", str(tmp_path / "c"), "--validation", "v"])

    assert code == 3


def test_main_gives_validation_and_sampling_the_design_interval_unless_told_otherwise(tmp_path, monkeypatch):
    seen: list[RunOptions] = []

    def fake_train(cfg: TrainConfig, model_cfg: ModelConfig, paths: TrainPaths, **kwargs: Any) -> Any:
        seen.append(kwargs["options"])
        return train_module.TrainState(2, 1.0, "h", "d", "r")

    monkeypatch.setattr(train_module, "train", fake_train)
    monkeypatch.setattr(train_module, "configure", lambda **_: {})
    argv = ["pretrain", "--data", "d", "--checkpoints", str(tmp_path / "c"), "--validation", "v"]

    train_module.main(argv)
    train_module.main([*argv, "--validate-every", "100", "--sample-every", "50"])

    assert [(o.validate_every, o.sample_every) for o in seen] == [(500, 500), (100, 50)]


@pytest.mark.parametrize("flag", ["--validate-every", "--sample-every"])
@pytest.mark.parametrize("value", ["0", "-5"])
def test_main_refuses_an_interval_below_one(tmp_path, monkeypatch, flag, value):
    monkeypatch.setattr(train_module, "configure", lambda **_: {})
    argv = ["pretrain", "--data", "d", "--checkpoints", str(tmp_path / "c"), "--validation", "v", flag, value]

    with pytest.raises(SystemExit) as stopped:
        train_module.main(argv)

    assert stopped.value.code == 2


def test_main_sizes_an_sft_run_to_one_pass_over_the_data(tmp_path, monkeypatch):
    big = tmp_path / "big"
    rng = np.random.default_rng(0)
    documents = [rng.integers(2, VOCAB, size=20_000).tolist() for _ in range(55)]  # 1.1M tokens: 537 windows of 2,048
    _build_store(big, SFT, documents, [[True] * 20_000 for _ in documents])
    steps_asked: list[int] = []

    def recording_sft_config(steps: int) -> TrainConfig:
        steps_asked.append(steps)
        return SFT_CFG

    monkeypatch.setattr(train_module, "sft_config", recording_sft_config)
    monkeypatch.setattr(train_module, "train", lambda *_args, **_kwargs: train_module.TrainState(0, 1.0, "h", "d", "r"))
    monkeypatch.setattr(train_module, "configure", lambda **_: {})

    code = train_module.main(
        ["sft", "--data", str(big), "--checkpoints", str(tmp_path / "c"), "--validation", "v", "--init", "w"]
    )

    assert code == 0
    assert steps_asked == [2]  # 537 windows // 256 rows per step


# --- boundaries ------------------------------------------------------------------------------------------------


def _store_with_filler(directory: Path, filler: int) -> TokenStore:
    """Ten documents of nine tokens, so 100 tokens with their end tokens, and ``filler`` extra end tokens inside."""
    documents = [[5] * 9 for _ in range(10)]
    for index in range(filler):
        documents[index][0] = END
    _build_store(directory, PRETRAIN, documents)
    return TokenStore(directory, verify_hashes=True)


def test_a_real_token_share_of_exactly_99_percent_is_accepted(tmp_path):
    store = _store_with_filler(tmp_path / "s", 1)

    assert _check_store(store, CFG, MODEL) is None
    assert store.manifest.n_end_tokens - store.manifest.n_documents == 1


def test_a_real_token_share_just_under_99_percent_is_rejected(tmp_path):
    with pytest.raises(ValueError, match=r"real-token share is 0\.9800"):
        _check_store(_store_with_filler(tmp_path / "s", 2), CFG, MODEL)


def test_stopping_after_the_first_step_is_allowed(inputs, tmp_path, wandb_runs):
    state = train(CFG, MODEL, _paths(inputs, tmp_path), stop_after_step=1, options=OPTIONS)

    assert state.step == 1
    assert _pointer(tmp_path / "run", "latest")["step"] == 1


def test_a_checkpoint_before_any_validation_is_not_marked_best(inputs, tmp_path, wandb_runs):
    train(CFG, MODEL, _paths(inputs, tmp_path), stop_after_step=2, options=OPTIONS)

    assert (tmp_path / "run" / "latest.json").exists()
    assert not (tmp_path / "run" / "best.json").exists()


def test_a_tied_validation_loss_keeps_the_earlier_best_checkpoint(inputs, tmp_path, wandb_runs, monkeypatch):
    monkeypatch.setattr(train_module, "packed_loss", lambda *_args, **_kwargs: 1.0)
    options = dataclasses.replace(OPTIONS, checkpoint_every=3)

    train(CFG, MODEL, _paths(inputs, tmp_path), options=options)

    assert _pointer(tmp_path / "run", "best")["step"] == 3
    assert _pointer(tmp_path / "run", "latest")["step"] == 6


@pytest.mark.parametrize(
    ("ids", "expected"),
    [
        ([[5, 1, 1, 1, 6, 1]], 4 / 6),  # two end tokens that follow an end token are filler
        ([[1, 5, 6, 7], [1, 1, 1, 1]], 1 - 3 / 8),
        ([[5, 6, 7, 8]], 1.0),
    ],
)
def test_real_token_share_counts_end_tokens_that_follow_an_end_token_as_filler(ids, expected):
    assert _real_token_share(torch.tensor(ids), END) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("tokens_per_s", "low"), [(69.99, True), (70.0, False), (70.01, False), (0.0, True), (1000.0, False)]
)
def test_throughput_is_low_below_seventy_percent_of_the_baseline(tokens_per_s, low):
    assert _throughput_is_low(tokens_per_s, 100.0) is low


@pytest.mark.parametrize(
    ("was_low", "low", "event"),
    [(False, True, "low"), (True, True, None), (True, False, "recovered"), (False, False, None)],
)
def test_a_throughput_alert_fires_only_when_the_state_changes(was_low, low, event):
    assert _throughput_event(was_low, low) == event


def test_throughput_is_judged_only_after_the_first_steps_of_each_start(inputs, tmp_path, wandb_runs):
    paths = _paths(inputs, tmp_path)
    options = dataclasses.replace(OPTIONS, throughput_baseline=1e12)
    train(CFG, MODEL, paths, stop_after_step=2, options=options)

    train(CFG, MODEL, paths, options=options)

    first, second = wandb_runs[0][1].logged, wandb_runs[1][1].logged
    assert [m["step"] for m in first if "alert/low_throughput" in m] == []
    assert [m["step"] for m in second if "alert/low_throughput" in m] == [6]  # resumed at 2: steps 3, 4, 5 are warm-up


def test_a_low_throughput_warning_is_given_once_while_it_stays_low(inputs, tmp_path, wandb_runs, caplog):
    options = dataclasses.replace(OPTIONS, throughput_baseline=1e12)

    with caplog.at_level(logging.WARNING):
        train(CFG, MODEL, _paths(inputs, tmp_path), options=options)

    assert sum("below 70%" in r.getMessage() for r in caplog.records) == 1


# --- review fixes: alerts, pre-clip norms, spend across resumes, forced best saves, exits -----------------------


def test_low_throughput_sends_one_alert_however_many_steps_stay_low(inputs, tmp_path, wandb_runs):
    options = dataclasses.replace(OPTIONS, throughput_baseline=1e12)

    train(CFG, MODEL, _paths(inputs, tmp_path), options=options)

    alerts = wandb_runs[0][1].alerts
    assert [title for title, _ in alerts] == ["Throughput below 70% of the baseline"]


def test_an_attention_logit_past_1000_sets_the_metric_and_sends_one_alert(inputs, tmp_path, wandb_runs, monkeypatch):
    monkeypatch.setattr(
        train_module, "block_health", lambda _model, _probe: {"health/block_00/max_attention_logit": 1500.0}
    )

    train(CFG, MODEL, _paths(inputs, tmp_path), options=OPTIONS)

    run = wandb_runs[0][1]
    assert [m["alert/attention_logit"] for m in run.logged if "alert/attention_logit" in m] == pytest.approx([1.0, 1.0])
    assert [title for title, _ in run.alerts] == ["Attention logit past 1000"]


def test_a_healthy_attention_logit_logs_a_zero_and_sends_no_alert(inputs, tmp_path, wandb_runs):
    train(CFG, MODEL, _paths(inputs, tmp_path), options=OPTIONS)

    run = wandb_runs[0][1]
    assert [m["alert/attention_logit"] for m in run.logged if "alert/attention_logit" in m] == pytest.approx([0.0, 0.0])
    assert run.alerts == []


def test_a_non_finite_stop_sends_an_alert_before_the_error_propagates(inputs, tmp_path, wandb_runs, monkeypatch):
    _hook_training_step(monkeypatch, 2, before=_poison)

    with pytest.raises(FloatingPointError):
        train(CFG, MODEL, _paths(inputs, tmp_path), options=OPTIONS)

    run = wandb_runs[0][1]
    assert [title for title, _ in run.alerts] == ["Training stopped: non-finite value"]
    assert run.finished == [1]


def test_a_failing_alert_does_not_stop_training(inputs, tmp_path, wandb_runs, monkeypatch):
    def refuse(self: FakeRun, title: str, text: str, level: str | None = None) -> None:
        raise wandb.errors.CommError("down")

    monkeypatch.setattr(FakeRun, "alert", refuse)

    state = train(CFG, MODEL, _paths(inputs, tmp_path), options=dataclasses.replace(OPTIONS, throughput_baseline=1e12))

    assert state.step == 6


def test_block_grad_norms_are_pre_clip_and_combine_to_the_logged_grad_norm(inputs, tmp_path, wandb_runs, monkeypatch):
    seen: list[float] = []
    real = train_module.gradient_health

    def checking(model: Transformer, before: Any, **kwargs: Any) -> dict[str, float]:
        health = real(model, before, **kwargs)
        scale = kwargs["grad_scale"]
        outside = [p.grad for name, p in model.named_parameters() if not name.startswith("blocks.")]
        outside_sq = sum(float(g.double().pow(2).sum()) for g in outside if g is not None) / scale**2
        blocks_sq = sum(v**2 for k, v in health.items() if k.endswith("/grad_norm"))
        seen.extend([(blocks_sq + outside_sq) ** 0.5, scale])
        return health

    monkeypatch.setattr(train_module, "gradient_health", checking)
    clipped = dataclasses.replace(CFG, grad_clip_norm=1e-3)

    train(clipped, MODEL, _paths(inputs, tmp_path), options=OPTIONS)

    logged = {int(m["step"]): m["train/grad_norm"] for m in wandb_runs[0][1].logged if "train/grad_norm" in m}
    combined_3, scale_3, combined_6, scale_6 = seen
    assert scale_3 < 1.0
    assert combined_3 == pytest.approx(logged[3], rel=1e-4)
    assert combined_6 == pytest.approx(logged[6], rel=1e-4)
    assert scale_6 == pytest.approx(1e-3 / (logged[6] + 1e-6), rel=1e-4)


def test_an_unclipped_step_reports_block_norms_unscaled(inputs, tmp_path, wandb_runs, monkeypatch):
    scales: list[float] = []
    real = train_module.gradient_health

    def recording(model: Transformer, before: Any, **kwargs: Any) -> dict[str, float]:
        scales.append(kwargs["grad_scale"])
        return real(model, before, **kwargs)

    monkeypatch.setattr(train_module, "gradient_health", recording)
    loose = dataclasses.replace(CFG, grad_clip_norm=1e9)

    train(loose, MODEL, _paths(inputs, tmp_path), options=OPTIONS)

    assert scales == pytest.approx([1.0, 1.0])


class _CountingClock:
    """perf_counter that moves one second per call, so wall time is the number of calls."""

    def __init__(self) -> None:
        self.now = 0.0

    def perf_counter(self) -> float:
        self.now += 1.0
        return self.now


def test_spend_continues_across_a_resume(inputs, tmp_path, wandb_runs, monkeypatch):
    monkeypatch.setattr(train_module, "time", _CountingClock())
    paths = _paths(inputs, tmp_path)
    options = dataclasses.replace(OPTIONS, dollars_per_hour=3600.0)  # one dollar per second

    first = train(CFG, MODEL, paths, stop_after_step=3, options=options)
    train(CFG, MODEL, paths, options=options)

    spent_before = [m["train/spend_usd"] for m in wandb_runs[0][1].logged if "train/spend_usd" in m]
    spent_after = [m["train/spend_usd"] for m in wandb_runs[1][1].logged if "train/spend_usd" in m]
    assert first.wall_seconds > spent_before[-1]  # saved after the last logged step
    assert spent_after[0] > first.wall_seconds
    assert spent_after == sorted(spent_after)


def test_an_improvement_between_checkpoints_still_gets_a_best_checkpoint(inputs, tmp_path, wandb_runs, monkeypatch):
    losses = iter([1.0, 2.0])  # step 3 improves, step 6 is worse
    monkeypatch.setattr(train_module, "packed_loss", lambda *_args, **_kwargs: next(losses))
    options = dataclasses.replace(OPTIONS, checkpoint_every=100)

    train(CFG, MODEL, _paths(inputs, tmp_path), options=options)

    assert _pointer(tmp_path / "run", "best")["step"] == 3
    assert _pointer(tmp_path / "run", "latest")["step"] == 6


def test_a_failing_loader_close_does_not_hide_the_error_that_stopped_the_run(
    inputs, tmp_path, wandb_runs, monkeypatch, caplog
):
    _hook_training_step(monkeypatch, 2, before=_poison)
    _make_close_fail(monkeypatch)

    with caplog.at_level(logging.ERROR), pytest.raises(FloatingPointError, match="not finite"):
        train(CFG, MODEL, _paths(inputs, tmp_path), options=OPTIONS)

    assert any("could not close the loader" in r.getMessage() for r in caplog.records)


def test_a_failing_loader_close_on_the_normal_path_is_raised(inputs, tmp_path, wandb_runs, monkeypatch):
    _make_close_fail(monkeypatch)

    with pytest.raises(CheckFailed, match="thread stuck"):
        train(CFG, MODEL, _paths(inputs, tmp_path), options=OPTIONS)


def test_a_non_finite_stop_writes_one_traceback_to_the_log(inputs, tmp_path, wandb_runs, monkeypatch, caplog):
    _hook_training_step(monkeypatch, 2, before=_poison)
    monkeypatch.setattr(train_module, "configure", lambda **_: {})
    monkeypatch.setattr(train_module, "_config_for", lambda *_: CFG)
    monkeypatch.setattr(train_module, "MODEL_479M", MODEL)
    monkeypatch.setattr(train_module, "RunOptions", lambda **kwargs: dataclasses.replace(OPTIONS, **kwargs))
    paths = _paths(inputs, tmp_path)

    with caplog.at_level(logging.ERROR):
        code = train_module.main(
            [
                "pretrain",
                "--data",
                str(paths.data),
                "--checkpoints",
                str(paths.checkpoints),
                "--validation",
                str(paths.validation),
            ]
        )

    assert code == 3
    with_traceback = [r for r in caplog.records if r.exc_info and r.name == "packedlm.train"]
    assert len(with_traceback) == 1
