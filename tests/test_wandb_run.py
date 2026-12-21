"""The W&B wrapper: what reaches W&B, and how each run ends.

A stand-in run records the calls, so these tests can tell a failed run from a
finished one. The tests in test_obslog.py use the real library offline.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from packedlm.obslog import wandb_run
from packedlm.obslog.context import get_log_context, log_context
from packedlm.obslog.redact import REDACTED

wandb = pytest.importorskip("wandb")


class FakeRun:
    id, name, url = "run-1", "fake", None

    def __init__(self) -> None:
        self.finished: list[int | None] = []
        self.metrics: list[tuple[str, dict[str, Any]]] = []
        self.artifacts: list[tuple[Any, list[str] | None]] = []
        self.finish_error: Exception | None = None
        self.artifact_error: Exception | None = None

    def define_metric(self, name: str, **kwargs: Any) -> None:
        if kwargs.get("summary") == "best":
            raise ValueError("unknown summary")
        self.metrics.append((name, kwargs))

    def finish(self, exit_code: int | None = None) -> None:
        self.finished.append(exit_code)
        if self.finish_error is not None:
            raise self.finish_error

    def log_artifact(self, artifact: Any, aliases: list[str] | None = None) -> Any:
        if self.artifact_error is not None:
            raise self.artifact_error
        self.artifacts.append((artifact, aliases))
        return artifact


@pytest.fixture()
def init_calls(monkeypatch):
    """Replace wandb.init; each call is recorded and returns `run`."""
    calls: list[dict[str, Any]] = []
    run = FakeRun()

    def fake_init(**kwargs: Any) -> FakeRun:
        calls.append(kwargs)
        return run

    monkeypatch.setattr(wandb, "init", fake_init)
    return calls, run


def start(**kwargs: Any):
    return wandb_run.start_run(**{"project": "p", "config": {}, "mode": "offline", **kwargs})


def test_normal_exit_finishes_the_run_once(init_calls):
    _, run = init_calls
    with start():
        assert run.finished == []
    assert run.finished == [None]


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_an_exception_marks_the_run_failed(init_calls, error):
    _, run = init_calls
    with pytest.raises(error), start():
        raise error("stop")
    assert run.finished == [1]


def test_a_failure_while_setting_up_metrics_closes_the_run(init_calls):
    _, run = init_calls
    with pytest.raises(ValueError, match="unknown summary"), start(summary_goals={"acc": "best"}):
        pytest.fail("the block must not run")
    assert run.finished == [1]


def test_secrets_in_the_config_never_reach_wandb(init_calls, caplog):
    calls, _ = init_calls
    config = {"lr": 0.1, "openai_key": "fake", "db": {"password": "fake"}}
    with caplog.at_level(logging.WARNING), start(config=config):
        pass
    assert calls[0]["config"] == {"lr": pytest.approx(0.1), "openai_key": REDACTED, "db": {"password": REDACTED}}
    assert "openai_key" in caplog.text
    assert "db.password" in caplog.text
    assert "fake" not in caplog.text


def test_a_config_without_secrets_is_passed_through_silently(init_calls, caplog):
    calls, _ = init_calls
    with caplog.at_level(logging.WARNING), start(config={"max_tokens": 5, "tokenizer": "gpt2"}):
        pass
    assert calls[0]["config"] == {"max_tokens": 5, "tokenizer": "gpt2"}
    assert caplog.text == ""


def test_run_id_is_in_the_log_context_only_while_the_run_is_open(init_calls):
    with log_context(job="nightly"):
        with start():
            assert get_log_context() == {"job": "nightly", "wandb_run_id": "run-1"}
        assert get_log_context() == {"job": "nightly"}


def test_arguments_are_forwarded_to_wandb(init_calls):
    calls, run = init_calls
    settings = object()
    with start(
        run_id="r7",
        resume="allow",
        tags=["a"],
        group="g",
        job_type="train",
        entity="team",
        name="n",
        dir="d",
        settings=settings,
        step_metrics={"val/loss": "epoch"},
        summary_goals={"acc": "max"},
    ):
        pass
    sent = calls[0]
    assert (sent["project"], sent["id"], sent["resume"], sent["tags"]) == ("p", "r7", "allow", ["a"])
    assert (sent["group"], sent["job_type"], sent["entity"]) == ("g", "train", "team")
    assert (sent["name"], sent["dir"], sent["mode"]) == ("n", "d", "offline")
    assert sent["settings"] is settings
    assert run.metrics == [("val/loss", {"step_metric": "epoch"}), ("acc", {"summary": "max"})]


def _init_failing_online(modes: list[str], error: Exception):
    """A stand-in for wandb.init that raises `error` online and returns a fake run in any other mode."""

    def fake_init(**kwargs: Any) -> FakeRun:
        modes.append(kwargs["mode"])
        if kwargs["mode"] == "online":
            raise error
        return FakeRun()

    return fake_init


def _set_or_unset(monkeypatch: pytest.MonkeyPatch, name: str, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)


def test_a_bad_key_is_raised_even_if_offline_would_work(monkeypatch):
    """The second call would succeed, so only the re-raise can make this pass."""
    monkeypatch.setattr(wandb_run, "resolve_mode", lambda _requested=None: "online")
    modes: list[str] = []
    monkeypatch.setattr(wandb, "init", _init_failing_online(modes, wandb.errors.AuthenticationError("invalid API key")))
    with pytest.raises(wandb.errors.AuthenticationError), start(mode=None):
        pass
    assert modes == ["online"]


def test_an_explicit_online_request_does_not_fall_back(monkeypatch):
    modes: list[str] = []

    def fake_init(**kwargs: Any) -> FakeRun:
        modes.append(kwargs["mode"])
        raise wandb.errors.CommError("unreachable")

    monkeypatch.setattr(wandb, "init", fake_init)
    with pytest.raises(wandb.errors.CommError), start(mode="online"):
        pass
    assert modes == ["online"]


def test_log_checkpoint_sends_the_file_metadata_and_aliases(tmp_path):
    checkpoint = tmp_path / "model.bin"
    checkpoint.write_bytes(b"weights")
    run = FakeRun()
    wandb_run.log_checkpoint(run, checkpoint, name="m", metadata={"epoch": 3}, aliases=["best"])
    artifact, aliases = run.artifacts[0]
    assert aliases == ["best"]
    assert dict(artifact.metadata) == {"epoch": 3}
    assert (artifact.name, artifact.type) == ("m", "model")
    assert list(artifact.manifest.entries) == ["model.bin"]


@pytest.mark.parametrize("error", [wandb.errors.CommError("upload failed"), OSError("disk full")], ids=["wandb", "os"])
def test_a_failed_artifact_upload_warns_and_does_not_raise(tmp_path, caplog, error):
    checkpoint = tmp_path / "model.bin"
    checkpoint.write_bytes(b"weights")
    run = FakeRun()
    run.artifact_error = error

    with caplog.at_level(logging.WARNING):
        logged = wandb_run.log_checkpoint(run, checkpoint)

    assert logged is None
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert warnings[0].exc_info is not None
    assert warnings[0].exc_info[1] is error


def test_a_programming_error_during_an_artifact_upload_is_raised(tmp_path):
    checkpoint = tmp_path / "model.bin"
    checkpoint.write_bytes(b"weights")
    run = FakeRun()
    run.artifact_error = TypeError("aliases must be a list")

    with pytest.raises(TypeError, match="aliases must be a list"):
        wandb_run.log_checkpoint(run, checkpoint)


@pytest.mark.parametrize("error", [wandb.errors.CommError("finish failed"), OSError("disk full")], ids=["wandb", "os"])
def test_a_failing_finish_after_success_warns_and_does_not_raise(init_calls, caplog, error):
    _, run = init_calls
    run.finish_error = error

    with caplog.at_level(logging.WARNING), start():
        pass

    assert run.finished == [None]
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert warnings[0].exc_info is not None
    assert warnings[0].exc_info[1] is error


def test_a_failing_finish_on_the_error_path_leaves_the_training_exception_in_charge(init_calls, caplog):
    _, run = init_calls
    run.finish_error = wandb.errors.CommError("finish failed")

    with (
        caplog.at_level(logging.WARNING),
        pytest.raises(FloatingPointError, match="loss is nan at step 41"),
        start(),
    ):
        raise FloatingPointError("loss is nan at step 41")

    assert run.finished == [1]
    assert "finish failed" in caplog.text or "CommError" in caplog.text


def test_a_programming_error_in_finish_is_raised(init_calls):
    _, run = init_calls
    run.finish_error = TypeError("exit_code must be an int")

    with pytest.raises(TypeError, match="exit_code must be an int"), start():
        pass


def test_log_checkpoint_accepts_a_directory(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"a")
    (tmp_path / "b.bin").write_bytes(b"b")
    run = FakeRun()
    wandb_run.log_checkpoint(run, tmp_path)
    assert sorted(run.artifacts[0][0].manifest.entries) == ["a.bin", "b.bin"]


def test_offline_is_announced_only_when_nobody_asked_for_it(init_calls, monkeypatch, caplog):
    monkeypatch.setattr(wandb_run, "resolve_mode", lambda requested=None: requested or "offline")
    with start(mode="offline"):
        pass
    assert "running offline" not in caplog.text
    with start(mode=None):
        pass
    assert "no W&B credentials found" in caplog.text


@pytest.mark.parametrize(
    ("env_key", "saved_key", "expected"),
    [
        ("k", None, "online"),
        (None, "k", "online"),
        (None, None, "offline"),
    ],
)
def test_old_wandb_without_the_prompt_argument(monkeypatch, env_key, saved_key, expected):
    """wandb < 0.30: login(prompt=...) is a TypeError, so ask the api object."""

    def old_login(**kwargs: Any) -> bool:
        raise TypeError("unexpected keyword argument 'prompt'")

    monkeypatch.delenv("WANDB_MODE", raising=False)
    _set_or_unset(monkeypatch, "WANDB_API_KEY", env_key)
    monkeypatch.setattr(wandb, "login", old_login)
    monkeypatch.setattr(wandb, "api", type("Api", (), {"api_key": saved_key}))
    assert wandb_run.resolve_mode() == expected


def test_the_credential_check_never_prompts_or_calls_the_server(monkeypatch):
    seen: dict[str, Any] = {}
    monkeypatch.delenv("WANDB_MODE", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setattr(wandb, "login", lambda **kwargs: seen.update(kwargs) or True)
    wandb_run.resolve_mode()
    assert seen == {"prompt": False, "verify": False}


@pytest.mark.parametrize("settings", [wandb.Settings(mode="shared"), {"mode": "shared"}], ids=["Settings", "dict"])
def test_a_mode_in_settings_is_used(init_calls, settings):
    calls, _ = init_calls
    with start(mode=None, settings=settings):
        pass
    assert calls[0]["mode"] == "shared"


def test_an_explicit_mode_wins_over_settings(init_calls):
    calls, _ = init_calls
    with start(mode="disabled", settings=wandb.Settings(mode="shared")):
        pass
    assert calls[0]["mode"] == "disabled"


@pytest.mark.parametrize(("env_mode", "warned"), [("offline", False), (None, True)])
def test_missing_credentials_are_blamed_only_when_they_are_missing(init_calls, monkeypatch, caplog, env_mode, warned):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setattr(wandb_run, "_has_credentials", lambda: False)
    _set_or_unset(monkeypatch, "WANDB_MODE", env_mode)
    with caplog.at_level(logging.WARNING), start(mode=None, settings=wandb.Settings()):
        pass
    assert ("no W&B credentials found" in caplog.text) is warned
