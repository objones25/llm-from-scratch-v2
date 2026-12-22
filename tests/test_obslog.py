"""Tests for the obslog plumbing and the audit gate.

    pip install pytest
    uv run pytest tests/test_obslog.py

The W&B tests run in offline mode and need no account. They are skipped if
wandb is not installed.
"""

from __future__ import annotations

import json
import logging
import logging.config
import logging.handlers
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from packedlm.obslog.context import ContextFilter, log_context, new_request_id
from packedlm.obslog.json_formatter import JSONFormatter
from packedlm.obslog.redact import REDACTED, RedactingFilter
from packedlm.obslog.setup import build_config, configure

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
AUDIT = ROOT / "scripts" / "audit_observability.py"


@pytest.fixture(autouse=True)
def _fresh_wandb_setup():
    """wandb.init reads the environment into a process-wide setup object the first time it runs and reuses it, so
    a test's WANDB_MODE=offline is ignored after an earlier test in the same worker ran init without it."""
    wandb.teardown()
    yield
    wandb.teardown()


@pytest.fixture(autouse=True)
def _reset_logging():
    """Each test gets a clean root logger; logging is global state."""
    root = logging.getLogger()  # obs: allow LOG003 -- the fixture resets root on purpose
    saved = list(root.handlers), root.level
    for handler in list(root.handlers):
        root.removeHandler(handler)
    yield
    for handler in list(root.handlers):
        root.removeHandler(handler)
    for handler in saved[0]:
        root.addHandler(handler)
    root.setLevel(saved[1])


class _ExtraRecord(logging.LogRecord):
    """LogRecord whose `extra=` fields the checker may read as attributes."""

    if TYPE_CHECKING:

        def __getattr__(self, name: str) -> Any: ...


def make_record(**extra) -> _ExtraRecord:
    record = _ExtraRecord(
        name="t",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="order %s received",
        args=(1001,),
        exc_info=None,
    )
    for key, value in extra.items():
        setattr(record, key, value)
    return record


# --- JSON formatter -------------------------------------------------------


def test_json_formatter_emits_one_object_per_record():
    out = json.loads(JSONFormatter().format(make_record()))
    assert out["message"] == "order 1001 received"
    assert out["level"] == "INFO"
    assert out["timestamp"].endswith("+00:00")


def test_extra_fields_are_promoted_to_top_level():
    out = json.loads(JSONFormatter().format(make_record(order_id=1001, tier="gold")))
    assert out["order_id"] == 1001
    assert out["tier"] == "gold"


def test_static_fields_appear_on_every_record():
    fmt = JSONFormatter(static={"service": "checkout", "env": "prod"})
    out = json.loads(fmt.format(make_record()))
    assert out["service"] == "checkout"
    assert out["env"] == "prod"


def test_exception_is_structured_not_a_blob():
    try:
        raise ValueError("payment declined")
    except ValueError:  # obs: allow LOG007 -- capturing exc_info is the point
        record = make_record()
        record.exc_info = sys.exc_info()
    out = json.loads(JSONFormatter().format(record))
    assert out["exception"]["type"] == "ValueError"
    assert out["exception"]["message"] == "payment declined"
    assert "Traceback" in out["exception"]["traceback"]
    # The traceback must not be glued onto the message.
    assert "Traceback" not in out["message"]


def test_unserializable_value_does_not_kill_the_record():
    out = json.loads(JSONFormatter().format(make_record(path=Path("/tmp/x"))))  # noqa: S108
    assert out["path"] == "/tmp/x"  # noqa: S108


# --- context --------------------------------------------------------------


def test_context_filter_attaches_ambient_fields():
    record = make_record()
    with log_context(request_id="abc123"):
        ContextFilter().filter(record)
    assert record.request_id == "abc123"


def test_context_is_isolated_per_thread():
    """Two concurrent requests must not see each other's ids."""
    seen: dict[str, str] = {}

    def handle(name: str) -> None:
        with log_context(request_id=name):
            record = make_record()
            ContextFilter().filter(record)
            seen[name] = record.request_id

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(handle, ["r1", "r2", "r3", "r4"]))
    assert seen == {"r1": "r1", "r2": "r2", "r3": "r3", "r4": "r4"}


def test_context_resets_on_block_exit():
    record = make_record()
    with log_context(request_id="inner"):
        pass
    ContextFilter().filter(record)
    assert not hasattr(record, "request_id")


def test_new_request_id_is_unique():
    assert len({new_request_id() for _ in range(500)}) == 500


# --- redaction ------------------------------------------------------------


def test_secret_named_field_is_redacted():
    record = make_record(api_key="sk-live-1234567890", user="ana")
    RedactingFilter().filter(record)
    assert record.api_key == REDACTED
    assert record.user == "ana"


def test_nested_dict_secrets_are_redacted():
    record = make_record(payload={"user": "ana", "password": "hunter2"})
    RedactingFilter().filter(record)
    assert record.payload == {"user": "ana", "password": REDACTED}


def test_ml_config_names_are_not_mistaken_for_secrets():
    """Substring matching used to redact max_tokens, tokenizer, author, passes."""
    benign = dict(max_tokens=512, tokenizer="gpt2", tokens_per_sec=1e4, author="ana", num_passes=2, pad_token_id=0)
    record = make_record(**benign, hf_token="hf_x", apiKey="k", db_password="p")  # noqa: S106
    RedactingFilter().filter(record)
    for key, value in benign.items():
        assert getattr(record, key) == value, key
    assert record.hf_token == record.apiKey == record.db_password == REDACTED


def test_message_scanning_is_opt_in():
    record = make_record()
    record.msg, record.args = "using Bearer abcdef1234567890", ()
    RedactingFilter(scan_message=True).filter(record)
    assert REDACTED in record.getMessage()


# --- setup / dictConfig ---------------------------------------------------


def test_all_handlers_live_on_root():
    config = build_config()
    assert config["root"]["handlers"]
    assert all("handlers" not in spec for spec in config["loggers"].values())


def test_disable_existing_loggers_is_off():
    assert build_config()["disable_existing_loggers"] is False


def test_console_goes_to_stdout_not_stderr():
    assert build_config()["handlers"]["stdout"]["stream"] == "ext://sys.stdout"


def test_configure_is_idempotent():
    first = configure(level="INFO", force=True)
    second = configure(level="DEBUG")
    assert first
    assert second == {}
    assert len(logging.getLogger().handlers) == 1  # obs: allow LOG003


@pytest.mark.skipif(sys.version_info < (3, 12), reason="queue auto-wiring is 3.12+")
def test_build_config_works_without_configure():
    """Django's LOGGING = build_config(...) and gunicorn's logconfig_dict call
    dictConfig themselves and never reach configure(). The queue listener must
    still start, or every record sits in the queue and nothing is printed."""
    code = (
        "import logging, logging.config\n"
        "from packedlm.obslog.setup import build_config\n"
        "logging.config.dictConfig(build_config(level='INFO'))\n"
        "logging.getLogger('app').warning('visible')\n"
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(SRC), "PATH": ""},
        timeout=60,
    )
    assert "visible" in proc.stdout, proc.stderr


@pytest.mark.skipif(sys.version_info < (3, 12), reason="queue auto-wiring is 3.12+")
def test_queue_handler_preserves_exc_info_and_context(capsys):
    """The whole point of the custom QueueHandler: structured output survives."""
    configure(level="INFO", fmt="json", use_queue=True, force=True)
    logger = logging.getLogger("queue-test")
    with log_context(request_id="ctx-1"):
        try:
            raise RuntimeError("kaboom")
        except RuntimeError:
            logger.exception("failed while charging")
    handler = logging.getHandlerByName("queue")
    assert isinstance(handler, logging.handlers.QueueHandler)
    assert handler.listener is not None
    handler.listener.stop()  # flush before reading

    line = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("{")][-1]
    out = json.loads(line)
    assert out["request_id"] == "ctx-1"
    assert out["exception"]["type"] == "RuntimeError"
    assert "Traceback" not in out["message"]


def test_stock_queue_handler_would_lose_the_structure(capsys):
    """Documents why ContextQueueHandler exists -- this is the failure mode."""
    import logging.handlers
    import queue as queue_mod

    q: queue_mod.Queue = queue_mod.Queue(-1)
    sink = logging.StreamHandler(sys.stdout)
    sink.setFormatter(JSONFormatter())
    listener = logging.handlers.QueueListener(q, sink)
    listener.start()
    logger = logging.getLogger("stock-queue")
    logger.propagate = False
    logger.addHandler(logging.handlers.QueueHandler(q))
    try:
        raise RuntimeError("kaboom")
    except RuntimeError:
        logger.exception("failed")
    listener.stop()

    out = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert "exception" not in out  # exc_info was cleared
    assert "Traceback" in out["message"]  # ...and flattened into the message


# --- audit gate -----------------------------------------------------------


def run_audit(*targets: Path) -> tuple[int, str]:
    proc = subprocess.run(  # noqa: S603
        [sys.executable, str(AUDIT), *map(str, targets)],
        capture_output=True,
        text=True,
    )
    return proc.returncode, proc.stdout


def audit_codes(tmp_path: Path, source: str) -> list[str]:
    target = tmp_path / "mod.py"
    target.write_text(source)
    _, out = run_audit(target)
    return [line.split(": ")[1].split(" ")[0] for line in out.splitlines() if ": " in line]


def test_audit_accepts_several_paths(tmp_path):
    """The documented pre-commit hook passes every staged file at once."""
    a, b = tmp_path / "a.py", tmp_path / "b.py"
    a.write_text("import logging\nlogging.getLogger(__name__).info('a')\n")
    b.write_text("import logging\nlogging.info('b')\n")
    code, out = run_audit(a, b)
    assert code == 1
    assert "b.py" in out
    assert "LOG002" in out


def test_audit_does_not_flag_ml_names_as_secrets(tmp_path):
    codes = audit_codes(
        tmp_path,
        (
            "import logging\nlogger = logging.getLogger(__name__)\n"
            "def f(tokens_per_sec, tokenizer, classname, hf_token):\n"
            "    logger.info('%s %s %s', tokens_per_sec, tokenizer, classname)\n"
            "    logger.info('%s', hf_token)\n"
        ),
    )
    assert codes == ["LOG008"]  # only the hf_token line


@pytest.mark.parametrize(
    ("source", "code"),
    [
        # explicit True is the same failure as leaving the key out
        (
            "import logging.config\ndef f():\n    logging.config.dictConfig("
            "{'version': 1, 'disable_existing_loggers': True})\n",
            "LOG010",
        ),
        # the first positional argument of wandb.init is entity, not project
        ("import wandb\nwith wandb.init('my-team', config={}) as run:\n    pass\n", "WB001"),
        # writing through the global run's summary
        ("import wandb\nwith wandb.init(project='p', config={}) as run:\n    wandb.summary['best'] = 1\n", "WB004"),
        ("import wandb\nwith wandb.init(project='p', config={}) as run:\n    wandb.run.log({'x': 1})\n", "WB004"),
    ],
)
def test_audit_catches_previously_missed_violations(tmp_path, source, code):
    assert code in audit_codes(tmp_path, source)


def test_audit_recognizes_chained_getlogger_calls(tmp_path):
    codes = audit_codes(
        tmp_path,
        ("import logging\ntry:\n    pass\nexcept ValueError:\n    logging.getLogger(__name__).exception('failed')\n"),
    )
    assert "LOG007" not in codes


def test_audit_accepts_optional_import_fallback(tmp_path):
    codes = audit_codes(tmp_path, ("try:\n    import torch\nexcept ImportError:\n    torch = None\n"))
    assert "LOG007" not in codes


def test_audit_is_clean_on_the_obslog_package():
    code, out = run_audit(ROOT / "src" / "packedlm" / "obslog")
    assert code == 0, out


# --- W&B (offline) --------------------------------------------------------

wandb = pytest.importorskip("wandb")


@pytest.fixture()
def offline_env(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    monkeypatch.setenv("WANDB_SILENT", "true")
    return tmp_path


def test_start_run_finishes_the_run(offline_env):
    from packedlm.obslog.wandb_run import start_run

    with start_run(project="test", config={"lr": 0.1}, dir=str(offline_env)) as run:
        run.log({"loss": 1.0})
        run_id = run.id
    assert wandb.run is None, "the run was left open"
    assert run_id


def test_failure_inside_the_block_marks_the_run_failed(offline_env):
    from packedlm.obslog.wandb_run import start_run

    with pytest.raises(FloatingPointError), start_run(project="test", config={}, dir=str(offline_env)) as run:  # noqa: PT012
        run.log({"loss": float("nan")})
        raise FloatingPointError("diverged")
    assert wandb.run is None


def test_config_keys_are_immutable_without_allow_val_change(offline_env):
    from packedlm.obslog.wandb_run import start_run

    with start_run(project="test", config={"lr": 0.1}, dir=str(offline_env)) as run:
        with pytest.raises(wandb.sdk.lib.config_util.ConfigError, match="Attempted to change value"):
            run.config["lr"] = 0.2
        run.config.update({"lr": 0.2}, allow_val_change=True)
        assert run.config["lr"] == pytest.approx(0.2)


def test_summary_goal_changes_the_shape_of_the_summary_value(offline_env):
    """define_metric(summary="min") makes summary[name] a sub-dict, not a float."""
    from packedlm.obslog.wandb_run import start_run

    with start_run(
        project="test",
        config={},
        dir=str(offline_env),
        summary_goals={"val/loss": "min"},
    ) as run:
        run.log({"val/loss": 0.5})
        run.log({"val/loss": 0.2})
        run.log({"val/loss": 0.9})
        assert dict(run.summary["val/loss"]) == {"min": pytest.approx(0.2)}


def test_out_of_order_steps_are_dropped(offline_env):
    """Why WB006 exists: logging backwards loses data with no exception."""
    from packedlm.obslog.wandb_run import start_run

    with start_run(project="test", config={}, dir=str(offline_env)) as run:
        run.log({"loss": 1.0}, step=0)  # obs: allow WB006
        run.log({"loss": 0.5}, step=5)  # obs: allow WB006
        assert run.step == 5

        run.log({"loss": 99.0}, step=1)  # obs: allow WB006 -- discarded, no exception
        assert run.step == 5, "a backwards step must not rewind the run"

        # A step commits when the next one starts, so this flushes step 5.
        run.log({"loss": 0.25}, step=6)  # obs: allow WB006
        assert run.summary["loss"] == pytest.approx(0.5), "the step-1 write should have vanished"


def test_redact_config_strips_credentials():
    from packedlm.obslog.wandb_run import redact_config

    out = redact_config({"lr": 0.1, "hf_token": "hf_abcdefg", "api_key": "sk-x"})
    assert out["lr"] == pytest.approx(0.1)
    assert out["hf_token"] == REDACTED
    assert out["api_key"] == REDACTED


def test_resolve_mode_falls_back_to_offline(monkeypatch):
    from packedlm.obslog import wandb_run

    monkeypatch.delenv("WANDB_MODE", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setattr(wandb, "login", lambda **_kw: False)
    assert wandb_run.resolve_mode() == "offline"
    assert wandb_run.resolve_mode("disabled") == "disabled"


def test_resolve_mode_asks_wandb_about_credentials(monkeypatch):
    """wandb 0.31 logs in against api.forge.coreweave.com, so a netrc grep for
    api.wandb.ai misses a fresh login and silently runs offline."""
    from packedlm.obslog import wandb_run

    monkeypatch.delenv("WANDB_MODE", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setattr(wandb, "login", lambda **kw: True)  # noqa: ARG005
    assert wandb_run.resolve_mode() == "online"


def test_start_run_does_not_hide_a_bad_key(offline_env, monkeypatch):
    """AuthenticationError subclasses CommError; a revoked key must raise,
    not silently degrade to offline as an unreachable server does."""
    from packedlm.obslog import wandb_run

    monkeypatch.delenv("WANDB_MODE", raising=False)
    monkeypatch.setattr(wandb_run, "resolve_mode", lambda _requested=None: "online")

    def fake_init(**kwargs):
        raise wandb.errors.AuthenticationError("invalid API key")

    monkeypatch.setattr(wandb, "init", fake_init)
    with (
        pytest.raises(wandb.errors.AuthenticationError),
        wandb_run.start_run(project="t", config={}, dir=str(offline_env)),
    ):
        pass


def test_caught_exception_without_context_manager_leaves_run_open(offline_env):
    """Why WB003 exists: an uncaught crash is marked failed by wandb's own
    excepthook, but an exception caught further up never reaches it."""
    run = wandb.init(project="t", config={}, dir=str(offline_env))  # obs: allow WB003
    try:
        raise RuntimeError("step failed")
    except RuntimeError:
        logging.getLogger("t").exception("handled upstream")
    assert wandb.run is run, "still open: it will be recorded as finished, exit 0"
    run.finish(exit_code=1)


# --- W&B unreachable or failing midway (no network, no background process) -----


@pytest.fixture()
def disabled_init(monkeypatch, tmp_path):
    """Replace wandb.init with a recorder that fails online like the installed wandb does, and otherwise returns
    a real run in disabled mode, which writes nothing and starts no process."""
    modes: list[str] = []
    real_init = wandb.init

    def fake_init(**kwargs):
        modes.append(kwargs["mode"])
        if kwargs["mode"] == "online":
            raise wandb.errors.CommError("failed to reach the W&B server before init_timeout")
        return real_init(**{**kwargs, "mode": "disabled", "dir": str(tmp_path)})

    monkeypatch.setattr(wandb, "init", fake_init)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    return modes


def test_unreachable_wandb_falls_back_to_offline_and_warns(disabled_init, monkeypatch, caplog):
    from packedlm.obslog import wandb_run
    from packedlm.obslog.wandb_run import start_run

    # With credentials resolve_mode chooses online. It is faked because the real check (wandb.login) stores the key
    # in wandb's process-wide state, which would leak into later tests.
    monkeypatch.setattr(wandb_run, "resolve_mode", lambda _requested=None: "online")
    reached_the_caller = []

    with caplog.at_level(logging.WARNING), start_run(project="t", config={}) as run:
        reached_the_caller.append(run.id)

    assert disabled_init == ["online", "offline"]
    assert reached_the_caller
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "unreachable; running offline" in warnings[0].getMessage()


def test_missing_credentials_start_offline_with_one_warning(disabled_init, monkeypatch, caplog):
    from packedlm.obslog import wandb_run
    from packedlm.obslog.wandb_run import start_run

    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    # The real check (wandb.login) reads process-wide state that earlier tests may have set, so fake its answer.
    monkeypatch.setattr(wandb_run, "_has_credentials", lambda: False)

    with caplog.at_level(logging.WARNING), start_run(project="t", config={}):
        pass

    assert disabled_init == ["offline"]
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "no W&B credentials" in warnings[0].getMessage()


class _FlakyRun:
    """A run whose log() fails with the given exceptions in turn, then works."""

    def __init__(self, failures: list[BaseException]) -> None:
        self._failures = failures
        self.delivered: list[dict[str, float]] = []

    def log(self, data: dict[str, float]) -> None:
        if self._failures:
            raise self._failures.pop(0)
        self.delivered.append(data)


def test_wandb_failure_midway_does_not_stop_the_caller(caplog):
    from packedlm.obslog.wandb_run import MetricSink

    run = _FlakyRun(
        [
            wandb.errors.CommError("reset"),
            wandb.errors.CommError("reset"),
            OSError("disk full"),
            wandb.errors.UsageError("Run (r1) is finished. The call to `log` will be ignored."),
        ]
    )
    sink = MetricSink(run)

    with caplog.at_level(logging.WARNING):
        for step in range(6):
            sink.log({"loss": float(step)})

    assert run.delivered == [
        {"loss": pytest.approx(4.0)},
        {"loss": pytest.approx(5.0)},
    ]  # the run goes on once W&B recovers
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 3  # one per kind: CommError once (not twice), OSError, UsageError
    assert "CommError" in warnings[0]
    assert "OSError" in warnings[1]
    assert "UsageError" in warnings[2]


def test_a_second_different_failure_of_the_same_type_is_still_reported(caplog):
    from packedlm.obslog.wandb_run import MetricSink

    first, second = "Run (r1) is finished", "Run (r2) is finished"
    run = _FlakyRun([wandb.errors.UsageError(first), wandb.errors.UsageError(first), wandb.errors.UsageError(second)])
    sink = MetricSink(run)

    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            sink.log({"loss": 1.0})

    messages = [r.exc_info[1].args[0] for r in caplog.records if r.levelno >= logging.WARNING and r.exc_info]
    assert messages == [first, second]


def test_a_bug_in_the_caller_is_not_hidden_by_the_metric_sink():
    from packedlm.obslog.wandb_run import MetricSink

    sink = MetricSink(_FlakyRun([TypeError("keys must be strings")]))

    with pytest.raises(TypeError, match="keys must be strings"):
        sink.log({"loss": 1.0})


class _AlertRun:
    def __init__(self, failures: list[BaseException]) -> None:
        self._failures = failures
        self.alerts: list[tuple[str, str, str]] = []

    def alert(self, title: str, text: str, level: str) -> None:
        if self._failures:
            raise self._failures.pop(0)
        self.alerts.append((title, text, level))


def test_an_alert_is_sent_with_its_level_and_a_wandb_failure_does_not_stop_the_caller(caplog):
    from packedlm.obslog.wandb_run import MetricSink

    run = _AlertRun([wandb.errors.CommError("reset"), OSError("disk full")])
    sink = MetricSink(run)

    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            sink.alert("low throughput", "step 9", level="WARN")

    assert run.alerts == [("low throughput", "step 9", "WARN")]
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 2
    assert "CommError" in warnings[0]
    assert "OSError" in warnings[1]


def test_a_bug_in_an_alert_call_is_not_hidden():
    from packedlm.obslog.wandb_run import MetricSink

    with pytest.raises(TypeError, match="bad level"):
        MetricSink(_AlertRun([TypeError("bad level")])).alert("t", "x", level="WARN")
