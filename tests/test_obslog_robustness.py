"""Logging must not break, mislabel or lose the program it is watching.

Each test here reproduces a fault found in the December 2026 audit.
"""

from __future__ import annotations

import argparse
import collections
import collections.abc
import dataclasses
import json
import logging
import logging.config
import os
import subprocess
import sys
from pathlib import Path

import pytest

from packedlm.obslog.context import ContextFilter, bind_log_context, log_context
from packedlm.obslog.json_formatter import JSONFormatter
from packedlm.obslog.redact import (
    REDACTED,
    RedactingFilter,
    is_secret_name,
    redact_mapping,
    redact_text,
)
from packedlm.obslog.setup import DEFAULT_LIBRARY_LEVELS, build_config

SRC = Path(__file__).resolve().parents[1] / "src"
needs_queue = pytest.mark.skipif(sys.version_info < (3, 12), reason="queue auto-wiring is 3.12+")
needs_fork = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")


def make_record(msg: str = "hello", args: tuple = (), **extra) -> logging.LogRecord:
    record = logging.LogRecord("t", logging.INFO, __file__, 1, msg, args, None)
    record.__dict__.update(extra)
    return record


def run_program(body: str, **env: str) -> list[dict]:
    """Run `body` in a fresh interpreter and return the JSON records it printed."""
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-W", "ignore", "-c", body],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(SRC), "PATH": "", **env},
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]


def messages(body: str) -> list[str]:
    return [record["message"] for record in run_program(body)]


# --- the redactor never raises into the caller ------------------------------

Point = collections.namedtuple("Point", "x y")


def test_redacting_a_namedtuple_keeps_its_type_and_values():
    record = make_record(pos=Point(1, {"password": "fake"}))
    RedactingFilter().filter(record)
    assert record.__dict__["pos"] == Point(1, {"password": REDACTED})
    assert isinstance(record.__dict__["pos"], Point)


def test_redacting_a_self_referencing_dict_does_not_raise():
    loop: dict = {"password": "fake"}
    loop["self"] = loop
    record = make_record(payload=loop)
    assert RedactingFilter().filter(record) is True
    assert record.__dict__["payload"]["password"] == REDACTED


class Unprintable:
    def __str__(self) -> str:
        raise RuntimeError("no string for you")


@pytest.mark.parametrize(("msg", "args"), [("%s %s", (1,)), ("%s", (Unprintable(),))])
def test_message_scan_leaves_a_broken_log_call_to_the_handler(msg, args):
    """logging reports a bad format call on stderr; the filter must not raise first."""
    assert RedactingFilter(scan_message=True).filter(make_record(msg, args)) is True


# --- what counts as a secret -------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "password",
        "db_password",
        "DB_PASS",
        "pwd",
        "client_secret",
        "secrets",
        "api_keys",
        "openai_key",
        "access_token",
        "access_tokens",
        "refresh_token",
        "id_token",
        "hf_token",
        "apiKey",
        "private_key",
        "auth",
        "token",
    ],
)
def test_credential_names_are_secret(name):
    assert is_secret_name(name)


@pytest.mark.parametrize(
    "name",
    [
        "max_tokens",
        "tokenizer",
        "token_budget",
        "next_token",
        "next_token_id",
        "pad_token",
        "eos_token_id",
        "pass_rate",
        "pass_at_1",
        "num_passes",
        "auth_method",
        "author",
        "key",
        "sort_key",
        "num_key_value_heads",
        "foreign_key",
    ],
)
def test_ml_and_schema_names_are_not_secret(name):
    assert not is_secret_name(name)


@pytest.mark.parametrize(
    "text",
    [
        "DB_PASSWORD=fakefakefake",
        "client_secret=fakefakefake",
        "access_token: fakefakefake",
        "refresh_token=fakefakefake",
        "pwd=fakefakefake",
        'body {"password": "fakefakefake"}',
        "body {'api_key': 'fakefakefake'}",
        'password="fakefakefake with spaces"',
        "postgres://app:fakefakefake@db.example/prod",
        "Authorization: Basic ZmFrZWZha2VmYWtl",
        "Bearer fakefakefake123",
    ],
)
def test_message_scan_removes_the_secret_value(text):
    record = make_record(text)
    RedactingFilter(scan_message=True).filter(record)
    out = record.getMessage()
    assert "fakefakefake" not in out
    assert "with spaces" not in out
    assert "ZmFrZ" not in out
    assert REDACTED in out


@pytest.mark.parametrize(
    "text",
    [
        "max_tokens=2048 pass_rate=0.98",
        "Bearer authentication failed",
        "GET https://example.com/a:b/c?user=ana",
    ],
)
def test_message_scan_leaves_harmless_text_alone(text):
    record = make_record(text)
    RedactingFilter(scan_message=True).filter(record)
    assert record.getMessage() == text


def test_redact_mapping_reaches_nested_values():
    config = {"lr": 0.1, "db": {"password": "fake"}, "opt": [{"token": "fake", "beta": 0.9}]}
    assert redact_mapping(config) == {
        "lr": pytest.approx(0.1),
        "db": {"password": REDACTED},
        "opt": [{"token": REDACTED, "beta": pytest.approx(0.9)}],
    }
    assert config["db"]["password"] == "fake", "the caller's dict must not change"  # noqa: S105


# --- JSON output is always valid JSON ---------------------------------------


def strict_loads(line: str) -> dict:
    def refuse(token: str) -> None:
        raise AssertionError(f"{token} is not JSON")

    return json.loads(line, parse_constant=refuse)


def test_non_finite_floats_stay_readable_by_strict_parsers():
    out = strict_loads(JSONFormatter().format(make_record(loss=float("nan"), m={"a": [float("inf")]})))
    assert out["loss"] == "nan"
    assert out["m"] == {"a": ["inf"]}


def test_one_bad_field_does_not_cost_the_record():
    loop: dict = {}
    loop["self"] = loop
    record = make_record(loop=loop, pair={(1, 2): "v"}, bad=Unprintable(), ok=7)
    out = strict_loads(JSONFormatter().format(record))
    assert out["message"] == "hello"
    assert out["ok"] == 7
    assert out["pair"] == {"(1, 2)": "v"}
    assert "Unprintable" in out["bad"]


def nested(levels: int, leaf: object) -> dict:
    for _ in range(levels):
        leaf = {"a": leaf}
    return leaf  # type: ignore[return-value]


@pytest.mark.parametrize(
    "walk",
    [
        pytest.param(lambda value: json.dumps(redact_mapping(value), default=str), id="redact"),
        pytest.param(lambda value: JSONFormatter().format(make_record(v=value, nan=float("nan"))), id="format"),
    ],
)
def test_cycles_and_extreme_nesting_are_marked_where_they_start(walk):
    loop: dict = {"ok": 1}
    loop["again"] = loop
    assert '"again": "<circular reference>"' in walk(loop)
    assert '"deep"' in walk(nested(15, "deep"))
    out = walk(nested(5000, "deep"))
    assert '"<nested too deeply>"' in out
    assert '"deep"' not in out


def test_the_same_object_twice_is_not_a_cycle():
    shared = {"x": 1}
    assert redact_mapping({"a": shared, "b": shared}) == {"a": shared, "b": shared}


def test_extra_keys_apply_at_every_depth_and_in_text():
    record = make_record("member_id=12345678", (), member_id=1, body=[{"Member_ID": 2}])
    RedactingFilter(extra_keys=("member_id",), scan_message=True).filter(record)
    assert record.__dict__["member_id"] == REDACTED
    assert record.__dict__["body"] == [{"Member_ID": REDACTED}]
    assert "12345678" not in record.getMessage()


def test_message_scan_is_off_unless_asked_for():
    record = make_record("password=fakefakefake")
    RedactingFilter().filter(record)
    assert record.getMessage() == "password=fakefakefake"


def test_message_scan_keeps_the_text_around_the_secret():
    record = make_record('a=1 password="fake one", token=fake; b=2')
    RedactingFilter(scan_message=True).filter(record)
    assert record.getMessage() == f'a=1 password="{REDACTED}", token={REDACTED}; b=2'


def test_json_formatter_renders_a_prepared_traceback_and_the_stack():
    record = make_record()
    record.exc_text, record.stack_info = "Traceback: x", "Stack: y"
    out = json.loads(JSONFormatter().format(record))
    assert out["exception"] == {"traceback": "Traceback: x"}
    assert out["stack_info"] == "Stack: y"
    record.exc_text, record.exc_info = None, (None, None, None)
    assert "exception" not in json.loads(JSONFormatter().format(record))


def test_context_filter_defaults_never_replace_a_value():
    filled, empty = make_record(request_id="r1"), make_record()
    context_filter = ContextFilter(defaults={"request_id": "-"})
    context_filter.filter(filled)
    context_filter.filter(empty)
    assert (filled.__dict__["request_id"], empty.__dict__["request_id"]) == ("r1", "-")


# --- context fields cannot overwrite the record ------------------------------


@pytest.mark.parametrize("field", ["name", "msg", "args", "levelname", "message"])
def test_context_refuses_names_that_logging_uses(field):
    with pytest.raises(KeyError, match=field):
        bind_log_context(**{field: "x"})
    with pytest.raises(KeyError, match=field), log_context(**{field: "x"}):
        pass


# --- levels -------------------------------------------------------------------

SETUP = (
    "import logging\n"
    "from packedlm.obslog.setup import configure\n"
    "configure(level='INFO', fmt='json')\n"
    "log = logging.getLogger('app')\n"
)


def test_a_logger_can_be_turned_up_to_debug_at_runtime():
    got = messages(
        SETUP
        + (
            "log.debug('before')\n"
            "logging.getLogger('app.db').setLevel('DEBUG')\n"
            "logging.getLogger('app.db').debug('from db')\n"
            "logging.getLogger('app.web').debug('from web')\n"
        )
    )
    assert got == ["from db"]


def test_suppressed_debug_stops_at_the_logger():
    got = run_program(SETUP + "log.warning('%s', log.isEnabledFor(logging.DEBUG))\n")
    assert got[0]["message"] == "False"


def test_file_still_gets_debug_while_the_console_does_not(tmp_path):
    path = tmp_path / "app.log"
    body = SETUP.replace("fmt='json'", f"fmt='json', log_file={str(path)!r}")
    assert messages(body + "log.debug('detail')\nlog.info('event')\n") == ["event"]
    in_file = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["message"] for r in in_file if r["logger"] == "app"] == ["detail", "event"]


def test_library_levels_add_to_the_defaults():
    loggers = build_config(library_levels={"boto3": "ERROR", "mylib": "ERROR"})["loggers"]
    assert loggers["boto3"]["level"] == "ERROR"
    assert loggers["mylib"]["level"] == "ERROR"
    assert set(DEFAULT_LIBRARY_LEVELS) <= set(loggers)


def test_library_default_never_lets_through_more_than_the_chosen_level():
    """wandb defaults to INFO; asking for ERROR must not print its INFO lines."""
    loggers = build_config(level="ERROR")["loggers"]
    assert {spec["level"] for spec in loggers.values()} == {"ERROR"}


def test_environment_variables_fill_in_the_settings(tmp_path):
    path = tmp_path / "env.log"
    body = (
        "import logging\nfrom packedlm.obslog.setup import configure\nconfigure()\n"
        "logging.getLogger('app').info('no')\nlogging.getLogger('app').warning('yes')\n"
    )
    got = run_program(
        body,
        LOG_LEVEL="warning",
        LOG_FORMAT="json",
        LOG_QUEUE="0",
        LOG_FILE=str(path),
        SERVICE_NAME="s",
        SERVICE_VERSION="v",
        ENVIRONMENT="e",
    )
    assert [(r["message"], r["service"], r["version"], r["env"]) for r in got] == [("yes", "s", "v", "e")]
    assert path.read_text().count("\n") == 2, "the file keeps DEBUG and up"


def test_an_unknown_format_or_level_is_refused(monkeypatch):
    from packedlm.obslog.setup import configure

    monkeypatch.setenv("LOG_FORMAT", "xml")
    with pytest.raises(ValueError, match="xml"):
        configure(force=True)
    with pytest.raises(ValueError, match="LOUD"):
        build_config(level="LOUD")


@pytest.mark.parametrize(
    ("error", "expected"), [("RuntimeError", ["RuntimeError"]), ("KeyboardInterrupt", [])], ids=["crash", "ctrl-c"]
)
def test_uncaught_exceptions_are_logged_but_ctrl_c_is_not(error, expected):
    body = SETUP + "from packedlm.obslog.setup import install_excepthook\ninstall_excepthook()\nraise {}('boom')\n"
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", body.format(error)],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(SRC), "PATH": ""},
        timeout=60,
        check=False,
    )
    records = [json.loads(line) for line in proc.stdout.splitlines()]
    assert [r["exception"]["type"] for r in records if r["level"] == "CRITICAL"] == expected


def test_manual_queue_setup_sends_records_to_the_given_handler():
    got = messages(
        "import logging, sys\n"
        "from packedlm.obslog.setup import configure_queue_manually\n"
        "from packedlm.obslog.json_formatter import JSONFormatter\n"
        "sink = logging.StreamHandler(sys.stdout)\n"
        "sink.setFormatter(JSONFormatter())\n"
        "logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))\n"
        "configure_queue_manually([sink], level=logging.INFO)\n"
        "logging.getLogger('app').debug('no')\nlogging.getLogger('app').info('yes')\n"
    )
    assert got == ["yes"]


# --- processes and shutdown ---------------------------------------------------


@needs_queue
@needs_fork
def test_a_forked_child_logs_after_the_parent_has_logged():
    got = messages(
        SETUP
        + (
            "import os\n"
            "log.info('parent before')\n"
            "pid = os.fork()\n"
            "if pid == 0:\n"
            "    log.info('child')\n"
            "    raise SystemExit(0)\n"
            "os.waitpid(pid, 0)\n"
            "log.info('parent after')\n"
        )
    )
    assert sorted(got) == ["child", "parent after", "parent before"]


@needs_queue
@needs_fork
def test_a_multiprocessing_child_does_not_lose_its_last_records():
    got = messages(
        SETUP
        + (
            "import multiprocessing as mp\n"
            "def work():\n"
            "    for i in range(200):\n"
            "        log.info('child %d', i)\n"
            "log.info('parent')\n"
            "p = mp.get_context('fork').Process(target=work)\n"
            "p.start(); p.join()\n"
        )
    )
    assert got.count("child 199") == 1
    assert len(got) == 201


@needs_queue
def test_records_logged_during_shutdown_are_printed():
    got = messages(
        "import atexit, logging\n"
        "atexit.register(lambda: logging.getLogger('app').warning('late'))\n" + SETUP + "log.info('early')\n"
    )
    assert got == ["early", "late"]


@needs_queue
def test_reconfiguring_stops_the_previous_listener_thread():
    got = run_program(
        SETUP
        + (
            "import threading\n"
            "for _ in range(5):\n"
            "    configure(level='INFO', fmt='json', force=True)\n"
            "log.info('%d', threading.active_count())\n"
        )
    )
    assert got[-1]["message"] == "2"


# --- findings of the second review ------------------------------------------


@dataclasses.dataclass
class Connection:
    host: str = "db"
    password: str = "fake"  # noqa: S105


class LazyMapping(collections.abc.Mapping):
    """A mapping that is not a dict, as OmegaConf's DictConfig is."""

    def __init__(self, data: dict) -> None:
        self.data = data

    def __getitem__(self, key):
        return self.data[key]

    def __iter__(self):
        return iter(self.data)

    def __len__(self) -> int:
        return len(self.data)


CONFIG_OBJECTS = [
    Connection(),
    argparse.Namespace(host="db", password="fake"),  # noqa: S106
    LazyMapping({"host": "db", "password": "fake"}),
]


@pytest.mark.parametrize("value", CONFIG_OBJECTS, ids=lambda v: type(v).__name__)
def test_config_objects_are_searched_like_dicts(value):
    found: list[str] = []
    assert redact_mapping({"db": [value]}, found) == {"db": [{"host": "db", "password": REDACTED}]}
    assert found == ["db.0.password"]


@pytest.mark.parametrize("value", CONFIG_OBJECTS, ids=lambda v: type(v).__name__)
def test_config_objects_in_extra_are_searched(value):
    record = make_record(db=value)
    RedactingFilter().filter(record)
    assert record.__dict__["db"] == {"host": "db", "password": REDACTED}


def test_an_object_without_secrets_is_logged_as_it_is():
    point = dataclasses.make_dataclass("Pt", ["x"])(1)
    record = make_record("%s", (point,), where=point)
    RedactingFilter().filter(record)
    assert record.getMessage() == "Pt(x=1)"
    assert record.__dict__["where"] is point


def test_a_dataclass_exception_still_has_its_traceback():
    @dataclasses.dataclass
    class LoginError(Exception):
        password: str

    record = make_record()
    record.exc_info = (LoginError, LoginError("fake"), None)
    RedactingFilter().filter(record)
    assert isinstance(record.exc_info[1], LoginError)
    assert record.exc_info[1].args == ("fake",)


class _PartialMapping(LazyMapping):
    def __getitem__(self, key):
        if key == "data_dir":
            raise RuntimeError("missing mandatory value")
        return super().__getitem__(key)


def test_an_entry_that_cannot_be_read_costs_only_itself():
    config = {"cfg": _PartialMapping({"lr": 0.1, "data_dir": "???", "password": "fake"})}
    assert redact_mapping(config) == {
        "cfg": {"lr": pytest.approx(0.1), "data_dir": "<could not be read>", "password": REDACTED}
    }


def test_a_sequence_that_is_not_a_list_is_searched():
    assert redact_mapping({"dbs": collections.UserList([{"password": "fake"}])}) == {"dbs": [{"password": REDACTED}]}


@needs_queue
@needs_fork
def test_a_child_forked_while_another_thread_held_the_lock_can_log():
    got = messages(
        SETUP
        + (
            "import os, signal, packedlm.obslog.setup as setup\n"
            "with setup._listener_lock:\n"
            "    pid = os.fork()\n"
            "    if pid == 0:\n"
            "        signal.alarm(10)\n"
            "        log.info('child')\n"
            "        raise SystemExit(0)\n"
            "    os.waitpid(pid, 0)\n"
        )
    )
    assert got == ["child"]


@pytest.mark.parametrize(
    "text",
    [
        "Authorization: Token fake9",
        "Authorization: ApiKey fake9",
        'Authorization: Digest username="u", response="fake9"',
        "authorization: bearer fakefakefake",
        r'{"password": "ab\"fake9"}',
        "password=ab&fake9",
        "auth_tokens=['a', 'fake9']",
        "api_keys: [a, fake9]",
        "Cookie: a=b; sid=fake9",
        'password="fake9 cut off',
        "credentials: {'a': 'fake9'}",
    ],
)
def test_message_scan_removes_the_whole_value(text):
    assert "fake" not in redact_text(text)


def test_message_scan_keeps_the_next_query_parameter_and_the_next_line():
    assert redact_text("GET /x?token=fake&page=2") == f"GET /x?token={REDACTED}&page=2"
    assert (
        redact_text("Authorization: Token fake\nAccept: text/html") == f"Authorization: {REDACTED}\nAccept: text/html"
    )


@pytest.mark.parametrize(
    "name", ["token_accuracy", "image_token_index", "stop_token", "per_token_loss", "token_embedding", "class_token"]
)
def test_more_ml_names_are_not_secret(name):
    assert not is_secret_name(name)


@pytest.mark.parametrize("name", ["hf_tokens", "github_tokens", "passphrase", "ssh_passphrases"])
def test_more_credential_names_are_secret(name):
    assert is_secret_name(name)


class BrokenStr(ValueError):
    def __str__(self) -> str:
        raise RuntimeError("no string for you")


def test_an_exception_that_cannot_be_printed_still_leaves_a_record():
    record = make_record("failed")
    record.exc_info = (BrokenStr, BrokenStr(), None)
    out = strict_loads(JSONFormatter().format(record))
    assert out["message"] == "failed"
    assert out["exception"]["type"] == "BrokenStr"


def test_a_huge_integer_does_not_cost_the_record():
    out = strict_loads(JSONFormatter().format(make_record(big=10**5000, small=1)))
    assert out["small"] == 1
    assert "bits" in out["big"]


def test_a_library_level_the_caller_asked_for_is_kept():
    levels = build_config(level="INFO", library_levels={"httpx": "DEBUG"})["loggers"]
    assert levels["httpx"] == {"level": "DEBUG"}


def test_an_unknown_library_level_is_refused():
    with pytest.raises(ValueError, match="LOUD"):
        build_config(library_levels={"httpx": "LOUD"})


def test_an_explicit_extra_wins_over_the_context():
    record = make_record(request_id="explicit")
    with log_context(request_id="ambient", user="u"):
        ContextFilter().filter(record)
    assert (record.__dict__["request_id"], record.__dict__["user"]) == ("explicit", "u")


@needs_queue
@needs_fork
@pytest.mark.parametrize("method", ["fork", "spawn", "forkserver"])
def test_a_child_of_a_program_that_configures_on_import_keeps_its_records(tmp_path, method):
    """Python 3.12's forkserver children leave through os._exit and clear earlier exit hooks."""
    program = tmp_path / "program.py"
    program.write_text(
        SETUP
        + (
            "import multiprocessing as mp\n"
            "def work():\n"
            "    for i in range(200):\n"
            "        log.info('child %d', i)\n"
            "if __name__ == '__main__':\n"
            f"    p = mp.get_context('{method}').Process(target=work)\n"
            "    p.start(); p.join()\n"
        )
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, str(program)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env={"PYTHONPATH": str(SRC), "PATH": ""},
    )
    assert proc.stdout.count("child ") == 200, proc.stderr
