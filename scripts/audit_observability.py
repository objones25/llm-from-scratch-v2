#!/usr/bin/env python3
"""Static audit of logging and W&B instrumentation against the observability-expert gates.

Pure stdlib (ast + pathlib). Nothing is imported from the code under audit, so it
is safe to run on any repo and fast enough for a pre-commit hook.

Usage:
    python audit_observability.py src/
    python audit_observability.py a.py b.py c.py        # several paths (pre-commit)
    python audit_observability.py src/ --entrypoint src/main.py --entrypoint src/cli.py
    python audit_observability.py src/ --ignore LOG004,WB002
    python audit_observability.py src/ --format json
    python audit_observability.py --list-codes

Exit code is 0 when every file was read and nothing was found, 1 if there is any
finding, and 2 if a path does not exist or there was no Python file to read.

Folders that hold generated or installed code (build, dist, node_modules, virtual
environments...) are skipped below the path you give, not above it.

It reads one file at a time and does not follow values between functions, so it
misses what that would take: a secret renamed on the way to a log call, a config
dict built in another module, a message built on the line before.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import io
import json
import os
import re
import sys
import tokenize
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

LOG_METHODS = frozenset(
    {"debug", "info", "warning", "error", "critical", "exception", "log", "warn"}
)
# Secret-looking names are matched word by word (snake_case, camelCase, dotted),
# not by substring: a substring match flags `tokens_per_sec`, `tokenizer`,
# `max_tokens` and `classname`, which are ordinary ML names. This is a copy of the
# lists in assets/obslog/redact.py, because the script imports nothing; a test
# fails when the two differ.
SECRET_WORDS = frozenset(
    {
        "password", "passwords", "passwd", "pass", "pwd", "secret", "secrets",
        "token", "apikey", "apikeys", "credential", "credentials",
        "authorization", "auth", "cookie", "ssn", "sessionid", "bearer",
        "passphrase", "passphrases",
    }
)
SECRET_BIGRAMS = frozenset(
    {
        ("api", "key"), ("access", "key"), ("private", "key"), ("secret", "key"),
        ("api", "keys"), ("access", "keys"), ("private", "keys"),
        ("access", "tokens"), ("refresh", "tokens"), ("auth", "tokens"),
        ("api", "tokens"), ("hf", "tokens"), ("github", "tokens"), ("bearer", "tokens"),
        ("session", "id"), ("card", "number"),
        # `key` alone is usually a dict or sort key, so it needs an owner.
        ("openai", "key"), ("anthropic", "key"), ("wandb", "key"), ("hf", "key"),
        ("stripe", "key"), ("encryption", "key"), ("signing", "key"), ("ssh", "key"),
    }
)
# Words that make the word before or after them harmless: `pad_token` and
# `token_budget` are a vocabulary entry and a count, not credentials.
_HARMLESS_BEFORE = {
    "token": frozenset(
        {
            "pad", "eos", "bos", "unk", "sep", "cls", "mask", "next", "special",
            "stop", "class", "image", "audio", "video", "per",
        }
    ),
    "pass": frozenset({"forward", "backward", "first", "second"}),
}
_HARMLESS_AFTER = {
    "token": frozenset(
        {
            "id", "ids", "count", "len", "type", "budget", "limit", "index", "accuracy",
            "loss", "embedding", "embeddings", "logits", "logprob", "logprobs",
        }
    ),
    "auth": frozenset({"method", "type", "mode", "enabled", "required"}),
}
WORD_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")

# High-confidence credential shapes, used only for literal strings. The lookahead
# for a digit keeps "Bearer authentication failed" and "sk-learn-pipeline" out.
SECRET_VALUE_RE = re.compile(
    r"(?i)(\bbearer\s+(?=\S*\d)[\w.~+/=\-]{8,}|\bsk-(?=\S*\d)[A-Za-z0-9._\-]{8,}"
    r"|\bAKIA[0-9A-Z]{12,}|\bgh[opsur]_[A-Za-z0-9]{20,}|\bhf_[A-Za-z0-9]{20,})"
)

CODES: dict[str, str] = {
    "LOG001": "Eager message building (f-string, .format(), % or + concat) inside a log call",
    "LOG002": "Module-level logging.info/debug/... -- that is the root logger",
    "LOG003": "logging.getLogger() with no name returns the root logger",
    "LOG004": "print() used for diagnostics instead of a logger",
    "LOG005": "Logging configured at import time / outside an entry point",
    "LOG006": "Exception handled and logged without a traceback (use .exception or exc_info=True)",
    "LOG007": "Exception swallowed with no log record and no re-raise",
    "LOG008": "Secret-looking value passed to a log or W&B call",
    "LOG009": "logger.warn() is deprecated; use logger.warning()",
    "LOG010": "dictConfig without disable_existing_loggers: False (absent or True)",
    "LOG011": "Logging the exception's str() instead of its traceback",
    "WB001": "wandb.init() without project=",
    "WB002": "wandb.init() without config=",
    "WB003": "wandb.init() with no finish() and not used as a context manager",
    "WB004": "Module-level wandb.log/summary/run.* instead of the run object",
    "WB005": "W&B credential hardcoded in source",
    "WB006": "run.log(..., step=...) -- out-of-order steps are dropped; use define_metric",
}

# Not rules: the file could not be checked, so the run must not pass.
FILE_CODES: dict[str, str] = {
    "SYNTAX": "The file does not parse with the Python running this script",
    "UNREAD": "The file could not be read, decoded or walked",
}

DEFAULT_ENTRYPOINT_GLOBS = (
    "*/main.py",
    "main.py",
    "*/__main__.py",
    "__main__.py",
    "*/cli.py",
    "cli.py",
    "*/app.py",
    "app.py",
    "*/manage.py",
    "manage.py",
    "*/train.py",
    "train.py",
    "*/conftest.py",
    "conftest.py",
    "*/settings.py",
    "settings.py",
    "*/logging_setup.py",
    "*/setup.py",
    "*/log_config.py",
    "*/logging_config.py",
)

SKIP_DIR_PARTS = frozenset(
    {
        ".git",
        "node_modules",
        "__pycache__",
        ".tox",
        ".mypy_cache",
        ".pytest_cache",
        "build",
        "dist",
        "site-packages",
    }
)


@dataclass(frozen=True)
class Finding:
    code: str
    path: str
    line: int
    col: int
    message: str
    end_line: int = 0

    def render(self) -> str:
        return f"{self.path}:{self.line}:{self.col}: {self.code} {self.message}"


_HIDES_ARGUMENT = frozenset({"len", "bool", "type", "isinstance"})
_IS_THE_VALUE = frozenset({"value", "text", "data", "raw"})  # secret.value is the secret


def attr_chain(node: ast.AST) -> str:
    """Dotted source text of an attribute/name chain, e.g. 'logging.config.dictConfig'."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    elif isinstance(node, ast.Call):
        parts.append("()")
    return ".".join(reversed(parts))


def looks_secret(name: str) -> bool:
    words = [w.lower() for w in WORD_RE.findall(name)]
    for prev, word, nxt in zip(["", *words], words, [*words[1:], ""]):
        if (word, nxt) in SECRET_BIGRAMS:
            return True
        if word not in SECRET_WORDS:
            continue
        if prev in _HARMLESS_BEFORE.get(word, ()) or nxt in _HARMLESS_AFTER.get(word, ()):
            continue
        if word == "pass" and nxt:  # pass_rate, pass_at_1; a password ends in "pass"
            continue
        return True
    return False


def names_a_logger(name: str) -> bool:
    """logger, log, access_logger, LOGGER, mylogger -- but not catalog or analog."""
    words = [w.lower() for w in WORD_RE.findall(name)]
    return any(w in ("log", "logs") or w.endswith("logger") for w in words)


def literal(node: ast.AST | None) -> object:
    """The value of a constant, or None for anything else."""
    return node.value if isinstance(node, ast.Constant) else None


def argument(node: ast.Call, name: str, position: int) -> ast.expr | None:
    """The argument passed as `name=` or at `position`, if it is there."""
    for kw in node.keywords:
        if kw.arg == name:
            return kw.value
    if len(node.args) > position and not any(
        isinstance(a, ast.Starred) for a in node.args[: position + 1]
    ):
        return node.args[position]
    return None


def dict_items(node: ast.AST | None) -> tuple[dict[str, ast.expr], bool] | None:
    """(constant string keys -> values, whether more keys may exist), for a dict
    literal or a dict(...) call. None for anything else."""
    if isinstance(node, ast.Dict):
        pairs = [(literal(k), v) for k, v in zip(node.keys, node.values)]
    elif isinstance(node, ast.Call) and attr_chain(node.func) == "dict":
        pairs = [(kw.arg, kw.value) for kw in node.keywords]
        pairs += [(None, arg) for arg in node.args]
    else:
        return None
    known = {k: v for k, v in pairs if isinstance(k, str)}
    return known, len(known) < len(pairs)


def import_aliases(tree: ast.Module) -> dict[str, str]:
    """Local name -> full dotted name: `import wandb as wb`, `from logging import info`."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            aliases.update({a.asname: a.name for a in node.names if a.asname})
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            aliases.update({a.asname or a.name: f"{node.module}.{a.name}" for a in node.names})
    return aliases


class Auditor(ast.NodeVisitor):
    def __init__(self, path: Path, tree: ast.Module, is_entrypoint: bool) -> None:
        self.path = path
        self.is_entrypoint = is_entrypoint
        self.findings: list[Finding] = []
        self._aliases = import_aliases(tree)
        # Last value assigned to each plain name anywhere in the file. Good enough to
        # see through `CFG = {...}; dictConfig(CFG)`.
        self._assigned: dict[str, ast.expr] = {}
        self._names_of: dict[int, set[str]] = {}  # id(value) -> names it was assigned to
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    self._assigned[attr_chain(target)] = node.value
                    self._names_of.setdefault(id(node.value), set()).add(attr_chain(target))
        # Stack of handler-name -> exception-var for enclosing `except` blocks.
        self._handler_stack: list[str | None] = []
        self._func_depth = 0
        self._wandb_init_nodes: list[ast.Call] = []
        self._wandb_init_in_with: set[int] = set()
        self._closed_names: set[str] = set()  # x in `x.finish()` and `with x:`
        self._checked_configs: set[int] = set()

    # -- helpers ---------------------------------------------------------
    def add(self, code: str, node: ast.AST, message: str) -> None:
        self.findings.append(
            Finding(
                code=code,
                path=str(self.path),
                line=getattr(node, "lineno", 0),
                col=getattr(node, "col_offset", 0),
                message=message,
                # A comment on the closing line of a call counts; for a whole
                # except block only its first line does.
                end_line=(getattr(node, "end_lineno", None) or 0)
                if isinstance(node, ast.expr)
                else 0,
            )
        )

    def dotted(self, node: ast.AST) -> str:
        """attr_chain with import aliases resolved: `wb.init` -> `wandb.init`."""
        head, dot, rest = attr_chain(node).partition(".")
        return self._aliases.get(head, head) + dot + rest

    def resolve(self, node: ast.expr | None) -> ast.expr | None:
        """What a plain name was assigned in this file, else the node itself."""
        if isinstance(node, ast.Name):
            return self._assigned.get(node.id, node)
        return node

    def stdlib_method(self, func: ast.AST) -> str:
        """Method name of a logging.<method>(...) root-logger call, else ''."""
        module, _, method = self.dotted(func).rpartition(".")
        return method if module == "logging" and method in LOG_METHODS else ""

    def logger_method(self, func: ast.AST) -> str:
        """Method name of a <logger>.<method>(...) call, else ''.

        A logger is the result of getLogger(), a name assigned from it, or any
        name with the word log or logger in it, which is how they are named.
        """
        if not isinstance(func, ast.Attribute) or func.attr not in LOG_METHODS:
            return ""
        if self.stdlib_method(func):
            return ""
        value = self._assigned.get(attr_chain(func.value), func.value)
        if isinstance(value, ast.Call) and self.dotted(value.func).endswith("getLogger"):
            return func.attr
        return func.attr if names_a_logger(attr_chain(func.value).split(".")[-1]) else ""

    # -- structure -------------------------------------------------------
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._func_depth += 1
        self.generic_visit(node)
        self._func_depth -= 1

    visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        self._handler_stack.append(node.name)
        logged = self._handler_logs(node)
        if not logged and not self._handler_reraises(node):
            self.add(
                "LOG007",
                node,
                "except block neither logs nor re-raises -- the failure is invisible",
            )
        self.generic_visit(node)
        self._handler_stack.pop()

    def visit_With(self, node: ast.With) -> None:
        for item in node.items:
            self._closed_names.add(attr_chain(item.context_expr))
            for call in ast.walk(item.context_expr):  # also closing(wandb.init(...))
                if isinstance(call, ast.Call) and self.dotted(call.func) == "wandb.init":
                    self._wandb_init_in_with.add(id(call))
        self.generic_visit(node)

    visit_AsyncWith = visit_With  # type: ignore[assignment]

    # -- calls -----------------------------------------------------------
    def visit_Call(self, node: ast.Call) -> None:
        dotted = self.dotted(node.func)
        stdlib_method = self.stdlib_method(node.func)
        method = stdlib_method or self.logger_method(node.func)

        if method:
            self._check_log_call(node, method)

        if stdlib_method:
            self.add(
                "LOG002",
                node,
                f"logging.{stdlib_method}() logs to the root logger; use "
                "logging.getLogger(__name__)",
            )

        if dotted == "logging.getLogger":
            name = argument(node, "name", 0)
            is_root = name is None or (
                isinstance(name, ast.Constant) and name.value in ("", None, "root")
            )
            if is_root and not node.keywords:
                self.add("LOG003", node, "getLogger() with no name returns the root logger")

        if dotted == "print" and self._looks_diagnostic(node):
            self.add("LOG004", node, "print() has no level, no timestamp, no routing")

        if dotted.endswith(("basicConfig", "dictConfig", "fileConfig")):
            self._check_config_call(node, dotted)

        if dotted == "wandb.init":
            self._check_wandb_init(node)

        if dotted in ("wandb.log", "wandb.log_artifact") or dotted.startswith(
            "wandb.run."
        ):
            self.add(
                "WB004",
                node,
                f"{dotted}() uses the implicit global run; it raises after "
                "finish() and silently targets the wrong run when several exist. "
                "Hold the object returned by wandb.init().",
            )

        if isinstance(node.func, ast.Attribute) and node.func.attr == "finish":
            self._closed_names.add(self.dotted(node.func.value))

        self._check_wandb_key_call(node, dotted)

        if isinstance(node.func, ast.Attribute) and node.func.attr == "log":
            receiver = self.dotted(node.func.value).split(".")[-1]
            words = {w.lower() for w in WORD_RE.findall(receiver)}
            if words & {"run", "wandb"} and argument(node, "step", 1) is not None:
                self.add(
                    "WB006",
                    node,
                    "explicit step= : a step lower than the current one is "
                    "dropped without an exception (a terminal warning at "
                    "most). Log the counter as a metric and set it as the "
                    "x-axis with define_metric().",
                )

        if method or dotted.endswith(("wandb.init", "run.log", "wandb.log", "config.update")):
            self._check_secret_args(node)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        # wandb.summary["best"] = x / wandb.summary.update(...): neither is a
        # call to wandb.summary itself, so visit_Call never sees it.
        if self.dotted(node) == "wandb.summary":
            self.add(
                "WB004",
                node,
                "wandb.summary is the implicit global run's summary; use "
                "run.summary on the object returned by wandb.init().",
            )
        self.generic_visit(node)

    # -- assignments (hardcoded keys, config dicts) -------------------------
    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._check_assignment(node, target, node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self._check_assignment(node, node.target, node.value)
        self.generic_visit(node)

    def _check_assignment(self, node: ast.stmt, target: ast.expr, value: ast.expr) -> None:
        name = attr_chain(target)
        owner: ast.expr | None = None
        if isinstance(target, ast.Subscript):
            owner, key = target.value, literal(target.slice)
            name = key if isinstance(key, str) else ""
        elif isinstance(target, ast.Attribute):
            owner, name = target.value, target.attr

        if name.upper() == "WANDB_API_KEY" and self._is_text(value):
            self.add("WB005", node, "WANDB_API_KEY assigned a literal in source")
        # run.config["api_key"] = t, run.config.api_key = t
        if owner is not None and attr_chain(owner).endswith("run.config") and looks_secret(name):
            self._add_secret(node, name)
        # Django reads LOGGING from the settings module and calls dictConfig itself.
        if attr_chain(target) == "LOGGING" and self._func_depth == 0:
            items = dict_items(value)
            if items is not None and "version" in items[0]:
                self._check_disable_existing(value)

    def _is_text(self, node: ast.expr | None) -> bool:
        """A non-empty string literal, directly or through a name."""
        value = literal(self.resolve(node))
        return isinstance(value, str) and bool(value)

    def _check_wandb_key_call(self, node: ast.Call, dotted: str) -> None:
        if dotted == "wandb.login" and self._is_text(argument(node, "key", 0)):
            self.add("WB005", node, "API key hardcoded in wandb.login()")
        if dotted in ("os.environ.setdefault", "os.putenv") and len(node.args) == 2:
            written = {literal(node.args[0]): node.args[1]}
        elif dotted == "os.environ.update":
            written = {kw.arg: kw.value for kw in node.keywords}
            for arg in node.args:
                items = dict_items(arg)
                written.update(items[0] if items else {})
        else:
            return
        if self._is_text(written.get("WANDB_API_KEY")):
            self.add("WB005", node, "WANDB_API_KEY written into the environment as a literal")

    # -- checks ----------------------------------------------------------
    def _looks_diagnostic(self, node: ast.Call) -> bool:
        """print() in a __main__ guard or a CLI is output; elsewhere it is a log.
        print(..., file=fh) writes a file, unless fh is one of the std streams."""
        file = argument(node, "file", len(node.args))
        to_file = file is not None and not self.dotted(file).startswith("sys.std")
        return not self.is_entrypoint and not to_file

    def _check_log_call(self, node: ast.Call, method: str) -> None:
        if method == "warn":
            self.add("LOG009", node, "logger.warn() is deprecated; use .warning()")

        # For logger.log(level, msg, ...) the message is the second arg.
        msg = argument(node, "msg", 1 if method == "log" else 0)
        if msg is None:
            return

        if isinstance(msg, ast.JoinedStr):
            self.add(
                "LOG001",
                node,
                "f-string builds the message before the level check; pass "
                "%-style args instead: logger.info('x=%s', x)",
            )
        elif (
            isinstance(msg, ast.BinOp)
            and isinstance(msg.op, (ast.Mod, ast.Add))
            # Two literals joined to split a long line cost nothing at run time.
            and not (isinstance(msg.left, ast.Constant) and isinstance(msg.right, ast.Constant))
        ):
            op = "%" if isinstance(msg.op, ast.Mod) else "+"
            self.add(
                "LOG001",
                node,
                f"message built with `{op}` at the call site; pass the values as "
                "arguments so formatting is deferred",
            )
        elif (
            isinstance(msg, ast.Call)
            and isinstance(msg.func, ast.Attribute)
            and msg.func.attr == "format"
        ):
            self.add(
                "LOG001",
                node,
                ".format() builds the message before the level check; pass "
                "%-style args instead",
            )

        if self._handler_stack:
            exc_name = self._handler_stack[-1]
            exc_info = argument(node, "exc_info", len(node.args))
            keeps_traceback = method == "exception" or not (
                exc_info is None
                or (isinstance(exc_info, ast.Constant) and not exc_info.value)
            )
            level = method
            if method == "log" and node.args:
                level = self.dotted(node.args[0]).removeprefix("logging.").lower()
            if level in ("error", "critical", "warning") and not keeps_traceback:
                self.add(
                    "LOG006",
                    node,
                    f"logging .{method}() inside except without the traceback; "
                    "use logger.exception(...) or exc_info=True",
                )
            if exc_name and not keeps_traceback and self._mentions_only_exception(msg, exc_name):
                self.add(
                    "LOG011",
                    node,
                    f"logging str({exc_name}) discards the traceback -- the message "
                    "is the one part you can always reconstruct, the traceback is not",
                )

    def _mentions_only_exception(self, msg: ast.AST, exc_name: str) -> bool:
        if isinstance(msg, ast.Call) and attr_chain(msg.func) == "str":
            return bool(msg.args) and attr_chain(msg.args[0]) == exc_name
        if isinstance(msg, ast.Name):
            return msg.id == exc_name
        return False

    def _check_config_call(self, node: ast.Call, dotted: str) -> None:
        at_import_time = self._func_depth == 0
        if at_import_time and not self.is_entrypoint:
            self.add(
                "LOG005",
                node,
                f"{dotted}() runs at import time in a non-entry-point module; "
                "importing it silently reconfigures the whole process",
            )
        elif not self.is_entrypoint and dotted.endswith("basicConfig"):
            self.add(
                "LOG005",
                node,
                "library code calling basicConfig() overrides the application's "
                "own configuration",
            )

        if dotted.endswith("dictConfig"):
            config = self.resolve(argument(node, "config", 0))
            if config is not None:
                self._check_disable_existing(config)
        elif dotted.endswith("fileConfig"):
            flag = argument(node, "disable_existing_loggers", 2)
            unknown = any(kw.arg is None for kw in node.keywords)
            if (flag is None and not unknown) or literal(flag) is True:
                self._add_disable_existing(node)

    def _check_disable_existing(self, config: ast.expr) -> None:
        items = dict_items(config)
        if items is None or id(config) in self._checked_configs:
            return
        self._checked_configs.add(id(config))
        known, may_have_more = items
        if literal(known.get("incremental")) is True:
            return  # only adjusts levels; the key is not used
        flag = known.get("disable_existing_loggers")
        if (flag is None and not may_have_more) or literal(flag) is True:
            self._add_disable_existing(config)

    def _add_disable_existing(self, node: ast.AST) -> None:
        self.add(
            "LOG010",
            node,
            "disable_existing_loggers is True (the default when the key is "
            "absent), silencing every logger created before this call",
        )

    def _check_wandb_init(self, node: ast.Call) -> None:
        self._wandb_init_nodes.append(node)
        kwargs = {kw.arg for kw in node.keywords}
        if None in kwargs:  # wandb.init(**kwargs): project and config may be in there
            return
        # Positional order is (entity, project, ...): a single positional
        # argument is the entity, not the project.
        if "project" not in kwargs and len(node.args) < 2:
            self.add(
                "WB001",
                node,
                "wandb.init() without project= : W&B guesses from the git repo or "
                "script name, else 'uncategorized'",
            )
        if "config" not in kwargs:
            self.add(
                "WB002",
                node,
                "wandb.init() without config= : the run records metrics but not "
                "the hyperparameters that produced them",
            )

    def _logged_nodes(self, node: ast.Call) -> Iterator[ast.AST]:
        """The expressions whose value reaches the call, outermost first.

        Leaves out the logger's own name, `len(token)`, and the object in
        `auth.user_id`, where only the attribute is logged.
        """
        todo = deque[ast.AST]([*node.args, *node.keywords])
        while todo:
            child = todo.popleft()
            if isinstance(child, ast.Call) and self.dotted(child.func) in _HIDES_ARGUMENT:
                continue
            yield child
            if isinstance(child, ast.Attribute) and child.attr not in _IS_THE_VALUE:
                continue
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute):
                todo.append(child.func.value)  # api_key.strip()
            todo.extend(ast.iter_child_nodes(child))

    def _check_secret_args(self, node: ast.Call) -> None:
        for child in self._logged_nodes(node):
            name = ""
            if isinstance(child, ast.Name):
                name = child.id
            elif isinstance(child, ast.Attribute):
                name = child.attr
            elif isinstance(child, ast.keyword) and child.arg:
                name = child.arg
            elif isinstance(child, ast.Subscript):
                name = str(literal(child.slice) or "")
            elif isinstance(child, ast.Call) and child.args:
                if self.dotted(child.func) in ("os.getenv", "os.environ.get"):
                    name = str(literal(child.args[0]) or "")
            elif isinstance(child, ast.Dict):
                # {"auth": True} is a setting; {"password": pw} is a leak.
                name = next(
                    (
                        str(literal(k))
                        for k, v in zip(child.keys, child.values)
                        if not isinstance(v, ast.Constant) and looks_secret(str(literal(k) or ""))
                    ),
                    "",
                )
            elif isinstance(child, ast.Constant) and isinstance(child.value, str):
                # Literal strings are judged by shape, not by wording, so
                # logger.info("token refreshed") is not a finding but a pasted
                # `sk-...` key is.
                if SECRET_VALUE_RE.search(child.value):
                    self.add(
                        "LOG008",
                        node,
                        "a literal that looks like a credential reaches a log/W&B call",
                    )
                    return
            if name and looks_secret(name):
                self._add_secret(node, name)
                return

    def _add_secret(self, node: ast.AST, name: str) -> None:
        self.add(
            "LOG008",
            node,
            f"secret-looking value `{name}` reaches a log/W&B call; logs and "
            "run configs are readable by everyone with project access",
        )

    # -- except-block helpers -------------------------------------------
    def _handler_logs(self, node: ast.ExceptHandler) -> bool:
        return any(
            isinstance(child, ast.Call)
            and (
                self.stdlib_method(child.func)
                or self.logger_method(child.func)
                or self.dotted(child.func) in ("print", "traceback.print_exc")
            )
            for child in ast.walk(node)
        )

    @staticmethod
    def _handler_reraises(node: ast.ExceptHandler) -> bool:
        # Optional-dependency idiom: `except ImportError: torch = None`. The
        # fallback assignment is the handling, like a `return fallback`.
        caught = node.type.elts if isinstance(node.type, ast.Tuple) else [node.type]
        if all(
            t is not None and attr_chain(t) in ("ImportError", "ModuleNotFoundError")
            for t in caught
        ) and all(isinstance(stmt, (ast.Assign, ast.AnnAssign)) for stmt in node.body):
            return True
        for child in ast.walk(node):
            if isinstance(child, ast.Raise):
                return True
            if isinstance(child, ast.Return) and child.value is not None:
                return True  # deliberate fallback value, not a swallow
        return False

    # -- end of module ---------------------------------------------------
    def finalize(self) -> None:
        for call in self._wandb_init_nodes:
            if id(call) in self._wandb_init_in_with or "wandb" in self._closed_names:
                continue
            if not self._names_of.get(id(call), set()) & self._closed_names:
                self.add(
                    "WB003",
                    call,
                    "wandb.init() without finish() or `with`: an exception caught "
                    "further up leaves the run open and it is later recorded as "
                    "finished. Use `with wandb.init(...) as run:` so any exception "
                    "inside the block marks the run failed.",
                )


def iter_python_files(root: Path, on_error: Callable[[OSError], None]) -> list[Path]:
    if root.is_file():
        return [root]
    files: list[Path] = []
    for folder, subfolders, names in os.walk(root, onerror=on_error):
        subfolders[:] = [
            name
            for name in subfolders
            if name not in SKIP_DIR_PARTS and not os.path.exists(Path(folder, name, "pyvenv.cfg"))
        ]
        files += [Path(folder, name) for name in names if name.endswith(".py")]
    return sorted(files)


def is_entrypoint(path: Path, extra_globs: tuple[str, ...]) -> bool:
    text = str(path)
    return any(
        fnmatch.fnmatch(text, pattern)
        # The second form lets `--entrypoint src/main.py` match an absolute path.
        for pattern in (*DEFAULT_ENTRYPOINT_GLOBS, *extra_globs, *(f"*/{g}" for g in extra_globs))
    )


def has_main_guard(tree: ast.Module) -> bool:
    """True if the module has an `if __name__ == "__main__":` block.

    Such a module can be executed directly, which makes it an entry point: it is
    allowed to configure logging and to print to stdout as its actual output.
    """
    for node in tree.body:
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if (
            isinstance(test, ast.Compare)
            and len(test.comparators) == 1
            and {attr_chain(test.left) or literal(test.left),
                 attr_chain(test.comparators[0]) or literal(test.comparators[0])}
            == {"__name__", "__main__"}
        ):
            return True
    return False


# A comment `obs: allow LOG003` (or the noqa form) on the first or last line of a call
# silences one code there. Deliberate exceptions should be visible in the diff,
# not in a config file nobody reads.
SUPPRESS_RE = re.compile(r"#\s*(?:obs:\s*allow\s|noqa:)\s*([A-Z]+\d+(?:\s*,\s*[A-Z]+\d+)*)")


def suppressions(source: str) -> dict[int, set[str]]:
    """Line number -> codes named in a comment there. Text in strings does not count."""
    found: dict[int, set[str]] = {}
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        match = SUPPRESS_RE.search(token.string) if token.type == tokenize.COMMENT else None
        if match:
            found[token.start[0]] = {code.strip() for code in match.group(1).split(",")}
    return found


def audit_file(path: Path, entry_globs: tuple[str, ...]) -> list[Finding]:
    try:
        with tokenize.open(path) as handle:  # honours a `coding:` line
            source = handle.read()
        tree = ast.parse(source, filename=str(path))
        entry = is_entrypoint(path, entry_globs) or has_main_guard(tree)
        auditor = Auditor(path, tree, entry)
        auditor.visit(tree)
        auditor.finalize()
        allowed = suppressions(source)
    except SyntaxError as exc:
        if exc.lineno is None:  # tokenize.open: a wrong or unknown encoding
            return [Finding("UNREAD", str(path), 0, 0, f"could not decode: {exc.msg}")]
        message = f"could not parse: {exc.msg}"
        return [Finding("SYNTAX", str(path), exc.lineno, exc.offset or 0, message)]
    except (OSError, ValueError) as exc:
        return [Finding("UNREAD", str(path), 0, 0, f"could not read: {exc}")]
    except (RecursionError, MemoryError):
        return [Finding("UNREAD", str(path), 0, 0, "nested too deeply to audit")]
    return [
        f
        for f in auditor.findings
        if f.code not in allowed.get(f.line, set()) | allowed.get(f.end_line, set())
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "paths", type=Path, nargs="*", metavar="path", help="files or directories to audit"
    )
    parser.add_argument(
        "--entrypoint",
        action="append",
        default=[],
        help="glob for a module allowed to configure logging (repeatable)",
    )
    parser.add_argument("--ignore", default="", help="comma-separated codes to skip")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument(
        "--list-codes", action="store_true", help="print every code and exit 0"
    )
    args = parser.parse_args(argv)

    if args.list_codes:
        for code, description in {**CODES, **FILE_CODES}.items():
            print(f"{code}  {description}")
        return 0
    if not args.paths:
        parser.error("give at least one file or directory to audit")
    missing = [str(path) for path in args.paths if not path.exists()]
    if missing:
        print(f"no such file or directory: {', '.join(missing)}", file=sys.stderr)
        return 2

    ignored = {c.strip().upper() for c in args.ignore.split(",") if c.strip()}
    entry_globs = tuple(args.entrypoint)

    findings: list[Finding] = []
    seen: set[Path] = set()
    unreadable: list[OSError] = []
    for root in args.paths:
        for path in iter_python_files(root, unreadable.append):
            if path in seen:
                continue
            seen.add(path)
            findings.extend(
                f for f in audit_file(path, entry_globs) if f.code not in ignored
            )

    if "UNREAD" not in ignored:
        findings += [
            Finding("UNREAD", str(exc.filename), 0, 0, f"could not open the folder: {exc.strerror}")
            for exc in unreadable
        ]

    if not seen and not findings:
        print("no Python files found, so nothing was checked", file=sys.stderr)
        return 2

    findings.sort(key=lambda f: (f.path, f.line, f.code))

    if args.format == "json":
        rows = [{k: v for k, v in asdict(f).items() if k != "end_line"} for f in findings]
        print(json.dumps(rows, indent=2))
    else:
        for finding in findings:
            print(finding.render())
        counts: dict[str, int] = {}
        for finding in findings:
            counts[finding.code] = counts.get(finding.code, 0) + 1
        if findings:
            summary = ", ".join(f"{c}:{n}" for c, n in sorted(counts.items()))
            print(f"\n{len(findings)} finding(s) [{summary}]", file=sys.stderr)
        else:
            print(f"no findings in {len(seen)} file(s)", file=sys.stderr)

    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
