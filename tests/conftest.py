"""Root conftest.py: put this at the top of the tests/ tree.

pytest imports conftest.py automatically, and fixtures defined here are visible
to every test below this directory with no import statement.

What it buys you:
  * determinism  : stdlib and NumPy global RNGs reseeded before every test (during fixture
                   setup; pytest-randomly, if installed, reseeds again before the test body)
  * isolation    : outbound network calls made by a test fail loudly (loopback and Unix sockets
                   allowed; _block_network lists what it cannot see)
  * hygiene      : cwd and app environment variables cannot leak between tests
  * hypothesis   : dev / ci / nightly / crosshair profiles, selected with --hypothesis-profile
  * markers      : tests under integration/, e2e/, symbolic/ are marked by directory
  * speed        : an unmarked test whose setup, call or teardown takes over 2 s fails,
                   naming the test and the phase (PYTEST_EXPERT_BUDGET_S changes it; 0 turns it off)

Verified against pytest 9.2.0 and Hypothesis 6.177 (December 2026).
"""

from __future__ import annotations

import importlib.util
import ipaddress
import math
import os
import random
import socket
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

# One fixed seed for the whole suite. Any value works; it must never change.
SEED = 20260826

# Environment variable prefixes owned by the project under test. Edit these.
APP_ENV_PREFIXES = ("PACKEDLM_",)

MARKERS = (
    "slow: takes more than ~1s; deselected by default",
    "integration: crosses a process, service, or network boundary; deselected by default",
    "e2e: full end-to-end workflow; deselected by default",
    "gpu: requires CUDA; deselected by default",
    "security: security regression test (path traversal, injection, input limits)",
    "symbolic: runs Hypothesis with the CrossHair solver backend; deselected by default",
)

DIRECTORY_MARKERS = ("integration", "e2e", "symbolic")

# The default selection must stay fast enough to run on every change. A test that needs
# more than this is either doing work it is not testing (shrink the input, build the
# intermediate result directly, use a fake) or belongs behind a deselected marker.
# Aim for the "slow" marker's ~1 s; the hard limit is 2 s so a loaded CI runner does
# not turn a 0.9 s test into a flaky one. See references/test-speed.md.
BUDGET_S_DEFAULT = 2.0
BUDGET_EXEMPT_MARKERS = ("slow", "integration", "e2e", "gpu", "symbolic")
HAVE_HYPOTHESIS = importlib.util.find_spec("hypothesis") is not None


def _parse_budget_s(raw: str | None) -> float:
    """Unset or empty means the default (CI expands an unset variable to ""); bad values stop the run."""
    if raw is None or not raw.strip():
        return BUDGET_S_DEFAULT
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0:
        raise pytest.UsageError(
            f"PYTEST_EXPERT_BUDGET_S must be a finite number of seconds >= 0, got {raw!r} (0 turns the budget off)"
        )
    return value


BUDGET_S = _parse_budget_s(os.environ.get("PYTEST_EXPERT_BUDGET_S"))


# --------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _deterministic_rngs() -> None:
    """Reseed the global RNGs before each test, so a test reproduces when run alone.

    This covers random.* and the legacy np.random.* functions. It does NOT reach
    an unseeded np.random.default_rng() or random.Random() created by the code
    under test; those need a seed passed in explicitly.
    """
    random.seed(SEED)
    if importlib.util.find_spec("numpy") is not None:
        import numpy as np

        np.random.seed(SEED)


@pytest.fixture
def rng() -> random.Random:
    """An explicit, independent RNG that nothing else in the process can perturb."""
    return random.Random(SEED)


# --------------------------------------------------------------------------
# Isolation
# --------------------------------------------------------------------------
class NetworkBlockedError(RuntimeError):
    """Raised when a unit test tries to reach a non-loopback host."""


def _is_local(host: object) -> bool:
    if host is None:  # getaddrinfo(None, port) means this machine
        return True
    if isinstance(host, bytes):
        host = host.decode("ascii", errors="replace")
    if not isinstance(host, str):
        return False
    if host.lower() in {"localhost", ""}:
        return True
    try:
        return ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def _block_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make outbound network access fail immediately in unit tests.

    Blocks at the Python socket layer, which also catches calls made deep inside
    dependencies. Patched: socket.connect, connect_ex, sendto, getaddrinfo (which
    covers create_connection and UDP datagrams), gethostbyname and gethostbyname_ex.
    Loopback and Unix-domain sockets stay allowed so local test servers and
    multiprocessing keep working.

    Known gaps: code that runs before this function-scoped fixture (imports, and module-
    or session-scoped fixtures); a proxy on loopback named in HTTP_PROXY, which forwards
    for you; sendmsg, gethostbyaddr and getnameinfo; subprocesses (curl, git); and C
    extensions that open sockets without the Python socket module.

    Tests marked integration or e2e are exempt.
    """
    if request.node.get_closest_marker("integration") or request.node.get_closest_marker("e2e"):
        return

    def blocked(target: object) -> NetworkBlockedError:
        return NetworkBlockedError(
            f"Test tried to reach {target!r}. Stub the boundary with monkeypatch, "
            "or mark the test @pytest.mark.integration."
        )

    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_sendto = socket.socket.sendto
    real_getaddrinfo = socket.getaddrinfo
    real_gethostbyname = socket.gethostbyname
    real_gethostbyname_ex = socket.gethostbyname_ex

    def allowed(sock: socket.socket, address: Any) -> bool:
        return sock.family == getattr(socket, "AF_UNIX", None) or (isinstance(address, tuple) and _is_local(address[0]))

    def guarded_connect(self: socket.socket, address: Any) -> None:
        if allowed(self, address):
            return real_connect(self, address)
        raise blocked(address)

    def guarded_connect_ex(self: socket.socket, address: Any) -> int:
        if allowed(self, address):
            return real_connect_ex(self, address)
        raise blocked(address)

    def guarded_sendto(self: socket.socket, data: Any, *args: Any) -> int:
        # sendto(data, address) or sendto(data, flags, address): the address is always last.
        if allowed(self, args[-1] if args else None):
            return real_sendto(self, data, *args)
        raise blocked(args[-1] if args else None)

    def guarded_getaddrinfo(host: Any, *args: Any, **kwargs: Any):
        if _is_local(host):
            return real_getaddrinfo(host, *args, **kwargs)
        raise blocked(host)

    def guarded_gethostbyname(host: Any) -> str:
        if _is_local(host):
            return real_gethostbyname(host)
        raise blocked(host)

    def guarded_gethostbyname_ex(host: Any) -> tuple[str, list[str], list[str]]:
        if _is_local(host):
            return real_gethostbyname_ex(host)
        raise blocked(host)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(socket.socket, "sendto", guarded_sendto)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    monkeypatch.setattr(socket, "gethostbyname", guarded_gethostbyname)
    monkeypatch.setattr(socket, "gethostbyname_ex", guarded_gethostbyname_ex)


@pytest.fixture(autouse=True)
def _isolated_cwd(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Run each test in its own empty directory; relative writes land somewhere disposable."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove app configuration from the environment.

    PYTHONHASHSEED is set for child processes only. The running interpreter fixed
    its hash seed at startup; to pin it for this process, set it before launching
    pytest (CI does this in the workflow env).
    """
    for key in list(os.environ):
        if key.startswith(APP_ENV_PREFIXES):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PYTHONHASHSEED", str(SEED))


# --------------------------------------------------------------------------
# Time
# --------------------------------------------------------------------------
@pytest.fixture
def frozen_clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """A controllable clock, so tests never sleep.

    Patches time.time/monotonic/perf_counter/sleep on the time module. Code that did
    `from time import time` keeps the real function, and datetime.now() is not
    affected. For those, inject a clock or use the time-machine package. Not for asyncio
    tests: the event loop reads time.monotonic, so with the clock stopped asyncio.sleep
    and every timeout wait forever (see references/async-testing.md).

        def test_timeout(frozen_clock):
            start_job()
            frozen_clock[0] += 3600
            assert job_is_expired()
    """
    import time as _time

    now = [1_000_000.0]
    monkeypatch.setattr(_time, "time", lambda: now[0])
    monkeypatch.setattr(_time, "monotonic", lambda: now[0])
    monkeypatch.setattr(_time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(_time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    return now


# --------------------------------------------------------------------------
# Hypothesis profiles
# --------------------------------------------------------------------------
if importlib.util.find_spec("hypothesis") is not None:
    from hypothesis import settings

    settings.register_profile("dev", max_examples=100)
    settings.register_profile("ci", max_examples=300, deadline=None, print_blob=True)
    settings.register_profile("nightly", max_examples=5_000, deadline=None, print_blob=True)
    if importlib.util.find_spec("hypothesis_crosshair_provider") or importlib.util.find_spec("hypothesis_crosshair"):
        settings.register_profile("crosshair", backend="crosshair", deadline=None, max_examples=200)
    settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))


# --------------------------------------------------------------------------
# Markers and reporting
# --------------------------------------------------------------------------
def pytest_configure(config: pytest.Config) -> None:
    """Register markers in code too, so this conftest works before pyproject is updated."""
    for line in MARKERS:
        config.addinivalue_line("markers", line)
    # A cold first `import torch` took 17 s here. Import it now so that cost is not charged to
    # the first test's setup, which the 2 s budget below would fail.
    if importlib.util.find_spec("torch") is not None:
        torch = importlib.import_module("torch")
        # The first torch.use_deterministic_algorithms call in a process is slow (0.39 s on an M-series Mac, about
        # 5 s per xdist worker on GitHub's Linux runners), and _torch_determinism makes it in the first test's
        # setup. Pay it here by setting the mode to its current value, which changes nothing.
        torch.use_deterministic_algorithms(
            torch.are_deterministic_algorithms_enabled(),
            warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        )
    # The first parquet write in a process is slow too (0.2 s on a Mac, 2.2 s once on CI), and it landed in
    # whichever evaluate test ran first. Write and read one empty table in memory here instead.
    if importlib.util.find_spec("pyarrow") is not None:
        pa = importlib.import_module("pyarrow")
        pq = importlib.import_module("pyarrow.parquet")
        sink = pa.BufferOutputStream()
        pq.write_table(pa.table({"warm": pa.array([], pa.string())}), sink)
        pq.read_table(pa.BufferReader(sink.getvalue()))


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Mark tests by directory, so the default -m deselection cannot be forgotten.

    Only folders below rootdir count: a checkout in ~/work/integration/ is not integration tests.
    """
    for item in items:
        if not item.path.is_relative_to(config.rootpath):
            continue
        parts = set(item.path.relative_to(config.rootpath).parent.parts)
        for name in DIRECTORY_MARKERS:
            if name in parts:
                item.add_marker(getattr(pytest.mark, name))


def _is_hypothesis_test(item: pytest.Item) -> bool:
    if not HAVE_HYPOTHESIS:
        return False
    from hypothesis import is_hypothesis_test

    return is_hypothesis_test(getattr(item, "obj", None))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]) -> Any:
    """Fail a passing setup, call or teardown phase that exceeds BUDGET_S, unless the test is marked.

    Fixture phases are checked as well as the call, because an expensive fixture is the
    usual way a test of something cheap ends up running something expensive. A module- or
    session-scoped fixture is charged to whichever test sets it up or tears it down.

    A Hypothesis test's call phase is exempt: it runs max_examples examples, so its total
    scales with the profile. The per-example `deadline` of the dev profile checks it
    locally; the ci and nightly profiles set deadline=None, so nothing checks it there.
    xfail tests are left alone: rewriting an XPASS confuses the JUnit report.
    """
    report = yield
    if BUDGET_S <= 0 or not report.passed or hasattr(report, "wasxfail"):
        return report
    if report.when == "call" and _is_hypothesis_test(item):
        return report
    if report.duration <= BUDGET_S or any(item.get_closest_marker(m) for m in BUDGET_EXEMPT_MARKERS):
        return report
    report.outcome = "failed"
    report.longrepr = (
        f"{item.nodeid} {report.when} took {report.duration:.2f}s (budget {BUDGET_S:g}s). "
        "If the test is not about that computation, shrink its inputs, build the intermediate "
        "result directly, or use a fake; otherwise mark it @pytest.mark.slow. "
        "See pytest --durations=10 and references/test-speed.md in pytest-expert."
    )
    return report


def pytest_report_header(config: pytest.Config) -> list[str]:
    """Print the seed in the run header; it is what lets you reproduce a CI failure."""
    return [f"pytest-expert: seed={SEED} python={sys.version.split()[0]}"]


# --------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _torch_determinism(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Make PyTorch ops reproducible for the duration of each test.

    Four separate sources of nondeterminism, each needing its own switch:

      torch.manual_seed          seeds CPU and all CUDA devices
      cudnn.benchmark = False    stops cuDNN re-picking a conv algorithm per run
      cudnn.deterministic = True forces the deterministic conv algorithm
      use_deterministic_algorithms(True)
                                 raises on any op with no deterministic
                                 implementation, so nondeterminism becomes a
                                 loud error rather than a slow drift

    warn_only=True is the pragmatic default: ops without a deterministic
    kernel warn instead of erroring. Flip to warn_only=False when chasing an
    actual reproducibility bug -- note that under filterwarnings=error a warn
    will itself fail the test, which is usually what you want.

    With warn_only=True the CUDA attention backends also only warn: their backward pass
    stays nondeterministic (see "Determinism first" in references/ml-testing.md).

    Determinism is slower. That is the trade you are making on purpose. The settings found
    at the start are put back afterwards. Without torch installed this does nothing, so it
    cannot skip the tests that never use torch.
    """
    if importlib.util.find_spec("torch") is None:
        yield
        return
    import torch

    # CUBLAS needs this set before the first CUDA context to be deterministic.
    if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(SEED)
    torch.manual_seed(SEED)
    try:
        import numpy as np

        np.random.seed(SEED)
    except ImportError:
        pass

    cudnn = torch.backends.cudnn
    found_cudnn = (cudnn.benchmark, cudnn.deterministic)
    found_mode = torch.are_deterministic_algorithms_enabled()
    found_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()

    cudnn.benchmark, cudnn.deterministic = False, True
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        cudnn.benchmark, cudnn.deterministic = found_cudnn
        torch.use_deterministic_algorithms(found_mode, warn_only=found_warn_only)


# --------------------------------------------------------------------------
# Devices
# --------------------------------------------------------------------------
@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def device(request: pytest.FixtureRequest):
    """Run the test on CPU, and again on CUDA when the gpu marker is selected.

    A parametrized fixture: every test that requests `device` runs once per
    param. The cuda case carries the gpu marker, so the default
    `-m "not gpu"` selection skips it on a laptop and CI picks it up on a
    GPU runner with `-m gpu`.
    """
    torch = pytest.importorskip("torch")
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available on this machine")
    return torch.device(request.param)


@pytest.fixture
def seeded_generator():
    """A torch.Generator with fixed state, for reproducible DataLoader loading.

    Pass it as DataLoader(generator=...). It fixes the shuffle order and the base seed from
    which DataLoader seeds random, NumPy and torch in every worker, so no worker_init_fn is
    needed for those three.
    """
    torch = pytest.importorskip("torch")
    g = torch.Generator()
    g.manual_seed(SEED)
    return g


# --------------------------------------------------------------------------
# Tiny fixtures
# --------------------------------------------------------------------------
@pytest.fixture
def tiny_batch(device):
    """A batch small enough that a test costs milliseconds.

    Shape (4, 3, 8, 8): batch 4, 3 channels, 8x8 spatial. Big enough to catch
    a broadcasting bug, small enough that a full forward+backward is instant.
    Never load a real dataset in a unit test -- that is an integration test.
    """
    torch = pytest.importorskip("torch")
    x = torch.randn(4, 3, 8, 8, device=device)
    y = torch.randint(0, 2, (4,), device=device)
    return x, y


@pytest.fixture
def tiny_model(device):
    """A 2-layer model with a handful of parameters.

    Use this to test the *plumbing* -- shapes, dtypes, gradient flow, the
    training step -- not model quality. Testing a real architecture's accuracy
    is a benchmark, not a unit test, and belongs behind @pytest.mark.slow.
    """
    pytest.importorskip("torch")
    from torch import nn

    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(3 * 8 * 8, 16),
        nn.ReLU(),
        nn.Linear(16, 2),
    ).to(device)
    return model


@pytest.fixture
def assert_close():
    """torch.testing.assert_close with the tolerances stated explicitly.

    Never compare float tensors with ==. assert_close checks shape, dtype and
    device as well as values, and its failure message shows the largest
    absolute and relative deviation and where it occurred.

    rtol/atol defaults here are the float32 defaults; tighten for float64,
    loosen for float16/bfloat16 (roughly rtol=1e-2 for half precision).
    """
    torch = pytest.importorskip("torch")

    def _assert_close(actual, expected, *, rtol: float = 1.3e-6, atol: float = 1e-5) -> None:
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)

    return _assert_close
