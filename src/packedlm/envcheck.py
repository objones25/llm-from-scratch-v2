"""Checks run on a GPU pod before paid work: the installed torch is the locked one, and there is one CUDA GPU.

    python -m packedlm.envcheck --lock uv.lock

Exit status 0 when the environment is as expected, 1 with the reason on standard error otherwise (the pod then
deletes itself).
"""

import argparse
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path

__all__ = ["EnvironmentCheckError", "check_environment", "locked_version", "main"]

PACKAGE = "torch"


class EnvironmentCheckError(Exception):
    """The pod's environment is not the one the run was planned for."""


def locked_version(lock_text: str, package: str) -> str:
    """The version ``uv.lock`` pins for ``package``."""
    try:
        lock = tomllib.loads(lock_text)
    except tomllib.TOMLDecodeError as error:
        raise EnvironmentCheckError(f"the lock file is not TOML: {error}") from error
    for entry in lock.get("package", []):
        if entry.get("name") == package:
            version = entry.get("version")
            if not isinstance(version, str):
                raise EnvironmentCheckError(f"the lock file has no version for {package}")
            return version
    raise EnvironmentCheckError(f"the lock file does not list {package}")


def check_environment(*, locked: str, actual: str, cuda_available: bool, device_count: int) -> None:
    """Raise unless the torch version is the locked one (a ``+cu...`` build suffix is not a different version),
    CUDA is available and exactly one GPU is visible."""
    if actual.split("+", 1)[0] != locked:
        raise EnvironmentCheckError(f"torch is {actual!r} but the lock file pins {locked!r}")
    if not cuda_available:
        raise EnvironmentCheckError("CUDA is not available to torch; a GPU run would silently use the CPU")
    if device_count != 1:
        raise EnvironmentCheckError(f"expected 1 GPU, torch sees {device_count}")


def _runtime() -> tuple[str, bool, int]:
    import torch  # imported here: the pure checks above need no torch

    return torch.__version__, torch.cuda.is_available(), torch.cuda.device_count()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m packedlm.envcheck", description=__doc__)
    parser.add_argument("--lock", type=Path, required=True, help="the uv.lock the environment was installed from")
    args = parser.parse_args(argv)
    try:
        locked = locked_version(args.lock.read_text(encoding="utf-8"), PACKAGE)
        actual, cuda_available, device_count = _runtime()
        check_environment(locked=locked, actual=actual, cuda_available=cuda_available, device_count=device_count)
    except OSError as error:
        print(f"envcheck: cannot read the lock file: {error}", file=sys.stderr)
        return 1
    except EnvironmentCheckError as error:
        print(f"envcheck: {error}", file=sys.stderr)
        return 1
    print(f"envcheck: torch {actual}, 1 CUDA GPU")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
