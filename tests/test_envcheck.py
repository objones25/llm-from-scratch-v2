from pathlib import Path

import pytest

from packedlm import envcheck
from packedlm.envcheck import EnvironmentCheckError, check_environment, locked_version

LOCK = """\
version = 1

[[package]]
name = "numpy"
version = "2.4.0"

[[package]]
name = "torch"
version = "2.16.0"
source = { registry = "https://pypi.org/simple" }
"""


def test_the_locked_version_is_read_from_the_named_package():
    assert locked_version(LOCK, "torch") == "2.16.0"


def test_a_package_missing_from_the_lock_raises():
    with pytest.raises(EnvironmentCheckError, match="scipy"):
        locked_version(LOCK, "scipy")


def test_a_lock_that_is_not_toml_raises():
    with pytest.raises(EnvironmentCheckError, match="lock"):
        locked_version("not [ toml", "torch")


def test_the_locked_torch_with_one_cuda_device_passes():
    assert check_environment(locked="2.16.0", actual="2.16.0", cuda_available=True, device_count=1) is None


def test_the_cuda_build_suffix_of_the_wheel_is_not_a_different_version():
    assert check_environment(locked="2.16.0", actual="2.16.0+cu132", cuda_available=True, device_count=1) is None


@pytest.mark.parametrize("actual", ["2.15.0", "2.16.1", "2.16.0rc1", "", "2.16"])
def test_another_torch_version_raises(actual: str):
    with pytest.raises(EnvironmentCheckError, match="torch"):
        check_environment(locked="2.16.0", actual=actual, cuda_available=True, device_count=1)


def test_no_cuda_raises_even_with_the_right_version():
    with pytest.raises(EnvironmentCheckError, match="CUDA"):
        check_environment(locked="2.16.0", actual="2.16.0", cuda_available=False, device_count=0)


@pytest.mark.parametrize("count", [0, 2, 8])
def test_anything_but_one_device_raises(count: int):
    with pytest.raises(EnvironmentCheckError, match="1 GPU"):
        check_environment(locked="2.16.0", actual="2.16.0", cuda_available=True, device_count=count)


def test_main_passes_with_a_matching_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    lock = tmp_path / "uv.lock"
    lock.write_text(LOCK)
    monkeypatch.setattr(envcheck, "_runtime", lambda: ("2.16.0+cu132", True, 1))

    assert envcheck.main(["--lock", str(lock)]) == 0


def test_main_fails_on_a_cpu_only_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    lock = tmp_path / "uv.lock"
    lock.write_text(LOCK)
    monkeypatch.setattr(envcheck, "_runtime", lambda: ("2.16.0", False, 0))

    assert envcheck.main(["--lock", str(lock)]) == 1
    assert "CUDA" in capsys.readouterr().err


def test_main_fails_when_the_lock_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setattr(envcheck, "_runtime", lambda: ("2.16.0", True, 1))

    assert envcheck.main(["--lock", str(tmp_path / "missing.lock")]) == 1
    assert "lock" in capsys.readouterr().err
