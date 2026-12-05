"""The Python guard: ``enos`` runs on Python 3.12 only (SRS OI-10, NFR-17).

These tests pass other version numbers in. What they cannot show is a real
interpreter of another version; that was tried by hand and is written up in
``docs/implementations/2026-12-05-python-312-on-colab.md``.
"""

import sys
import tomllib

import pytest

from cassandra_enos import cli, entry
from cassandra_enos.pyguard import SUPPORTED_PYTHON, python_refusal

from .conftest import REPO

COLAB = (3, 13, 16)
COLAB_PYTHON = "/usr/bin/python3"


def refuse_as_colab() -> str | None:
    return python_refusal(COLAB, COLAB_PYTHON)


def test_the_tests_themselves_run_on_the_supported_python() -> None:
    assert sys.version_info[:2] == SUPPORTED_PYTHON == (3, 12)
    assert python_refusal() is None


@pytest.mark.parametrize("version", [(3, 12, 0), (3, 12, 10), (3, 12, 99)])
def test_every_patch_release_of_3_12_is_accepted(version: tuple[int, ...]) -> None:
    assert python_refusal(version, "python") is None


@pytest.mark.parametrize(
    "version", [COLAB, (3, 13, 0), (3, 11, 9), (3, 14, 0), (2, 12, 0), (4, 12, 0)]
)
def test_every_other_python_is_refused(version: tuple[int, ...]) -> None:
    refusal = python_refusal(version, COLAB_PYTHON)
    assert refusal is not None
    assert "Python 3.12 only" in refusal
    assert ".".join(str(part) for part in version) in refusal, "it says which Python it found"
    assert COLAB_PYTHON in refusal, "and where"
    assert "no override" in refusal


def test_the_real_version_object_is_understood() -> None:
    assert python_refusal(sys.version_info, sys.executable) is None


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["--version"],
        ["config", "list"],
        ["bench", "--account", "member-a", "--burn-rate", "1"],
        ["train", "--config", "tiny", "--account", "member-a", "--burn-rate", "0", "--hours", "1"],
        ["relay", "status", "--run", "tiny-seed0"],
        # Nothing on the command line can switch the guard off.
        ["--allow-any-python", "config", "list"],
    ],
)
def test_every_command_is_refused_on_another_python(
    arguments: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "python_refusal", refuse_as_colab)
    assert cli.main(arguments) == 2
    captured = capsys.readouterr()
    assert captured.out == "", "nothing ran"
    assert "Python 3.12 only" in captured.err
    assert "3.13.16" in captured.err


def test_the_entry_refuses_before_the_command_line_is_imported(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """On a wrong Python the refusal must not depend on PyTorch importing there."""
    monkeypatch.setattr(entry, "python_refusal", refuse_as_colab)
    # With this in place, importing the command line raises ImportError.
    monkeypatch.setitem(sys.modules, "cassandra_enos.cli", None)
    assert entry.main(["config", "list"]) == 2
    assert "Python 3.12 only" in capsys.readouterr().err


def test_the_entry_runs_the_command_on_the_supported_python(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert entry.main(["config", "list"]) == 0
    assert "tiny" in capsys.readouterr().out


def test_the_installed_command_starts_at_the_entry() -> None:
    with (REPO / "pyproject.toml").open("rb") as handle:
        scripts = tomllib.load(handle)["project"]["scripts"]
    assert scripts == {"enos": "cassandra_enos.entry:main"}


def test_the_guard_reads_nothing_that_could_override_it() -> None:
    source = (REPO / "src" / "cassandra_enos" / "pyguard.py").read_text(encoding="utf-8")
    assert "os.environ" not in source
    assert "getenv" not in source
    assert "argv" not in source
