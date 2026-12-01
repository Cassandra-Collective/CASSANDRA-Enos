"""The package installs, imports and exposes the ``enos`` command (NFR-14 foundation)."""

import subprocess
import sys

import pytest

import cassandra_enos
from cassandra_enos import cli


def test_version_is_set() -> None:
    assert cassandra_enos.__version__


def test_cli_reports_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--version"])
    assert excinfo.value.code == 0
    assert capsys.readouterr().out.strip() == f"cassandra-enos {cassandra_enos.__version__}"


def test_cli_without_arguments_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == 0
    assert "usage: enos" in capsys.readouterr().out


def test_module_entry_point_runs() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "cassandra_enos.cli", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.startswith("cassandra-enos ")
