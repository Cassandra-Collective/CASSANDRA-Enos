"""The Colab install script and the notebooks (NFR-07, NFR-12, NFR-17).

None of this runs on Colab. These tests check what can be checked on a CPU:
that the notebooks are well formed and carry no output, that every command
they run exists, and that the install script's decisions are right.
"""

import importlib.util
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from cassandra_enos import cli

from .conftest import REPO

NOTEBOOKS = sorted((REPO / "notebooks").glob("*.ipynb"))
REPOSITORY_URL = "https://github.com/Cassandra-Collective/CASSANDRA-Enos.git"
# Sample values for the variables a notebook passes to its commands.
VARIABLES = {
    "ACCOUNT_LABEL": "member-a",
    "BURN_RATE": "1.71",
    "REVISION": "main",
    "REPOSITORY": REPOSITORY_URL,
}


def load_install_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "colab_install", REPO / "tools" / "colab_install.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def code_lines(notebook: Path) -> list[str]:
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    return [
        line.rstrip("\n")
        for cell in cells
        if cell["cell_type"] == "code"
        for line in cell["source"]
    ]


# The install script


def test_the_install_script_reads_the_pin_from_pyproject() -> None:
    script = load_install_script()
    assert script.pinned_torch() == "2.10.0"
    assert script.installed_torch() == "2.10.0", "the CPU build's +cpu suffix is ignored"


def test_pytorch_is_installed_only_when_the_runtime_differs_from_the_pin(tmp_path: Path) -> None:
    script = load_install_script()
    requirements = tmp_path / "requirements.txt"

    matching = script.plan("2.10.0", "2.10.0", requirements)
    assert not any("torch==2.10.0" in command for command in matching)

    for installed in ("2.9.0", "2.11.0", None):
        differing = script.plan(installed, "2.10.0", requirements)
        assert differing[0] == ["uv", "pip", "install", "--system", "torch==2.10.0"]
        assert differing[1:] == matching, "everything else is the same either way"

    last = matching[-1]
    assert last[-3:] == ["--no-deps", "--editable", str(REPO)]


def test_the_locked_requirements_leave_pytorch_out(tmp_path: Path) -> None:
    """Run the script's real export command and check what it would install."""
    script = load_install_script()
    requirements = tmp_path / "requirements.txt"
    export = next(c for c in script.plan("2.10.0", "2.10.0", requirements) if c[1] == "export")
    subprocess.run(export, check=True, cwd=REPO, capture_output=True)
    packages = {
        line.split("==")[0]
        for line in requirements.read_text().splitlines()
        if "==" in line and not line.startswith(" ")
    }
    assert {"numpy", "safetensors", "tiktoken"} <= packages
    assert "torch" not in packages
    assert not any(name.startswith("nvidia") for name in packages)
    assert "cassandra-enos" not in packages


def test_the_install_script_dry_run_prints_its_commands() -> None:
    result = subprocess.run(
        [sys.executable, str(REPO / "tools" / "colab_install.py"), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "matches the pin" in result.stdout
    assert "+ uv export --frozen" in result.stdout
    assert "--editable" in result.stdout


# The notebooks


def test_there_is_a_benchmark_notebook() -> None:
    assert REPO / "notebooks" / "g0_benchmark.ipynb" in NOTEBOOKS


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda path: path.name)
def test_a_notebook_is_well_formed_and_clean(notebook: Path) -> None:
    data: dict[str, Any] = json.loads(notebook.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert data["cells"]
    for cell in data["cells"]:
        assert cell["cell_type"] in ("markdown", "code")
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda path: path.name)
def test_every_enos_command_in_a_notebook_is_a_valid_command(notebook: Path) -> None:
    commands = [line[1:] for line in code_lines(notebook) if line.startswith("!enos ")]
    assert commands, "a notebook runs at least one enos command"
    parser = cli.build_parser()
    for command in commands:
        filled = re.sub(r"\{(\w+)\}", lambda match: VARIABLES[match.group(1)], command)
        arguments = parser.parse_args(shlex.split(filled)[1:])
        assert arguments.handler is not None


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda path: path.name)
def test_a_notebook_uses_the_repository_and_its_install_script(notebook: Path) -> None:
    lines = code_lines(notebook)
    assert any(REPOSITORY_URL in line for line in lines)
    assert "!python tools/colab_install.py" in lines
    assert (REPO / "tools" / "colab_install.py").is_file()
    # Every variable a command uses is defined in the notebook.
    used = set(re.findall(r"\{(\w+)\}", "\n".join(line for line in lines if line[:1] in "!%")))
    defined = {match.group(1) for line in lines if (match := re.match(r"(\w+)\s*=", line))}
    assert used <= defined
    assert used <= set(VARIABLES)


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda path: path.name)
def test_a_notebook_holds_no_credential_and_no_email_address(notebook: Path) -> None:
    text = notebook.read_text(encoding="utf-8")
    assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text), "no email address"
    assert not re.search(r"(hf|ghp|gho|github_pat)_[A-Za-z0-9_]{20,}", text), "no token"


def test_the_benchmark_notebook_runs_both_passes() -> None:
    commands = [
        line
        for line in code_lines(REPO / "notebooks" / "g0_benchmark.ipynb")
        if "enos bench" in line
    ]
    assert len(commands) == 2
    assert sum("--compile" in command for command in commands) == 1
