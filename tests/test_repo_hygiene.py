"""Checks on the repository itself: licence, dependency pins, notebook output.

Covers NFR-07 (no credentials left in a notebook's saved output), NFR-11
(Apache-2.0 and the notices files) and NFR-17 (exact pins in a lock file).
"""

import hashlib
import json
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]

# SHA-256 of the official text at https://www.apache.org/licenses/LICENSE-2.0.txt
APACHE_2_0_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"


def load_pyproject() -> dict[str, Any]:
    with (REPO / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)


def tracked_files(pattern: str) -> list[Path]:
    """Files under version control that match ``pattern``."""
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", pattern],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    return [REPO / line for line in result.stdout.splitlines() if line]


def notebook_problems(path: Path) -> list[str]:
    """Reasons a notebook must not be committed: saved output or execution counts.

    Saved output is where a printed token or an email address would end up, so
    notebooks are committed clean (NFR-07).
    """
    notebook = json.loads(path.read_text(encoding="utf-8"))
    problems: list[str] = []
    for index, cell in enumerate(notebook.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        if cell.get("outputs"):
            problems.append(f"{path.name}: cell {index} has saved output")
        if cell.get("execution_count") is not None:
            problems.append(f"{path.name}: cell {index} has an execution count")
    return problems


def write_notebook(path: Path, *, outputs: list[Any], execution_count: int | None) -> None:
    cell: dict[str, Any] = {
        "cell_type": "code",
        "source": ["print('hello')"],
        "metadata": {},
        "outputs": outputs,
        "execution_count": execution_count,
    }
    path.write_text(json.dumps({"cells": [cell], "nbformat": 4, "nbformat_minor": 5}))


def test_licence_is_the_official_apache_2_0_text() -> None:
    digest = hashlib.sha256((REPO / "LICENSE").read_bytes()).hexdigest()
    assert digest == APACHE_2_0_SHA256


def test_notice_files_exist_and_name_the_copyright_holder() -> None:
    assert "The Cassandra Enos Authors" in (REPO / "NOTICE").read_text(encoding="utf-8")
    assert (REPO / "THIRD_PARTY_NOTICES.md").is_file()


def test_project_metadata_declares_apache_2_0() -> None:
    project = load_pyproject()["project"]
    assert project["license"] == "Apache-2.0"
    assert set(project["license-files"]) == {"LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"}


def test_torch_is_pinned_exactly_and_identically_for_cpu_and_cuda() -> None:
    groups = load_pyproject()["dependency-groups"]
    assert groups["cpu"] == groups["cuda"]
    (requirement,) = groups["cpu"]
    name, _, pinned = requirement.partition("==")
    assert name == "torch"
    assert pinned
    assert not any(char in pinned for char in "*<>~!,")


def test_installed_torch_is_the_pinned_version() -> None:
    (requirement,) = load_pyproject()["dependency-groups"]["cpu"]
    pinned = requirement.partition("==")[2]
    # The CPU build reports a local suffix, for example 2.10.0+cpu.
    assert torch.__version__.split("+")[0] == pinned


def test_lock_file_is_committed_alongside_pyproject() -> None:
    lock = (REPO / "uv.lock").read_text(encoding="utf-8")
    assert 'name = "torch"' in lock
    assert 'name = "cassandra-enos"' in lock


def test_python_version_file_matches_the_supported_range() -> None:
    assert (REPO / ".python-version").read_text(encoding="utf-8").strip() == "3.12"
    assert load_pyproject()["project"]["requires-python"] == ">=3.12,<3.13"


def test_notebook_check_accepts_a_clean_notebook(tmp_path: Path) -> None:
    path = tmp_path / "clean.ipynb"
    write_notebook(path, outputs=[], execution_count=None)
    assert notebook_problems(path) == []


def test_notebook_check_rejects_saved_output(tmp_path: Path) -> None:
    path = tmp_path / "dirty.ipynb"
    write_notebook(
        path,
        outputs=[{"output_type": "stream", "name": "stdout", "text": ["a printed token"]}],
        execution_count=3,
    )
    problems = notebook_problems(path)
    assert any("saved output" in problem for problem in problems)
    assert any("execution count" in problem for problem in problems)


def test_committed_notebooks_carry_no_saved_output() -> None:
    problems = [problem for path in tracked_files("*.ipynb") for problem in notebook_problems(path)]
    if problems:
        pytest.fail("clear all outputs before committing:\n" + "\n".join(problems))
