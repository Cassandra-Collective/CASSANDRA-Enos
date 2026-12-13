"""The Colab install script and the notebooks (NFR-07, NFR-12, NFR-17).

None of this runs on Colab. These tests check what can be checked on a CPU:
that the notebooks are well formed and carry no output, that every command
they run exists, and that the install script's decisions are right.
"""

import argparse
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from cassandra_enos import cli
from cassandra_enos.config import Config
from cassandra_enos.device import DeviceInfo, PrecisionMismatchError, resolve_precision
from cassandra_enos.model import estimate_training_memory

from .conftest import REPO

NOTEBOOKS = sorted((REPO / "notebooks").glob("*.ipynb"))
REPOSITORY_URL = "https://github.com/Cassandra-Collective/CASSANDRA-Enos.git"
# Sample values for the variables a notebook passes to its commands.
VARIABLES = {
    "ACCOUNT_LABEL": "member-a",
    "BURN_RATE": "1.71",
    "REVISION": "main",
    "REPOSITORY": REPOSITORY_URL,
    "HOURS": "3",
    "CONFIG": "g1",
    "SEED": "0",
    "RUN": "g1-seed0",
    "STORE": "/content/enos-store",
    "TAKEOVER_FLAG": "--takeover",
    # A sample, not the notebook's own value: that one is read from the notebook.
    "SEGMENT_STEPS": "250",
    "RECORD_DIR": "/content/relay_acceptance",
    "MIXED_ARG": "--mixed accept-mixed",
    "COMPILED_ARG": "--compiled accept-compiled --compiled-relay accept-compiled-relay",
    "TEST": "accept",
    "UNITS_SPENT": "0.0",
    "SMOKE_FLAG": "--smoke",
    "GRID": "repeat",
    "PART": "1",
    "MAX_UNITS": "2.0",
}
PROBE = REPO / "notebooks" / "g0_probe.ipynb"
TURN = REPO / "notebooks" / "relay_turn.ipynb"
ACCEPTANCE = REPO / "notebooks" / "relay_acceptance.ipynb"
TRIAL = REPO / "notebooks" / "repeat_trial.ipynb"
SEED_RUNS = [f"accept-seed{seed}" for seed in range(5)]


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
    assert script.PYTHON == "3.12"


def test_the_install_builds_an_environment_and_touches_nothing_else() -> None:
    """One command: uv builds the 3.12 environment from the lock file."""
    script = load_install_script()
    (sync,) = script.plan()
    assert sync[:2] == ["uv", "sync"]
    assert "--frozen" in sync, "the lock file is installed as it is, and never rewritten"
    assert sync[sync.index("--python") + 1] == "3.12"
    assert sync[sync.index("--group") + 1] == "cuda"
    assert "--no-default-groups" in sync, "no test tools, and not the CPU build of PyTorch"
    # Nothing goes into the runtime's own Python, which is not 3.12 on Colab.
    assert "--system" not in sync
    assert "pip" not in sync


def test_uv_is_not_steered_by_the_runtime_s_settings(tmp_path: Path) -> None:
    script = load_install_script()
    runtime = {
        "PATH": "/usr/bin",
        "HF_TOKEN": "not-a-real-token",
        "UV_SYSTEM_PYTHON": "true",
        "UV_CONSTRAINT": "/somewhere/constraints.txt",
        "UV_BUILD_CONSTRAINT": "/somewhere/build.txt",
        "UV_PROJECT_ENVIRONMENT": "/somewhere/else",
        "VIRTUAL_ENV": "/somewhere/venv",
        "UV_CACHE_DIR": "/cache",
    }
    venv = tmp_path / ".venv"
    environ, dropped = script.uv_environment(runtime, venv)
    assert dropped == [
        "UV_BUILD_CONSTRAINT",
        "UV_CONSTRAINT",
        "UV_PROJECT_ENVIRONMENT",
        "UV_SYSTEM_PYTHON",
        "VIRTUAL_ENV",
    ]
    assert environ == {
        "PATH": "/usr/bin",
        "HF_TOKEN": "not-a-real-token",
        "UV_CACHE_DIR": "/cache",
        "UV_PROJECT_ENVIRONMENT": str(venv),
    }
    assert runtime["UV_PROJECT_ENVIRONMENT"] == "/somewhere/else", "the input is not changed"


def test_the_lock_file_gives_the_environment_pytorch_with_cuda_and_no_test_tools(
    tmp_path: Path,
) -> None:
    """Ask uv what the install's groups hold. Nothing is installed by this test."""
    script = load_install_script()
    (sync,) = script.plan()
    groups = sync[sync.index("--frozen") : sync.index("--python")]
    requirements = tmp_path / "requirements.txt"
    subprocess.run(
        ["uv", "export", *groups, "--no-emit-project", "--no-hashes", "--output-file",
         str(requirements)],
        check=True,
        cwd=REPO,
        capture_output=True,
    )  # fmt: skip
    lines = [
        line
        for line in requirements.read_text().splitlines()
        if "==" in line and not line.startswith((" ", "#"))
    ]
    packages = {line.split("==")[0] for line in lines}
    assert "torch==2.10.0" in lines, "the PyPI build, which includes CUDA on Linux"
    assert not any(line.startswith("torch==2.10.0+cpu") for line in lines)
    assert any(name.startswith("nvidia-") for name in packages)
    assert {"numpy", "safetensors", "tiktoken", "huggingface-hub"} <= packages
    assert not {"pytest", "mypy", "ruff", "pre-commit"} & packages
    assert "cassandra-enos" not in packages, "the project is installed in place by the sync"


def test_the_install_script_dry_run_prints_its_command() -> None:
    result = subprocess.run(
        [sys.executable, str(REPO / "tools" / "colab_install.py"), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Building a Python 3.12 environment with PyTorch 2.10.0" in result.stdout
    assert "+ uv sync --frozen --no-default-groups --group cuda --python 3.12" in result.stdout
    assert "first on PATH" in result.stdout
    assert "--system" not in result.stdout


def run_verification(script: ModuleType, venv: Path, pin: str) -> subprocess.CompletedProcess[str]:
    """The check the install runs at its end, here with the tests' own Python."""
    return subprocess.run(
        [sys.executable, "-c", script._VERIFY, str(venv), str(REPO), pin],
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_install_s_last_check_passes_on_the_environment_the_tests_run_in() -> None:
    script = load_install_script()
    result = run_verification(script, Path(sys.prefix), "2.10.0")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "python 3.12" in result.stdout
    assert "torch 2.10.0" in result.stdout
    assert "WRONG" not in result.stdout


def test_the_install_s_last_check_fails_on_the_wrong_pytorch_or_the_wrong_place(
    tmp_path: Path,
) -> None:
    script = load_install_script()
    other_pin = run_verification(script, Path(sys.prefix), "9.9.9")
    assert other_pin.returncode == 1
    assert "WRONG: PyTorch is 2.10.0" in other_pin.stdout
    # PyTorch that is importable but lives outside the environment just built,
    # as it would be if the runtime's own packages leaked in.
    elsewhere = run_verification(script, tmp_path, "2.10.0")
    assert elsewhere.returncode == 1
    assert "WRONG: PyTorch was loaded from outside the environment" in elsewhere.stdout


def test_an_environment_keeps_its_commands_where_the_platform_puts_them(tmp_path: Path) -> None:
    script = load_install_script()
    folder = "Scripts" if os.name == "nt" else "bin"
    assert script.bin_dir(tmp_path) == tmp_path / folder
    assert script.venv_python(tmp_path).parent == tmp_path / folder


# The notebooks


def test_the_notebooks_exist() -> None:
    assert REPO / "notebooks" / "g0_benchmark.ipynb" in NOTEBOOKS
    assert PROBE in NOTEBOOKS
    assert TURN in NOTEBOOKS
    assert ACCEPTANCE in NOTEBOOKS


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
    # The install builds the project's Python 3.12 environment. The lines after
    # it put that environment first on PATH, so every `!enos` line runs in it.
    install = lines.index("!python tools/colab_install.py")
    after = [line for line in lines[install + 1 :] if line and not line.startswith("#")]
    assert after[:5] == [
        "import os",
        'VENV_BIN = "/content/CASSANDRA-Enos/.venv/bin"',
        'if VENV_BIN not in os.environ["PATH"].split(":"):',
        '    os.environ["PATH"] = VENV_BIN + ":" + os.environ["PATH"]',
        "!python --version",
    ]
    assert install < min(i for i, line in enumerate(lines) if line.startswith("!enos"))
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


def enos_commands(notebook: Path) -> list[argparse.Namespace]:
    """Every ``!enos`` line of a notebook, parsed by the real command line."""
    parser = cli.build_parser()
    parsed = []
    for line in code_lines(notebook):
        if line.startswith("!enos "):
            filled = re.sub(r"\{(\w+)\}", lambda match: VARIABLES[match.group(1)], line[1:])
            parsed.append(parser.parse_args(shlex.split(filled)[1:]))
    return parsed


def code_cells(notebook: Path) -> list[list[str]]:
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    return [
        [line.rstrip("\n") for line in cell["source"]]
        for cell in cells
        if cell["cell_type"] == "code"
    ]


# The card check (the owner's decision of 5 December 2026)


def card_check(notebook: Path) -> list[str]:
    """The lines of a notebook's card check: from its comment to the end of the cell."""
    (cell,) = [cell for cell in code_cells(notebook) if any("EXPECT_GPU =" in x for x in cell)]
    start = next(i for i, line in enumerate(cell) if line.startswith("# The card check."))
    return cell[start:]


def run_card_check(
    notebook: Path, monkeypatch: pytest.MonkeyPatch, chosen: str, connected: str | None
) -> None:
    """Execute the check as the notebook would, with a stand-in for nvidia-smi."""
    import shutil

    monkeypatch.setattr(shutil, "which", lambda name: None if connected is None else name)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, f"{connected}\n", ""),
    )
    namespace = {"EXPECT_GPU": chosen, "re": re, "shutil": shutil, "subprocess": subprocess}
    exec("\n".join(card_check(notebook)), namespace)


@pytest.mark.parametrize("notebook", [PROBE, TURN, ACCEPTANCE, TRIAL], ids=lambda path: path.name)
def test_a_notebook_stops_when_colab_connected_another_card(
    notebook: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Colab connects an L4 when the chosen card is not available, and charges for it.

    The check is the first code cell, before the install, and its setting is
    empty until the member fills it in.
    """
    cells = code_cells(notebook)
    assert any(line.startswith("# The card check.") for line in cells[0])
    assert 'EXPECT_GPU = ""' in cells[0]
    assert not any(line.startswith(("!", "%")) for line in cells[0]), "it installs nothing"

    # The cards as Colab named them on 5 December 2026, and the chosen card.
    for chosen, connected in (
        ("L4", "NVIDIA L4"),
        ("l4", "NVIDIA L4"),
        ("T4", "Tesla T4"),
        ("A100", "NVIDIA A100-SXM4-40GB"),
        ("RTX PRO 6000", "NVIDIA RTX PRO 6000 Blackwell Server Edition"),
    ):
        run_card_check(notebook, monkeypatch, chosen, connected)
        assert f"This runtime's GPU: {connected}" in capsys.readouterr().out

    refused: tuple[tuple[str, str | None], ...] = (
        # What happened on 5 December 2026: an L4 in place of the A100 and of the G4.
        ("A100", "NVIDIA L4"),
        ("RTX PRO 6000", "NVIDIA L4"),
        ("L4", "Tesla T4"),
        # A name that only contains the chosen one is another card.
        ("L4", "NVIDIA L40S"),
        # No GPU at all.
        ("L4", None),
        ("L4", ""),
    )
    for chosen, missing in refused:
        with pytest.raises(AssertionError, match="Disconnect and delete this runtime now"):
            run_card_check(notebook, monkeypatch, chosen, missing)
    with pytest.raises(AssertionError, match="Set EXPECT_GPU"):
        run_card_check(notebook, monkeypatch, "", "NVIDIA L4")


# The relay notebooks (NFR-12, FR-RLY-16, FR-RLY-17)


def test_the_turn_notebook_takes_one_turn_with_one_command() -> None:
    """NFR-12: one notebook, one command."""
    commands = enos_commands(TURN)
    trains = [command for command in commands if command.command == "train"]
    assert len(trains) == 1
    (train,) = trains
    assert (train.config, train.seed, train.run) == ("g1", 0, "g1-seed0")
    assert (train.account, train.burn_rate, train.hours) == ("member-a", 1.71, 3.0)
    assert train.takeover, "the takeover setting reaches the command"
    assert not train.allow_dirty, "a notebook never overrides a check"
    assert not train.allow_code_change
    assert not train.allow_torch_change
    assert not train.resume_after_non_finite
    # Everything else the notebook runs only looks.
    assert {(c.command, getattr(c, "relay_command", None)) for c in commands} == {
        ("train", None),
        ("relay", "status"),
    }


def test_the_turn_notebook_names_the_store_once_for_every_command() -> None:
    lines = code_lines(TURN)
    assert "%env ENOS_STORE={STORE}" in lines
    assert not any("--store" in line for line in lines)
    assert lines.index("%env ENOS_STORE={STORE}") < next(
        index for index, line in enumerate(lines) if line.startswith("!enos train")
    )
    # A turn refuses uncommitted code, so the notebook shows the checkout's state first.
    assert "!git status --porcelain" in lines
    assert 'TAKEOVER_FLAG = "--takeover" if TAKEOVER else ""' in lines
    assert 'RUN = f"{CONFIG}-seed{SEED}"' in lines


def test_the_acceptance_notebook_trains_the_runs_the_test_is_made_of() -> None:
    """Five seeds, the same seed again, a relay, the two compiled runs, and the
    optional mixed relay (FR-RLY-16, 17)."""
    trains = [c for c in enos_commands(ACCEPTANCE) if c.command == "train"]
    assert all(c.config == "accept" for c in trains)
    assert all(not (c.takeover or c.allow_dirty or c.allow_code_change) for c in trains)
    by_run = {c.run: c for c in trains}
    others = ["accept-repeat", "accept-compiled", "accept-relay", "accept-compiled-relay"]
    assert list(by_run) == [*SEED_RUNS, *others, "accept-mixed"]
    assert [by_run[run].seed for run in SEED_RUNS] == [0, 1, 2, 3, 4]
    assert all(by_run[run].seed == 0 for run in (*others, "accept-mixed"))
    # The uninterrupted runs have no step limit; a relay segment is a quarter of the run.
    uninterrupted = (*SEED_RUNS, "accept-repeat", "accept-compiled")
    assert all(by_run[run].max_steps is None for run in uninterrupted)
    relays = ("accept-relay", "accept-compiled-relay", "accept-mixed")
    assert all(by_run[run].max_steps == 250 for run in relays)
    # torch.compile for the two compiled runs and for nothing else: the runs that
    # set and use the tolerance must be plain, or the comparison refuses them.
    compiled = {run for run, command in by_run.items() if command.compile}
    assert compiled == {"accept-compiled", "accept-compiled-relay"}
    # The notebook's own value is a quarter of the config's steps. Whoever changes
    # one must change the other in the same commit.
    (setting,) = [line for line in code_lines(ACCEPTANCE) if line.startswith("SEGMENT_STEPS =")]
    assert 4 * int(setting.split("=")[1]) == Config.named("accept").train.total_steps


def test_the_acceptance_notebook_evaluates_and_compares_exactly_those_runs() -> None:
    commands = enos_commands(ACCEPTANCE)
    evaluated = {c.run: c.seed for c in commands if c.command == "eval"}
    trained = {c.run: c.seed for c in commands if c.command == "train"}
    assert evaluated == trained, "every run is evaluated, with its own seed"

    (accept,) = [c for c in commands if getattr(c, "relay_command", None) == "accept"]
    assert accept.seeds == SEED_RUNS
    assert (accept.relay, accept.mixed, accept.repeat) == (
        "accept-relay",
        "accept-mixed",
        "accept-repeat",
    )
    assert (accept.compiled, accept.compiled_relay) == (
        "accept-compiled",
        "accept-compiled-relay",
    )
    # The record is written outside the checkout, which must stay clean.
    assert accept.out_dir == "/content/relay_acceptance"
    lines = code_lines(ACCEPTANCE)
    # The mixed relay is not required, and is left out unless it was run.
    assert "MIXED = False" in lines
    assert 'MIXED_ARG = f"--mixed {TEST}-mixed" if MIXED else ""' in lines
    # The compiled runs are part of the test unless they could not be made.
    assert "COMPILED = True" in lines
    both = "--compiled {TEST}-compiled --compiled-relay {TEST}-compiled-relay"
    assert f'    f"{both}" if COMPILED else ""' in lines


def test_a_test_that_must_be_started_again_gets_new_run_names() -> None:
    """An interrupted uninterrupted run cannot be used, and nothing deletes a run."""
    lines = code_lines(ACCEPTANCE)
    assert 'TEST = "accept"' in lines
    named = [line for line in lines if line.startswith("!enos") and "--run" in line]
    assert len(named) == 26
    assert all("--run {TEST}-" in line for line in named), "every run carries the test's name"
    (accept,) = [line for line in lines if line.startswith("!enos relay accept")]
    assert "accept-" not in accept, "the comparison names its runs by the test's name too"
    assert accept.count("{TEST}-") == 7

    # With another name, every command still parses and names another set of runs.
    again = dict(
        VARIABLES,
        TEST="accept2",
        MIXED_ARG="--mixed accept2-mixed",
        COMPILED_ARG="--compiled accept2-compiled --compiled-relay accept2-compiled-relay",
    )
    parser = cli.build_parser()
    runs: set[str] = set()
    for line in lines:
        if line.startswith("!enos "):
            filled = re.sub(r"\{(\w+)\}", lambda match: again[match.group(1)], line[1:])
            arguments = parser.parse_args(shlex.split(filled)[1:])
            runs.update(getattr(arguments, "seeds", None) or [])
            for name in ("run", "compiled", "compiled_relay", "mixed"):
                if getattr(arguments, name, None):
                    runs.add(getattr(arguments, name))
    assert len(runs) == 10
    assert all(run.startswith("accept2-") for run in runs)


def test_each_part_of_the_acceptance_notebook_refuses_to_run_as_another_part() -> None:
    """A member on the relay part must not be able to start the six seed runs."""
    guarded = {}
    for cell in code_cells(ACCEPTANCE):
        if any(
            line.startswith(("!enos train", "!enos eval", "!enos relay accept")) for line in cell
        ):
            match = re.fullmatch(r'assert PART == "(\w+)", ".*"', cell[0])
            assert match, f"a cell that changes the store starts with its guard: {cell[0]}"
            guarded[match.group(1)] = cell
    assert list(guarded) == ["seeds", "relay", "compiled", "mixed", "compare"]
    assert sum(line.startswith("!enos train") for line in guarded["seeds"]) == 7
    for part in ("relay", "compiled", "mixed"):
        assert sum(line.startswith("!enos train") for line in guarded[part]) == 1
    # Every part the settings cell accepts has its cell, and no other is accepted.
    (parts,) = [line for line in code_lines(ACCEPTANCE) if line.startswith("PARTS = ")]
    assert set(re.findall(r'"(\w+)"', parts)) == {"check", *guarded}
    assert not any(line.startswith("!enos train") for line in guarded["compare"])


def test_the_acceptance_notebook_needs_one_full_commit_for_every_run() -> None:
    """A branch that moves during the test would make the comparison refuse."""
    lines = code_lines(ACCEPTANCE)
    assert 'REVISION = ""' in lines
    assert any("len(REVISION) == 40" in line for line in lines)
    assert "!git checkout" not in "\n".join(lines) or "{REVISION}" in "\n".join(lines)


@pytest.mark.parametrize("notebook", [TURN, ACCEPTANCE, PROBE, TRIAL], ids=lambda path: path.name)
def test_a_notebook_with_a_store_hands_the_token_on_without_showing_it(notebook: Path) -> None:
    """NFR-07: the token goes from Colab's secrets to the environment, and nowhere else."""
    lines = [line.strip() for line in code_lines(notebook)]
    handover = 'os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")'
    assert handover in lines
    assert lines.index(handover) < next(
        i for i, line in enumerate(lines) if line.startswith("!enos")
    )
    # Only for the team's store: a folder needs no token.
    assert 'if STORE.startswith("hf:"):' in lines

    mentions = [line for line in lines if "HF_TOKEN" in line and not line.startswith("#")]
    assert mentions == [handover], "the token is named in one place only"
    for line in lines:
        assert "--token" not in line
        if line.startswith("%env"):
            assert line == "%env ENOS_STORE={STORE}", "%env prints what it sets"
    assert not any(line.startswith("print") and "environ" in line for line in lines)
    assert 'STORE = "hf:cassandra-collective/enos-checkpoints"' in lines


@pytest.mark.parametrize("notebook", [TURN, ACCEPTANCE, PROBE, TRIAL], ids=lambda path: path.name)
def test_a_notebook_with_a_store_turns_off_the_upload_progress_lines(notebook: Path) -> None:
    """Colab keeps a cell's last 5,000 lines; upload progress lines pushed out a turn's report.

    Seen on 13 December 2026: in the rehearsal's first session every step line and
    every validation line before step 1,500 was cut from the page.
    """
    lines = [line.strip() for line in code_lines(notebook)]
    switch = 'os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"'
    assert switch in lines
    assert lines.index(switch) < next(i for i, line in enumerate(lines) if line.startswith("!enos"))


def test_the_variable_the_notebooks_set_silences_the_upload_progress_lines() -> None:
    """The bars of the client's upload reporter obey the variable, in the pinned client."""
    probe = (
        "import contextlib, io\n"
        "buffer = io.StringIO()\n"
        "with contextlib.redirect_stderr(buffer):\n"
        "    from huggingface_hub.utils._xet_progress_reporting import XetUploadProgressReporter\n"
        "    reporter = XetUploadProgressReporter()\n"
        "bars = (reporter.data_processing_bar, reporter.upload_bar)\n"
        "print(*(bar.disable for bar in bars), len(buffer.getvalue()))\n"
    )
    env = {**os.environ, "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, env=env, check=True
    )
    assert result.stdout.split() == ["True", "True", "0"]


def test_the_acceptance_notebook_can_try_the_store_before_anything_is_trained() -> None:
    cells = code_cells(ACCEPTANCE)
    check = next(cell for cell in cells if any("check-store" in line for line in cell))
    assert re.fullmatch(r'assert PART == "check", ".*"', check[0])
    assert check[1:] == ["!enos relay check-store --size-mb 256"]
    assert "--compact" not in check[1], "squashing the history is never done unasked"
    first_training = next(
        index for index, cell in enumerate(cells) if any("enos train" in line for line in cell)
    )
    assert cells.index(check) < first_training
    (command,) = [
        c for c in enos_commands(ACCEPTANCE) if getattr(c, "relay_command", "") == "check-store"
    ]
    assert (command.size_mb, command.compact) == (256.0, False)


def test_the_acceptance_config_is_ready_and_fits_what_the_test_needs() -> None:
    config = Config.named("accept")
    config.require_ready()
    assert config.meta.gate == "", "the acceptance test is what lets gate runs start"
    assert (config.model.depth, config.model.width, config.model.context_length) == (12, 768, 1024)
    assert config.model == Config.named("bench").model, "the benchmark model"
    # An L4 and an A100 train the same config: bf16, and no mixing of precisions.
    assert (config.train.precision, config.train.allow_mixed_precision) == ("bf16", False)
    assert config.train.total_steps % 4 == 0
    assert config.eval.val_interval > 0
    assert config.train.total_steps % config.eval.val_interval == 0
    # Checkpoints are written during a run of about ten minutes, not only at its end.
    assert config.relay.checkpoint_interval_minutes <= 5

    memory = estimate_training_memory(config, "bf16")
    assert memory.total < 22.5e9, "the uncalibrated estimate is within an L4"
    t4 = DeviceInfo("cuda", "Tesla T4", "T4", 15 * 10**9, ("fp16", "fp32"))
    with pytest.raises(PrecisionMismatchError):
        resolve_precision("bf16", t4, allow_mixed=config.train.allow_mixed_precision)


def test_the_probe_notebook_runs_everything_from_one_cell_with_one_command() -> None:
    """Gate G0: one entry point, and one notebook cell that runs everything."""
    cells = code_cells(PROBE)
    running = [cell for cell in cells if any(line.startswith("!enos") for line in cell)]
    assert len(running) == 1
    (cell,) = running
    # The same cell gets the code, installs it and hands the token on.
    assert "!python tools/colab_install.py" in cell
    assert 'os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")' in [line.strip() for line in cell]
    (command,) = enos_commands(PROBE)
    assert command.handler.__name__ == "_probe"
    # The card decides the plan. The notebook names neither a grid nor a budget
    # of its own, so the command's own limits apply: its time target and 8 units.
    assert command.grid == "auto"
    assert command.minutes is None
    assert command.max_units == 8.0
    assert command.account == "member-a"
    # The rate Colab shows goes into every line of the results file.
    assert command.burn_rate == 1.71
    assert command.units_spent == 0.0
    assert command.redo is False
    assert command.past_first_contact is False
    assert command.allow_dirty is False
    lines = code_lines(PROBE)
    # A smoke run is asked for by one setting, and measures nothing.
    assert "SMOKE = False" in lines
    assert 'SMOKE_FLAG = "--smoke" if SMOKE else ""' in lines
    assert "BURN_RATE = 0.0" in lines
    assert any("SMOKE or BURN_RATE > 0" in line for line in lines)
    # The results file a session leaves is offered for download.
    assert 'files.download("/content/CASSANDRA-Enos/local/probe/g0/results.jsonl")' in lines


def test_the_trial_notebook_runs_one_part_and_can_end_its_own_runtime() -> None:
    """The trial of deterministic mode: one command a session, and an end that waits for nobody."""
    cells = code_cells(TRIAL)
    (command,) = enos_commands(TRIAL)
    assert command.handler.__name__ == "_probe"
    # Its own results file, so G0's is untouched, and a limit of its own.
    assert (command.grid, command.part, command.name) == ("repeat", 1, "repeat")
    assert command.max_units == 2.0
    assert command.redo is False
    assert command.allow_dirty is False
    lines = code_lines(TRIAL)
    # The part is unset until it is filled in, and nothing runs without it.
    assert "PART = 0" in lines
    assert any(line.startswith("assert PART in (1, 2)") for line in lines)
    # A smoke run is asked for by one setting and is another plan.
    assert "SMOKE = False" in lines
    assert 'GRID = "repeat-smoke" if SMOKE else "repeat"' in lines
    assert any("SMOKE or BURN_RATE > 0" in line for line in lines)
    assert 'RESULTS_FILE = "/content/CASSANDRA-Enos/local/probe/repeat/results.jsonl"' in lines
    # Both sessions run one commit: a state names its commit, so a branch is refused.
    assert 'REVISION = ""' in lines
    assert any(line.startswith("assert len(REVISION) == 40") for line in lines)
    # The cell before the last one cannot stop the notebook on a missing file,
    # which would leave the runtime connected.
    download = [line.strip() for line in cells[-2]]
    assert "if Path(RESULTS_FILE).exists():" in download
    assert "files.download(RESULTS_FILE)" in download
    assert download.index("if Path(RESULTS_FILE).exists():") < download.index(
        "files.download(RESULTS_FILE)"
    )
    # The runtime is ended by the last cell, after everything else, and only when asked.
    assert "END_RUNTIME = False" in lines
    assert [line.strip() for line in cells[-1]] == [
        "if END_RUNTIME:",
        "from google.colab import runtime",
        "",
        "runtime.unassign()",
    ]
    assert not any("unassign" in line for cell in cells[:-1] for line in cell)


def test_the_benchmark_notebook_runs_both_passes() -> None:
    commands = [
        line
        for line in code_lines(REPO / "notebooks" / "g0_benchmark.ipynb")
        if "enos bench" in line
    ]
    assert len(commands) == 2
    assert sum("--compile" in command for command in commands) == 1
