"""Build the project's own Python 3.12 environment in a Colab runtime.

Run from the repository root, in a notebook cell, with the runtime's own
Python:

    !python tools/colab_install.py

Cassandra Enos runs on Python 3.12 only (SRS OI-10), and a Colab runtime is
Python 3.13 (seen on 5 December 2026). So this script does not install into
the runtime's Python. It has uv create a Python 3.12 environment in ``.venv``
inside the checkout, with exactly what ``uv.lock`` names: the pinned PyTorch
with CUDA, the other locked dependencies, and the project itself in place, so
the ``enos`` command reads its code commit from this checkout.

The notebook then puts ``.venv/bin`` first on the session's PATH, so every
``!enos`` line runs in that environment. This script cannot do that itself: it
runs in a child process, and a child cannot change its parent's PATH.

Before it finishes, the script starts the new environment's own Python and
checks what it finds there: Python 3.12, the pinned PyTorch, and both PyTorch
and the project loaded from where they should be. It fails if any is wrong.

This script uses only the standard library, because it runs before anything
is installed, on whatever Python the runtime has.

**Not yet run on Colab in this form.** An earlier form, which installed into
the runtime's Python 3.13, ran there once, on 5 December 2026. Everything
below has run only on a Windows laptop, where uv built the environment with
the CPU build of the same PyTorch version.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Mapping
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# The one Python the project runs on (SRS OI-10).
PYTHON = "3.12"
# uv settings from the environment that only say where uv keeps its own files.
# Every other UV_ variable is ignored: the lock file decides what is
# installed, not the settings a runtime happens to carry.
KEPT_UV_VARIABLES = frozenset({"UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR"})


def pinned_torch(pyproject: Path = REPO / "pyproject.toml") -> str:
    """The exact PyTorch version the project is pinned to."""
    with pyproject.open("rb") as handle:
        groups = tomllib.load(handle)["dependency-groups"]
    (requirement,) = groups["cuda"]
    name, separator, version = requirement.partition("==")
    if name != "torch" or not separator or not version:
        raise SystemExit(f"unexpected PyTorch requirement in pyproject.toml: {requirement!r}")
    return version


def bin_dir(venv: Path) -> Path:
    """Where an environment keeps its commands: ``bin``, or ``Scripts`` on Windows."""
    return venv / ("Scripts" if os.name == "nt" else "bin")


def venv_python(venv: Path) -> Path:
    return bin_dir(venv) / ("python.exe" if os.name == "nt" else "python")


def uv_environment(environ: Mapping[str, str], venv: Path) -> tuple[dict[str, str], list[str]]:
    """The environment uv runs in, and the names of the variables left out.

    A variable that would point uv at another environment or change what it
    installs is dropped. ``UV_PROJECT_ENVIRONMENT`` names the one to build.
    """
    dropped = sorted(
        name
        for name in environ
        if (name.startswith("UV_") and name not in KEPT_UV_VARIABLES) or name == "VIRTUAL_ENV"
    )
    kept = {name: value for name, value in environ.items() if name not in dropped}
    kept["UV_PROJECT_ENVIRONMENT"] = str(venv)
    return kept, dropped


def plan() -> list[list[str]]:
    """The commands to run, in order."""
    return [
        # Only the `cuda` group: the pinned PyTorch from PyPI, which includes
        # CUDA on Linux. The default groups (tests, linters, the CPU build of
        # PyTorch) are left out. --frozen installs what uv.lock says and
        # never rewrites it, so the checkout stays clean.
        [
            "uv", "sync", "--frozen", "--no-default-groups", "--group", "cuda",
            "--python", PYTHON,
        ],
    ]  # fmt: skip


def ensure_uv(dry_run: bool) -> None:
    if shutil.which("uv") is not None:
        return
    command = [sys.executable, "-m", "pip", "install", "--quiet", "uv"]
    print("+", " ".join(command), flush=True)
    if not dry_run:
        subprocess.run(command, check=True)


# Run by the new environment's own Python. It prints what is there and exits
# with an error when the environment is not the one the project asks for.
_VERIFY = """
import sys
from pathlib import Path

import torch

import cassandra_enos

venv, repo, pin = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3]
print("python", sys.version.split()[0], sys.executable)
print("cassandra-enos", cassandra_enos.__version__)
print("torch", torch.__version__)
print("GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
problems = []
if sys.version_info[:2] != (3, 12):
    problems.append("the environment's Python is not 3.12")
if torch.__version__.split("+")[0] != pin:
    problems.append(f"PyTorch is {torch.__version__}, and the pin is {pin}")
if venv not in Path(torch.__file__).resolve().parents:
    problems.append(f"PyTorch was loaded from outside the environment: {torch.__file__}")
if repo not in Path(cassandra_enos.__file__).resolve().parents:
    problems.append(f"the project was loaded from outside this checkout: {cassandra_enos.__file__}")
for problem in problems:
    print("WRONG:", problem)
sys.exit(1 if problems else 0)
"""


def verify(venv: Path, pinned: str, environ: Mapping[str, str]) -> None:
    """Start the environment's Python and check what it loads. Raises if anything is wrong."""
    subprocess.run(
        [str(venv_python(venv)), "-c", _VERIFY, str(venv), str(REPO), pinned],
        check=True,
        env=dict(environ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="print the commands only")
    parser.add_argument(
        "--venv",
        type=Path,
        default=REPO / ".venv",
        help="where to build the environment (default: .venv in the checkout)",
    )
    args = parser.parse_args()
    venv: Path = args.venv.resolve()

    pinned = pinned_torch()
    print(
        f"This runtime's Python is {sys.version.split()[0]}. Building a Python {PYTHON} "
        f"environment with PyTorch {pinned} in {venv}."
    )
    ensure_uv(args.dry_run)
    environ, dropped = uv_environment(os.environ, venv)
    if dropped:
        print("Ignoring these settings of the runtime:", ", ".join(dropped))
    for command in plan():
        print("+", " ".join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True, cwd=REPO, env=environ)
    if not args.dry_run:
        verify(venv, pinned, os.environ)
    print(
        f"\nThe environment is ready. `enos` runs from it once {bin_dir(venv)} is first on "
        "PATH; the notebook's next lines do that."
    )


if __name__ == "__main__":
    main()
