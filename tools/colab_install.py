"""Install Cassandra Enos into a Colab runtime from a clone of the repository.

Run from the repository root, in a notebook cell:

    !python tools/colab_install.py

PyTorch is pinned exactly (SRS OI-10). Colab already ships a PyTorch build, so
this script installs the pinned version only when the runtime's version
differs. Every other dependency is installed at the version in ``uv.lock``,
and the project itself is installed in place, so the ``enos`` command reads
its code commit from this checkout.

This script uses only the standard library, because it runs before anything
is installed. It has run on a real Colab runtime once, on 5 December 2026: a
T4 runtime with Python 3.13.16 and PyTorch 2.14.1, where it installed the
pin. It does not check the Python version, and uv does not refuse a newer
one than the project asks for.
"""

import argparse
import importlib.metadata
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def pinned_torch(pyproject: Path = REPO / "pyproject.toml") -> str:
    """The exact PyTorch version the project is pinned to."""
    with pyproject.open("rb") as handle:
        groups = tomllib.load(handle)["dependency-groups"]
    (requirement,) = groups["cuda"]
    name, separator, version = requirement.partition("==")
    if name != "torch" or not separator or not version:
        raise SystemExit(f"unexpected PyTorch requirement in pyproject.toml: {requirement!r}")
    return version


def installed_torch() -> str | None:
    """The installed PyTorch version without its build suffix, or None."""
    try:
        return importlib.metadata.version("torch").split("+")[0]
    except importlib.metadata.PackageNotFoundError:
        return None


def plan(installed: str | None, pinned: str, requirements: Path) -> list[list[str]]:
    """The commands to run, in order."""
    commands: list[list[str]] = []
    if installed != pinned:
        # The standard PyPI build of PyTorch for Linux includes CUDA.
        commands.append(["uv", "pip", "install", "--system", f"torch=={pinned}"])
    commands += [
        # Every locked dependency except PyTorch and the project itself.
        [
            "uv", "export", "--frozen", "--no-default-groups", "--no-emit-project",
            "--no-hashes", "--output-file", str(requirements),
        ],
        ["uv", "pip", "install", "--system", "--requirements", str(requirements)],
        ["uv", "pip", "install", "--system", "--no-deps", "--editable", str(REPO)],
    ]  # fmt: skip
    return commands


def ensure_uv(dry_run: bool) -> None:
    if shutil.which("uv") is not None:
        return
    command = [sys.executable, "-m", "pip", "install", "--quiet", "uv"]
    print("+", " ".join(command), flush=True)
    if not dry_run:
        subprocess.run(command, check=True)


def report() -> None:
    """Print what the runtime ended up with, in a fresh interpreter."""
    code = (
        "import torch, cassandra_enos\n"
        "print('cassandra-enos', cassandra_enos.__version__)\n"
        "print('torch', torch.__version__)\n"
        "print('GPU', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="print the commands only")
    args = parser.parse_args()

    pinned = pinned_torch()
    installed = installed_torch()
    if installed == pinned:
        print(f"PyTorch {installed} is already installed and matches the pin.")
    else:
        print(f"PyTorch is {installed or 'not installed'}; the pin is {pinned}. Installing it.")

    ensure_uv(args.dry_run)
    requirements = Path(tempfile.gettempdir()) / "cassandra-enos-requirements.txt"
    for command in plan(installed, pinned, requirements):
        print("+", " ".join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True, cwd=REPO)
    if not args.dry_run:
        report()


if __name__ == "__main__":
    main()
