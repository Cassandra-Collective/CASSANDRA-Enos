"""Which code is running: the commit and whether the checkout is clean.

A run is defined by a config, a seed and a code commit (FR-TRN-06). The
commit is read from the git checkout the package runs from, which is why the
project is always run from a clone and never from a published wheel.
"""

import subprocess
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

UNKNOWN_COMMIT = "unknown"
# What can change a training result: the code, and what it is built on.
# These two are compared whole between two commits.
RESULT_PATHS = ("src", "uv.lock")
PYPROJECT = "pyproject.toml"
# The parts of pyproject.toml that decide what is installed and built. The
# rest of the file sets up the linter, the type checker and the tests, which
# cannot change a result.
PYPROJECT_RESULT_KEYS: tuple[tuple[str, ...], ...] = (
    ("project", "dependencies"),
    ("project", "optional-dependencies"),
    ("project", "requires-python"),
    ("dependency-groups",),
    ("tool", "uv"),
    ("tool", "hatch"),
    ("build-system",),
)


class ProvenanceError(RuntimeError):
    """The code commit could not be established."""


class UncommittedChangesError(ProvenanceError):
    """The checkout has uncommitted changes and no override was given."""


@dataclass(frozen=True)
class CodeState:
    commit: str
    dirty: bool
    dirty_paths: tuple[str, ...] = ()

    @property
    def is_known(self) -> bool:
        return self.commit != UNKNOWN_COMMIT


def repo_root() -> Path:
    """The checkout that holds this package (``src/cassandra_enos`` is two levels down)."""
    return Path(__file__).resolve().parents[2]


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise ProvenanceError(f"git {' '.join(args)} failed in {root}: {result.stderr.strip()}")
    return result.stdout


def read_code_state(root: Path | None = None) -> CodeState:
    """The commit of the checkout at ``root`` and its uncommitted paths.

    Untracked files count as uncommitted, because a new module can change a
    result as much as an edit to an existing one. Ignored files do not count.
    """
    root = root or repo_root()
    try:
        commit = _git(root, "rev-parse", "HEAD").strip()
        status = _git(root, "status", "--porcelain", "--untracked-files=all")
    except FileNotFoundError as error:
        raise ProvenanceError("git is not installed") from error
    paths = tuple(line[3:] for line in status.splitlines() if line.strip())
    return CodeState(commit=commit, dirty=bool(paths), dirty_paths=paths)


def require_clean(state: CodeState, *, allow_dirty: bool) -> bool:
    """Refuse uncommitted code unless overridden (FR-TRN-06).

    Returns True when the override was used, so the caller can record it.
    """
    if not state.dirty:
        return False
    if allow_dirty:
        return True
    shown = ", ".join(state.dirty_paths[:5])
    more = "" if len(state.dirty_paths) <= 5 else f" and {len(state.dirty_paths) - 5} more"
    raise UncommittedChangesError(
        "refusing to start a run with uncommitted code changes "
        f"({shown}{more}). Commit them, or pass the explicit override, which is recorded."
    )


def commit_of_path(path: Path, root: Path | None = None) -> str:
    """The last commit that changed ``path``. Empty if the path was never committed."""
    root = root or repo_root()
    return _git(root, "log", "-1", "--format=%H", "--", str(path)).strip()


def is_ancestor(ancestor: str, descendant: str, root: Path | None = None) -> bool:
    """Whether ``ancestor`` is ``descendant`` or one of its ancestors."""
    root = root or repo_root()
    result = subprocess.run(
        ["git", "-C", str(root), "merge-base", "--is-ancestor", ancestor, descendant],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode not in (0, 1):
        raise ProvenanceError(f"git merge-base failed: {result.stderr.strip()}")
    return result.returncode == 0


def paths_differ(
    old: str, new: str, paths: Sequence[str] = RESULT_PATHS, root: Path | None = None
) -> bool:
    """Whether anything under ``paths`` differs between two commits.

    Raises ``ProvenanceError`` if either commit is not in this checkout, for
    instance one that was never pushed, or a shallow clone.
    """
    root = root or repo_root()
    result = subprocess.run(
        ["git", "-C", str(root), "diff", "--quiet", old, new, "--", *paths],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode not in (0, 1):
        raise ProvenanceError(
            f"cannot compare commit {old[:12]} with {new[:12]}: {result.stderr.strip()}"
        )
    return result.returncode == 1


def _pyproject_view(commit: str, root: Path) -> Any:
    """What ``pyproject.toml`` at ``commit`` says about installing and building.

    A file that is missing gives None. A file that is not valid TOML gives its
    text, so it equals only the very same text.
    """
    result = subprocess.run(
        ["git", "-C", str(root), "show", f"{commit}:{PYPROJECT}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    try:
        data = tomllib.loads(result.stdout)
    except tomllib.TOMLDecodeError:
        return result.stdout
    view: dict[str, Any] = {}
    for keys in PYPROJECT_RESULT_KEYS:
        value: Any = data
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        if value is not None:
            view[".".join(keys)] = value
    return view


def result_code_differs(old: str, new: str, root: Path | None = None) -> bool:
    """Whether the code that affects results differs between two commits.

    That is: anything under ``src/``, anything in ``uv.lock``, or the parts
    of ``pyproject.toml`` that decide what is installed and built. A change
    to a document, a test, a notebook, the benchmark log, or a linter
    setting does not count.

    Raises ``ProvenanceError`` if either commit is not in this checkout.
    """
    root = root or repo_root()
    if paths_differ(old, new, RESULT_PATHS, root):
        return True
    return bool(_pyproject_view(old, root) != _pyproject_view(new, root))
