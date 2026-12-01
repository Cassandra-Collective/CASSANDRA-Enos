"""Pass lines: the registered threshold a gate result is judged against (FR-EVL-05).

A pass line is a TOML file committed to the repository before the gate run
starts. A result record names the commit that registered it, and that commit
must be the run's commit or one of its ancestors.
"""

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cassandra_enos.provenance import commit_of_path, is_ancestor, read_code_state, repo_root

DIRECTIONS = ("<=", "<", ">=", ">")


class PassLineError(ValueError):
    """A pass line is invalid or was not registered before the run."""


@dataclass(frozen=True)
class PassLine:
    gate: str
    metric: str
    threshold: float
    # How a value is compared with the threshold to pass: value <direction> threshold.
    direction: str
    # For validation loss: the split the line is measured on. Empty if not applicable.
    val_split_checksum: str = ""
    # For graded answers: how an answer is graded. Empty if not applicable.
    grading_method: str = ""
    description: str = ""

    def passes(self, value: float) -> bool:
        if self.direction == "<=":
            return value <= self.threshold
        if self.direction == "<":
            return value < self.threshold
        if self.direction == ">=":
            return value >= self.threshold
        return value > self.threshold


def parse_pass_line(data: dict[str, Any]) -> PassLine:
    known = {
        "gate", "metric", "threshold", "direction",
        "val_split_checksum", "grading_method", "description",
    }  # fmt: skip
    unknown = sorted(set(data) - known)
    if unknown:
        raise PassLineError(f"unknown pass-line field(s): {', '.join(unknown)}")
    for key in ("gate", "metric", "direction"):
        if not isinstance(data.get(key), str) or not data[key]:
            raise PassLineError(f"a pass line needs {key!r}")
    threshold = data.get("threshold")
    if isinstance(threshold, bool) or not isinstance(threshold, int | float):
        raise PassLineError("a pass line needs a numeric threshold")
    if data["direction"] not in DIRECTIONS:
        raise PassLineError(f"direction must be one of {', '.join(DIRECTIONS)}")
    return PassLine(
        gate=data["gate"],
        metric=data["metric"],
        threshold=float(threshold),
        direction=data["direction"],
        val_split_checksum=str(data.get("val_split_checksum", "")),
        grading_method=str(data.get("grading_method", "")),
        description=str(data.get("description", "")),
    )


def load_pass_line(path: Path) -> PassLine:
    try:
        with path.open("rb") as handle:
            return parse_pass_line(tomllib.load(handle))
    except FileNotFoundError as error:
        raise PassLineError(f"pass line not found: {path}") from error
    except tomllib.TOMLDecodeError as error:
        raise PassLineError(f"{path} is not valid TOML: {error}") from error


def registering_commit(path: Path, root: Path | None = None) -> str:
    """The commit that registered the pass line at ``path``.

    Refuses a pass line that was never committed or has uncommitted edits: in
    either case there is no commit that fixes the text being used.
    """
    root = root or repo_root()
    relative = path.resolve().relative_to(root.resolve())
    # git reports paths with forward slashes on every platform.
    if relative.as_posix() in read_code_state(root).dirty_paths:
        raise PassLineError(f"pass line {relative} has uncommitted changes; commit it first")
    commit = commit_of_path(relative, root)
    if not commit:
        raise PassLineError(f"pass line {relative} is not committed, so it is not registered")
    return commit


def require_registered_before(
    pass_line_commit: str, run_commit: str, root: Path | None = None
) -> None:
    """Refuse a pass line registered after the code commit of the run it judges."""
    if not is_ancestor(pass_line_commit, run_commit, root):
        raise PassLineError(
            f"the pass line was registered in {pass_line_commit[:12]}, which is not part of "
            f"the history of the run's commit {run_commit[:12]}: it was not registered "
            "before the run"
        )
