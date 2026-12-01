"""Pass lines and result records (FR-EVL-05, FR-EVL-06, FR-EVL-08, FR-DAT-08)."""

import json
from pathlib import Path
from typing import Any

import pytest

from cassandra_enos.eval import (
    PassLine,
    PassLineError,
    RecordError,
    ResultRecord,
    build_result_record,
    load_pass_line,
    registering_commit,
    require_registered_before,
)
from cassandra_enos.eval.passline import parse_pass_line

from .conftest import git

# Pass lines (FR-EVL-05)

LINE = {"gate": "G-test", "metric": "validation_loss", "threshold": 3.28, "direction": "<="}


@pytest.mark.parametrize(
    ("direction", "passing", "failing"),
    [("<=", 3.28, 3.2801), ("<", 3.27, 3.28), (">=", 3.28, 3.2799), (">", 3.29, 3.28)],
)
def test_a_pass_line_compares_in_its_registered_direction(
    direction: str, passing: float, failing: float
) -> None:
    line = parse_pass_line({**LINE, "direction": direction})
    assert line.passes(passing)
    assert not line.passes(failing)


@pytest.mark.parametrize(
    "broken",
    [
        {**LINE, "direction": "=="},
        {**LINE, "threshold": "low"},
        {**LINE, "threshold": True},
        {key: value for key, value in LINE.items() if key != "metric"},
        {**LINE, "tolerance": 0.1},
    ],
)
def test_an_invalid_pass_line_is_refused(broken: dict[str, Any]) -> None:
    with pytest.raises(PassLineError):
        parse_pass_line(broken)


def write_line(repo: Path, threshold: float = 3.28) -> Path:
    path = repo / "registry" / "passlines" / "g-test.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'gate = "G-test"\nmetric = "validation_loss"\nthreshold = {threshold}\ndirection = "<="\n'
    )
    return path


def test_a_pass_line_is_registered_by_the_commit_that_added_it(scratch_repo: Path) -> None:
    path = write_line(scratch_repo)
    with pytest.raises(PassLineError, match=r"uncommitted|not committed"):
        registering_commit(path, scratch_repo)

    git(scratch_repo, "add", ".")
    git(scratch_repo, "commit", "-q", "-m", "register the pass line")
    registered = git(scratch_repo, "rev-parse", "HEAD")
    assert registering_commit(path, scratch_repo) == registered
    assert load_pass_line(path).threshold == 3.28

    # A later, unrelated commit does not move the registration.
    (scratch_repo / "README").write_text("more\n")
    git(scratch_repo, "commit", "-q", "-am", "unrelated")
    assert registering_commit(path, scratch_repo) == registered

    # An edit that is not committed is not a registered pass line.
    write_line(scratch_repo, threshold=9.99)
    with pytest.raises(PassLineError, match="uncommitted changes"):
        registering_commit(path, scratch_repo)


def test_a_pass_line_must_be_registered_before_the_run_it_judges(scratch_repo: Path) -> None:
    run_commit = git(scratch_repo, "rev-parse", "HEAD")
    path = write_line(scratch_repo)
    git(scratch_repo, "add", ".")
    git(scratch_repo, "commit", "-q", "-m", "register the pass line")
    line_commit = registering_commit(path, scratch_repo)
    later_run = git(scratch_repo, "rev-parse", "HEAD")

    require_registered_before(line_commit, later_run, scratch_repo)
    with pytest.raises(PassLineError, match=r"not registered\s+before the run"):
        require_registered_before(line_commit, run_commit, scratch_repo)


# Result records (FR-EVL-06, FR-EVL-08, FR-DAT-08)


def record_arguments(**overrides: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "run": "tiny-s0",
        "checkpoint_checksum": "a" * 64,
        "checkpoint_step": 12,
        "metric": "validation_loss",
        "value": 3.1,
        "gpu_hours_by_type": {"L4": 1.5, "T4": 0.5},
        "compute_units": 3.2,
        "tokens_trained": 6144,
        "seeds": (0,),
        "code_commit": "c" * 40,
        "config_hash": "b" * 64,
        "tokenizer_hash": "d" * 64,
        "not_tested": ("Run on a CPU with a tiny model; nothing was measured on a GPU",),
        "created_at": 1_800_000_000.0,
        "val_split_checksum": "e" * 64,
        "val_tokens": 2048,
    }
    arguments.update(overrides)
    return arguments


def test_a_result_record_carries_every_required_field() -> None:
    line = PassLine("G-test", "validation_loss", 3.28, "<=", val_split_checksum="e" * 64)
    record = build_result_record(**record_arguments(pass_line=line, pass_line_commit="f" * 40))
    data = json.loads(record.to_json())

    # The fields of FR-EVL-06, by the names the record uses.
    assert data["run"] == "tiny-s0"
    assert data["checkpoint_checksum"] == "a" * 64
    assert (data["metric"], data["value"]) == ("validation_loss", 3.1)
    assert data["pass_line"] == {
        "gate": "G-test",
        "metric": "validation_loss",
        "threshold": 3.28,
        "direction": "<=",
        "registered_commit": "f" * 40,
    }
    assert data["passed"] is True
    assert data["gpu_types"] == ["L4", "T4"]
    assert data["l4_hours"] == 1.5
    assert data["gpu_hours_by_type"] == {"L4": 1.5, "T4": 0.5}
    assert data["compute_units"] == 3.2
    assert data["tokens_trained"] == 6144
    assert data["seeds"] == [0]
    assert data["code_commit"] == "c" * 40
    assert data["not_tested"]
    # The validation split is identified by checksum in every record (FR-DAT-08).
    assert data["val_split_checksum"] == "e" * 64
    assert data["created_at"] == "2027-01-15T08:00:00+00:00"
    assert data["schema"] == 1
    assert ResultRecord.from_json(record.to_json()) == record


def test_a_result_above_the_line_is_recorded_as_failed() -> None:
    line = PassLine("G-test", "validation_loss", 3.0, "<=")
    record = build_result_record(**record_arguments(pass_line=line, pass_line_commit="f" * 40))
    assert record.passed is False


def test_a_result_without_a_pass_line_is_neither_pass_nor_fail() -> None:
    record = build_result_record(**record_arguments())
    assert record.pass_line is None
    assert record.passed is None


def test_a_single_seed_result_is_labelled_and_says_so_in_not_tested() -> None:
    single = build_result_record(**record_arguments())
    assert single.single_seed is True
    assert any("one seed" in item for item in single.not_tested)

    several = build_result_record(**record_arguments(seeds=(0, 1, 2)))
    assert several.single_seed is False
    assert not any("one seed" in item for item in several.not_tested)


def test_a_record_must_say_what_was_not_tested() -> None:
    with pytest.raises(RecordError, match="not tested"):
        build_result_record(**record_arguments(seeds=(0, 1), not_tested=()))
    with pytest.raises(RecordError, match="not tested"):
        build_result_record(**record_arguments(seeds=(0, 1), not_tested=("  ",)))


def test_inconsistent_records_are_refused() -> None:
    line = PassLine("G-test", "validation_loss", 3.28, "<=", val_split_checksum="9" * 64)
    with pytest.raises(RecordError, match="different validation split"):
        build_result_record(**record_arguments(pass_line=line, pass_line_commit="f" * 40))
    other_metric = PassLine("G-test", "core", 0.2565, ">")
    with pytest.raises(RecordError, match="pass line is for"):
        build_result_record(**record_arguments(pass_line=other_metric, pass_line_commit="f" * 40))
    plain = PassLine("G-test", "validation_loss", 3.28, "<=")
    with pytest.raises(RecordError, match="commit that registered it"):
        build_result_record(**record_arguments(pass_line=plain))
    with pytest.raises(RecordError, match="at least one seed"):
        build_result_record(**record_arguments(seeds=()))
    with pytest.raises(RecordError, match="schema"):
        ResultRecord.from_json('{"schema": 99}')
