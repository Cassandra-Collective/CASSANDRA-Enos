"""The resume checks, the acceptance arithmetic and the gate-run guard.

FR-RLY-09, FR-RLY-16 to 18. No model is involved: the runs here are figures
written by hand, so that each rule can be shown at its boundary.
"""

import dataclasses
from pathlib import Path
from typing import Any

import pytest

from cassandra_enos.config import Config
from cassandra_enos.provenance import CodeState, ProvenanceError, result_code_differs
from cassandra_enos.relay.acceptance import (
    ACCEPTANCE_DIR,
    AcceptanceError,
    AcceptanceRecord,
    GateRunRefusedError,
    RunResult,
    build_acceptance_record,
    needs_acceptance,
    require_acceptance_for_gate,
)
from cassandra_enos.relay.baton import RunIdentity
from cassandra_enos.relay.resume import (
    ResumeRefusedError,
    check_checkpoint,
    check_non_finite,
    check_torch_version,
)
from cassandra_enos.relay.runlog import SegmentRecord, build_segment_record

from .conftest import REPO, git

IDENTITY = RunIdentity(config_hash="c" * 64, seed=0, total_steps=100)
HERE = CodeState(commit="b" * 40, dirty=False)
NOW = 1_800_000_000.0


def manifest(**changes: Any) -> dict[str, Any]:
    return {"step": 40, "config_hash": "c" * 64, "seed": 0, "code_commit": "a" * 40, **changes}


def same(old: str, new: str) -> bool:
    return False


def different(old: str, new: str) -> bool:
    return True


# The resume checks (FR-RLY-09)


def test_config_hash_and_seed_must_match_and_nothing_overrides_that() -> None:
    for changes, message in (
        ({"config_hash": "d" * 64}, "trained with config hash dddddddddddd"),
        ({"seed": 3}, "belongs to seed 3, not seed 0"),
    ):
        with pytest.raises(ResumeRefusedError, match=message):
            check_checkpoint(
                manifest(**changes),
                identity=IDENTITY,
                code=HERE,
                code_differs=same,
                allow_code_change=True,
            )


def test_the_commit_check_compares_the_code_that_affects_results() -> None:
    def check(code_differs: Any, allow: bool = False, **changes: Any) -> tuple[str, ...]:
        return check_checkpoint(
            manifest(**changes),
            identity=IDENTITY,
            code=HERE,
            code_differs=code_differs,
            allow_code_change=allow,
        )

    def never_asked(old: str, new: str) -> bool:
        raise AssertionError("the same commit needs no comparison")

    assert check(never_asked, code_commit=HERE.commit) == ()
    assert check(same) == (), "another commit, the same code"
    with pytest.raises(ResumeRefusedError, match="Check out aaaaaaaaaaaa"):
        check(different)
    assert check(different, allow=True) == ("code_change aaaaaaaaaaaa..bbbbbbbbbbbb",)

    def unknown(old: str, new: str) -> bool:
        raise ProvenanceError("unknown revision")

    with pytest.raises(ResumeRefusedError, match="could not be compared"):
        check(unknown)
    assert check(unknown, allow=True) == ("code_change aaaaaaaaaaaa..bbbbbbbbbbbb",)


def test_the_pytorch_version_must_be_the_one_the_run_started_on() -> None:
    assert check_torch_version(None, "2.10.0", allow=False) == (), "the run's first segment"
    assert check_torch_version("2.10.0", "2.10.0", allow=False) == ()
    # Only the release counts. Two runtimes with the same release and another
    # build of it can relay, as the installer already treats them as equal.
    for started, now in (
        ("2.10.0+cu126", "2.10.0+cu128"),
        ("2.10.0+cu126", "2.10.0"),
        ("2.10.0+cpu", "2.10.0+cu126"),
    ):
        assert check_torch_version(started, now, allow=False) == ()
    with pytest.raises(ResumeRefusedError, match=r"2\.10\.0\+cu126.*2\.11\.0\+cu126"):
        check_torch_version("2.10.0+cu126", "2.11.0+cu126", allow=False)
    with pytest.raises(ResumeRefusedError, match=r"started on PyTorch 2\.10\.0.*has 2\.11\.0"):
        check_torch_version("2.10.0", "2.11.0", allow=False)
    assert check_torch_version("2.10.0", "2.11.0", allow=True) == ("torch_version 2.10.0->2.11.0",)


def line(epoch: int, start: int, end: int, reason: str) -> SegmentRecord:
    return build_segment_record(
        started_at=NOW,
        ended_at=NOW + 60,
        burn_rate=4.0,
        run="g1-seed0",
        epoch=epoch,
        session=f"session-{epoch}",
        account="member-a",
        gpu_type="L4",
        precision="bf16",
        start_step=start,
        end_step=end,
        tokens_trained=0,
        tokens_per_second=0.0,
        stop_reason=reason,
        takeover=False,
        fallback=False,
        gate="G1",
        config_hash="c" * 64,
        seed=0,
        code_commit="a" * 40,
        torch_version="2.10.0",
    )


def test_a_non_finite_loss_blocks_the_run_until_it_has_moved_on() -> None:
    assert check_non_finite([], None, allow=False) == ()
    assert check_non_finite([line(1, 0, 40, "time_budget")], 40, allow=False) == ()

    failed = [line(1, 0, 40, "time_budget"), line(2, 40, 40, "non_finite_loss")]
    with pytest.raises(ResumeRefusedError, match="non-finite loss after step 40"):
        check_non_finite(failed, 40, allow=False)
    assert check_non_finite(failed, 40, allow=True) == ("resume_after_non_finite",)

    # Empty lines written afterwards do not lift the guard: a refusal, a
    # session lost before its first save, a baton freed by command.
    for reason in ("refused", "session_lost", "stop_requested"):
        with pytest.raises(ResumeRefusedError):
            check_non_finite([*failed, line(3, 40, 40, reason)], 40, allow=False)

    # A newer checkpoint does: someone got past the step that failed.
    assert check_non_finite([*failed, line(3, 40, 60, "time_budget")], 60, allow=False) == ()

    # A loss that was not finite before the first checkpoint.
    with pytest.raises(ResumeRefusedError):
        check_non_finite([line(1, 0, 0, "non_finite_loss")], None, allow=False)


# The acceptance arithmetic (FR-RLY-16, FR-RLY-17, NFR-01, NFR-02)


def run(name: str, seed: int, loss: float, **changes: Any) -> RunResult:
    fields: dict[str, Any] = {
        "run": name,
        "seed": seed,
        "val_loss": loss,
        "checkpoint_checksum": "f" * 64,
        "config_hash": "c" * 64,
        "code_commit": "a" * 40,
        "eval_precision": "bf16",
        "eval_gpu_type": "L4",
        "gpu_types": ("L4",),
        "accounts": ("member-a",),
        "training_segments": 1,
    }
    fields.update(changes)
    return RunResult(**fields)


LOSSES = (3.300, 3.320, 3.290, 3.310, 3.305)


def seeds() -> list[RunResult]:
    return [run(f"accept-seed{seed}", seed, loss) for seed, loss in enumerate(LOSSES)]


def relay(loss: float, **changes: Any) -> RunResult:
    members = tuple(f"member-{letter}" for letter in "abcd")
    fields: dict[str, Any] = {"training_segments": 4, "accounts": members, **changes}
    return run("accept-relay", 0, loss, **fields)


def mixed(loss: float, gpus: tuple[str, ...] = ("A100", "L4")) -> RunResult:
    return run("accept-mixed", 0, loss, training_segments=4, gpu_types=gpus)


def compiled(loss: float, **changes: Any) -> RunResult:
    """The relay's seed, uninterrupted, trained with torch.compile."""
    fields: dict[str, Any] = {"compiled_segments": 1, **changes}
    return run("accept-compiled", 0, loss, **fields)


def compiled_relay(loss: float, **changes: Any) -> RunResult:
    """Four segments, every one trained with torch.compile."""
    fields: dict[str, Any] = {"training_segments": 4, "compiled_segments": 4, **changes}
    return run("accept-compiled-relay", 0, loss, **fields)


def record(**changes: Any) -> AcceptanceRecord:
    arguments: dict[str, Any] = {
        "seeds": seeds(),
        "relay": relay(3.310),
        "mixed": mixed(3.295),
        "repeat": run("accept-repeat", 0, 3.302),
        "now": NOW,
    }
    arguments.update(changes)
    return build_acceptance_record(**arguments)


def test_the_tolerance_is_the_highest_loss_among_the_seeds_minus_the_lowest() -> None:
    result = record()
    assert result.tolerance == pytest.approx(3.320 - 3.290)
    assert result.relay_difference == pytest.approx(0.010)
    assert result.mixed_difference == pytest.approx(0.005)
    assert result.repeat_difference == pytest.approx(0.002)
    assert result.relay_within
    assert result.mixed_within is True
    assert result.on_gpus
    assert [item.seed for item in result.seeds] == [0, 1, 2, 3, 4]
    assert (result.config_hash, result.code_commit, result.eval_precision) == (
        "c" * 64,
        "a" * 40,
        "bf16",
    )


def test_a_relay_passes_at_the_tolerance_and_fails_just_beyond_it() -> None:
    base = LOSSES[0]
    tolerance = max(LOSSES) - min(LOSSES)
    assert record(relay=relay(base + tolerance)).relay_within, "no more than the spread"
    beyond = record(relay=relay(base + tolerance + 1e-6))
    assert not beyond.relay_within
    assert not beyond.satisfies_gate_guard
    # Lower than the uninterrupted run is a difference too.
    assert not record(relay=relay(base - tolerance - 1e-6)).relay_within
    assert record(mixed=mixed(base + tolerance + 1e-6)).mixed_within is False


def test_what_lets_a_gate_run_start() -> None:
    assert record().satisfies_gate_guard
    # The mixed-GPU relay is not required since 5 December 2026 (FR-RLY-17).
    without_mixed = record(mixed=None)
    assert without_mixed.satisfies_gate_guard
    assert without_mixed.mixed_within is None
    cases: dict[str, dict[str, Any]] = {
        # One that was run and failed is not ignored.
        "a mixed relay outside the tolerance": {"mixed": mixed(3.400)},
        "a relay outside the tolerance": {"relay": relay(3.400)},
        "a run on a CPU": {"relay": relay(3.310, gpu_types=("cpu",))},
    }
    for why, changes in cases.items():
        assert not record(**changes).satisfies_gate_guard, why
    assert not record(relay=relay(3.310, gpu_types=("cpu",))).on_gpus


def test_what_lets_a_gate_run_train_with_torch_compile() -> None:
    """Both compiled runs, each within the spread of the plain run (FR-RLY-16, 18)."""
    base = LOSSES[0]
    tolerance = max(LOSSES) - min(LOSSES)
    both = record(compiled=compiled(3.305), compiled_relay=compiled_relay(3.295))
    assert both.compiled_difference == pytest.approx(0.005)
    assert both.compiled_relay_difference == pytest.approx(0.005)
    assert (both.compiled_within, both.compiled_relay_within) == (True, True)
    assert both.satisfies_gate_guard
    assert both.satisfies_compiled_guard
    at_the_edge = record(
        compiled=compiled(base + tolerance), compiled_relay=compiled_relay(base - tolerance)
    )
    assert at_the_edge.satisfies_compiled_guard, "no more than the spread"

    cases: dict[str, dict[str, Any]] = {
        "no compiled runs": {},
        "no compiled relay": {"compiled": compiled(3.305)},
        "no compiled run": {"compiled_relay": compiled_relay(3.305)},
        "a compiled run outside": {
            "compiled": compiled(base + tolerance + 1e-6),
            "compiled_relay": compiled_relay(3.305),
        },
        "a compiled relay outside": {
            "compiled": compiled(3.305),
            "compiled_relay": compiled_relay(base - tolerance - 1e-6),
        },
    }
    for why, changes in cases.items():
        made = record(**changes)
        assert not made.satisfies_compiled_guard, why
        # Plain gate runs do not depend on the compiled runs.
        assert made.satisfies_gate_guard, why

    # A record that fails for plain runs allows nothing compiled either.
    failed = record(
        relay=relay(3.400), compiled=compiled(3.305), compiled_relay=compiled_relay(3.305)
    )
    assert not failed.satisfies_compiled_guard
    on_a_cpu = record(
        compiled=compiled(3.305, gpu_types=("cpu",)), compiled_relay=compiled_relay(3.305)
    )
    assert not on_a_cpu.on_gpus
    assert not on_a_cpu.satisfies_gate_guard


def test_the_record_says_when_the_comparison_cannot_tell_noise_from_a_fault() -> None:
    """One seed twice differing by more than five seeds do. Reported, not judged."""
    assert not record().repeat_exceeds_tolerance
    assert not record(repeat=None).repeat_exceeds_tolerance
    noisy = record(repeat=run("accept-repeat", 0, 3.300 + 0.031))
    assert noisy.repeat_exceeds_tolerance
    assert noisy.satisfies_gate_guard, "the owner chose to report the repeat, not to judge it"
    assert (record().eval_gpu_type, record().eval_precision) == ("L4", "bf16")


def test_every_acceptance_record_committed_to_the_repository_can_be_read() -> None:
    """A bad paste must fail here, not at the start of a gate run."""
    for path in sorted((REPO / ACCEPTANCE_DIR).glob("*.json")):
        AcceptanceRecord.from_json(path.read_text(encoding="utf-8"))


def test_a_record_survives_a_round_trip() -> None:
    for original in (
        record(),
        record(mixed=None, repeat=None, not_tested=("the T4",)),
        record(compiled=compiled(3.305), compiled_relay=compiled_relay(3.295)),
    ):
        assert AcceptanceRecord.from_json(original.to_json()) == original
    with pytest.raises(AcceptanceError, match="cannot be read"):
        AcceptanceRecord.from_json("not json")
    with pytest.raises(AcceptanceError, match="unsupported"):
        AcceptanceRecord.from_json('{"schema": 99}')


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"seeds": seeds()[:4]}, "needs 5 uninterrupted runs"),
        ({"seeds": [*seeds()[:4], run("again", 3, 3.3)]}, "needs 5 uninterrupted runs"),
        ({"relay": relay(3.31, training_segments=3)}, "must have 4 segments that trained"),
        ({"relay": run("r", 7, 3.31, training_segments=4)}, "has the relay's seed 7"),
        ({"mixed": mixed(3.3, gpus=("L4",))}, "at least two GPU types"),
        ({"mixed": run("m", 1, 3.3, training_segments=4)}, "must use the relay's seed 0"),
        ({"repeat": run("p", 0, 3.3, training_segments=2)}, "should be uninterrupted"),
        (
            {"seeds": [*seeds()[:4], run("accept-seed4", 4, 3.3, training_segments=2)]},
            "'accept-seed4' should be uninterrupted",
        ),
        ({"relay": relay(3.31, config_hash="d" * 64)}, "different configs"),
        ({"relay": relay(3.31, code_commit="e" * 40)}, "different code"),
        ({"relay": relay(3.31, eval_precision="fp16")}, "different precisions"),
        ({"relay": relay(3.31, eval_gpu_type="A100")}, "evaluate them all on one GPU type"),
        # The runs that set and use the tolerance must be plain.
        (
            {"seeds": [*seeds()[:4], run("accept-seed4", 4, 3.3, compiled_segments=1)]},
            "'accept-seed4' has 1 segment\\(s\\) trained with torch.compile",
        ),
        ({"relay": relay(3.31, compiled_segments=2)}, "must be plain"),
        ({"repeat": run("p", 0, 3.3, compiled_segments=1)}, "must be plain"),
        # And the compiled runs compiled in every segment.
        ({"compiled": compiled(3.3, compiled_segments=0)}, "only 0 of its 1 segment"),
        (
            {"compiled_relay": compiled_relay(3.3, compiled_segments=3)},
            "only 3 of its 4 segment",
        ),
        (
            {"compiled": compiled(3.3, training_segments=2, compiled_segments=2)},
            "'accept-compiled' should be uninterrupted",
        ),
        (
            {"compiled_relay": compiled_relay(3.3, training_segments=3, compiled_segments=3)},
            "the compiled relay must have 4 segments that trained",
        ),
        (
            {"compiled": run("c", 2, 3.3, compiled_segments=1)},
            "must use the relay's seed 0",
        ),
    ],
    ids=[
        "four-seeds",
        "a-seed-twice",
        "three-segments",
        "relay-seed",
        "mixed-on-one-gpu",
        "mixed-seed",
        "repeat-relayed",
        "a-seed-run-that-was-continued",
        "config",
        "code",
        "precision",
        "evaluated-on-two-gpus",
        "a-compiled-seed-run",
        "a-compiled-relay-segment",
        "a-compiled-repeat",
        "a-compiled-run-that-was-plain",
        "a-compiled-relay-with-a-plain-segment",
        "a-compiled-run-that-was-continued",
        "a-compiled-relay-of-three",
        "compiled-seed",
    ],
)
def test_runs_that_cannot_be_compared_are_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(AcceptanceError, match=message):
        record(**changes)


# The gate-run guard (FR-RLY-18)


def gate_config(tiny_config: Config, gate: str = "G1") -> Config:
    return tiny_config.with_overrides({"meta.gate": gate})


def commit_record(repo: Path, item: AcceptanceRecord, name: str = "20270115.json") -> None:
    folder = repo / ACCEPTANCE_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(item.to_json(), encoding="utf-8", newline="\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "record the relay acceptance test")


def guard(repo: Path, config: Config, **changes: Any) -> None:
    code = CodeState(commit=git(repo, "rev-parse", "HEAD"), dirty=False)
    require_acceptance_for_gate(
        config,
        changes.pop("code", code),
        root=repo,
        code_differs=changes.pop(
            "code_differs", lambda old, new: result_code_differs(old, new, root=repo)
        ),
        compiled=changes.pop("compiled", False),
    )


def test_only_gate_runs_need_the_acceptance_test(tiny_config: Config, scratch_repo: Path) -> None:
    assert not needs_acceptance(tiny_config)
    assert not needs_acceptance(gate_config(tiny_config, "G0")), "the benchmark has no pass line"
    guard(scratch_repo, tiny_config)
    guard(scratch_repo, gate_config(tiny_config, "G0"))
    for gate in ("G1", "G2", "G3", "G4"):
        assert needs_acceptance(gate_config(tiny_config, gate))
        with pytest.raises(GateRunRefusedError, match=f"a {gate} run may not start"):
            guard(scratch_repo, gate_config(tiny_config, gate))


def test_a_gate_run_starts_only_when_a_committed_record_covers_the_code(
    tiny_config: Config, scratch_repo: Path
) -> None:
    config = gate_config(tiny_config)
    (scratch_repo / "src").mkdir()
    (scratch_repo / "src" / "trainer.py").write_text("step = 1\n")
    git(scratch_repo, "add", ".")
    git(scratch_repo, "commit", "-q", "-m", "the code the test ran on")
    tested = git(scratch_repo, "rev-parse", "HEAD")
    passed = dataclasses.replace(record(), code_commit=tested)

    # Written but not committed: it does not count.
    folder = scratch_repo / ACCEPTANCE_DIR
    folder.mkdir(parents=True)
    (folder / "20270115.json").write_text(passed.to_json(), encoding="utf-8", newline="\n")
    with pytest.raises(GateRunRefusedError, match="not committed"):
        guard(scratch_repo, config, code=CodeState(commit=tested, dirty=False))

    # Committed. The commit that adds the record changes no code, so the
    # record covers it, and a later commit to a document as well.
    commit_record(scratch_repo, passed)
    guard(scratch_repo, config)
    (scratch_repo / "README").write_text("more\n")
    git(scratch_repo, "commit", "-q", "-am", "a document")
    guard(scratch_repo, config)

    # A change to the code that affects results: the test must be run again.
    for path in ("src/trainer.py", "uv.lock", "pyproject.toml"):
        (scratch_repo / path).write_text("changed\n")
        git(scratch_repo, "add", ".")
        git(scratch_repo, "commit", "-q", "-m", f"change {path}")
        with pytest.raises(GateRunRefusedError, match="has changed since"):
            guard(scratch_repo, config)
        git(scratch_repo, "reset", "-q", "--hard", "HEAD~1")
    guard(scratch_repo, config)


PYPROJECT = """\
[project]
name = "demo"
description = "a demo"
requires-python = ">=3.12,<3.13"
dependencies = ["numpy>=2.0"]

[dependency-groups]
cpu = ["torch==2.10.0"]

[tool.uv]
default-groups = ["cpu"]

[build-system]
requires = ["hatchling>=1.27"]

[tool.ruff]
line-length = 100
"""


@pytest.mark.parametrize(
    ("old", "new", "differs"),
    [
        ("line-length = 100", "line-length = 120", False),
        ('description = "a demo"', 'description = "another description"', False),
        ("[tool.ruff]", "[tool.mypy]\nstrict = true\n\n[tool.ruff]", False),
        ('cpu = ["torch==2.10.0"]', 'cpu = ["torch==2.11.0"]', True),
        ('dependencies = ["numpy>=2.0"]', 'dependencies = ["numpy>=2.0", "scipy"]', True),
        ('requires-python = ">=3.12,<3.13"', 'requires-python = ">=3.13"', True),
        ('default-groups = ["cpu"]', "default-groups = []", True),
        ('requires = ["hatchling>=1.27"]', 'requires = ["setuptools"]', True),
        ("[tool.ruff]", "this is no longer TOML [", True),
    ],
    ids=[
        "a-lint-setting",
        "the-description",
        "a-new-tool-section",
        "the-pytorch-pin",
        "a-dependency",
        "the-python-range",
        "a-uv-setting",
        "the-build-system",
        "a-file-that-cannot-be-read",
    ],
)
def test_only_the_parts_of_pyproject_that_install_or_build_count_as_a_code_change(
    scratch_repo: Path, old: str, new: str, differs: bool
) -> None:
    """A lint rule added after the acceptance test must not void its record."""
    assert old in PYPROJECT
    (scratch_repo / "pyproject.toml").write_text(PYPROJECT, newline="\n")
    git(scratch_repo, "add", ".")
    git(scratch_repo, "commit", "-q", "-m", "the project file")
    before = git(scratch_repo, "rev-parse", "HEAD")

    (scratch_repo / "pyproject.toml").write_text(PYPROJECT.replace(old, new), newline="\n")
    git(scratch_repo, "commit", "-q", "-am", "change the project file")
    after = git(scratch_repo, "rev-parse", "HEAD")

    assert result_code_differs(before, after, root=scratch_repo) is differs
    assert result_code_differs(after, before, root=scratch_repo) is differs
    assert not result_code_differs(after, after, root=scratch_repo)


def test_the_code_and_the_lock_file_are_compared_whole(scratch_repo: Path) -> None:
    def commit(path: str, text: str) -> str:
        target = scratch_repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, newline="\n")
        git(scratch_repo, "add", ".")
        git(scratch_repo, "commit", "-q", "-m", f"change {path}")
        return git(scratch_repo, "rev-parse", "HEAD")

    base = commit("src/trainer.py", "step = 1\n")
    for path in ("docs/SRS.md", "tests/test_x.py", "notebooks/a.ipynb", "registry/log.jsonl"):
        assert not result_code_differs(base, commit(path, "x\n"), root=scratch_repo), path
    for path in ("src/trainer.py", "src/new_module.py", "uv.lock"):
        assert result_code_differs(base, commit(path, "changed\n"), root=scratch_repo), path
    # A project file that appears where there was none is a change.
    assert result_code_differs(base, commit("pyproject.toml", PYPROJECT), root=scratch_repo)

    with pytest.raises(ProvenanceError, match="cannot compare"):
        result_code_differs(base, "e" * 40, root=scratch_repo)


def test_nothing_overrides_the_guard(tiny_config: Config, scratch_repo: Path) -> None:
    config = gate_config(tiny_config)
    head = git(scratch_repo, "rev-parse", "HEAD")
    commit_record(scratch_repo, dataclasses.replace(record(), code_commit=head))
    guard(scratch_repo, config)

    dirty = CodeState(commit=head, dirty=True, dirty_paths=("src/x.py",))
    with pytest.raises(GateRunRefusedError, match="uncommitted changes"):
        guard(scratch_repo, config, code=dirty)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"mixed": mixed(3.400)}, "the test did not pass on GPUs"),
        ({"relay": relay(3.400)}, "the test did not pass on GPUs"),
        ({"relay": relay(3.310, gpu_types=("cpu",))}, "the test did not pass on GPUs"),
    ],
    ids=["mixed-relay-outside", "relay-outside", "on-a-cpu"],
)
def test_a_record_that_did_not_pass_lets_no_gate_run_start(
    tiny_config: Config, scratch_repo: Path, changes: dict[str, Any], message: str
) -> None:
    head = git(scratch_repo, "rev-parse", "HEAD")
    commit_record(scratch_repo, dataclasses.replace(record(**changes), code_commit=head))
    with pytest.raises(GateRunRefusedError, match=message):
        guard(scratch_repo, gate_config(tiny_config))


def test_a_record_without_a_mixed_relay_lets_a_gate_run_start(
    tiny_config: Config, scratch_repo: Path
) -> None:
    """The owner's decision of 5 December 2026: Colab gave no A100 (FR-RLY-17)."""
    head = git(scratch_repo, "rev-parse", "HEAD")
    commit_record(scratch_repo, dataclasses.replace(record(mixed=None), code_commit=head))
    guard(scratch_repo, gate_config(tiny_config))


def test_a_compiled_gate_segment_needs_a_record_with_both_compiled_runs(
    tiny_config: Config, scratch_repo: Path
) -> None:
    config = gate_config(tiny_config)
    head = git(scratch_repo, "rev-parse", "HEAD")
    with pytest.raises(GateRunRefusedError, match=r"may not train with torch\.compile"):
        guard(scratch_repo, config, compiled=True)

    # A record that is good for plain runs and has no compiled runs.
    commit_record(scratch_repo, dataclasses.replace(record(), code_commit=head))
    guard(scratch_repo, config)
    with pytest.raises(GateRunRefusedError) as refusal:
        guard(scratch_repo, config, compiled=True)
    assert "a G1 run may not train with torch.compile" in str(refusal.value)
    assert "its compiled run and compiled relay were not both run" in str(refusal.value)
    assert "with its two compiled runs" in str(refusal.value)

    # One whose compiled relay is outside the tolerance: still no.
    outside = record(compiled=compiled(3.305), compiled_relay=compiled_relay(3.400))
    commit_record(scratch_repo, dataclasses.replace(outside, code_commit=head), "b.json")
    guard(scratch_repo, config)
    with pytest.raises(GateRunRefusedError, match=r"may not train with torch\.compile"):
        guard(scratch_repo, config, compiled=True)

    # One with both within it: yes, for plain and for compiled.
    both = record(compiled=compiled(3.305), compiled_relay=compiled_relay(3.295))
    commit_record(scratch_repo, dataclasses.replace(both, code_commit=head), "c.json")
    guard(scratch_repo, config, compiled=True)
    guard(scratch_repo, config)
    # A run that belongs to no gate may compile without any record.
    guard(scratch_repo, tiny_config, compiled=True)


def test_a_record_from_a_commit_this_history_does_not_hold_is_not_enough(
    tiny_config: Config, scratch_repo: Path
) -> None:
    commit_record(scratch_repo, dataclasses.replace(record(), code_commit="e" * 40))
    (scratch_repo / ACCEPTANCE_DIR / "broken.json").write_text("not json")
    git(scratch_repo, "add", ".")
    git(scratch_repo, "commit", "-q", "-m", "a broken record")
    with pytest.raises(GateRunRefusedError) as refusal:
        guard(scratch_repo, gate_config(tiny_config))
    assert "broken.json: an acceptance record cannot be read" in str(refusal.value)
    assert "20270115.json" in str(refusal.value)
    assert "The test on a CPU does not count" in str(refusal.value)
