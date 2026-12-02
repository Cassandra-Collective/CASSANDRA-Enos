"""The relay acceptance test: its arithmetic, its record and the gate-run guard.

The test trains one small run as four segments and compares it with an
uninterrupted run of the same seed (FR-RLY-16). A second relay runs its
segments on different GPU types (FR-RLY-17). Both pass if their final
validation loss differs from the uninterrupted run's by no more than the
spread between seeds (NFR-02).

The spread is measured by the test itself: five uninterrupted runs, seeds 0
to 4, and the tolerance is the highest final validation loss minus the
lowest. Seed 0 is also run a second time uninterrupted, and that difference
is reported (NFR-01).

This module compares runs that already exist in a store and writes the
record of the comparison. It trains nothing. ``collect`` reads each run's
result record and run log; ``build_acceptance_record`` does the arithmetic.

No gate run may start until a record that passed is committed for the code in
use (FR-RLY-18). ``require_acceptance_for_gate`` is that guard. A record made
on a CPU, as the one CI makes, never satisfies it.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from cassandra_enos.config import Config
from cassandra_enos.provenance import (
    CodeState,
    ProvenanceError,
    commit_of_path,
    is_ancestor,
    read_code_state,
)
from cassandra_enos.relay.baton import COMPLETE, read_baton
from cassandra_enos.relay.checkpoint import results_prefix
from cassandra_enos.relay.runlog import iso_time, read_run_log
from cassandra_enos.relay.storage import ObjectNotFoundError, Storage

ACCEPTANCE_SCHEMA = 1
ACCEPTANCE_DIR = "registry/relay_acceptance"
# The owner's decision: five seeds, and a relay of four segments.
REQUIRED_SEEDS = 5
REQUIRED_SEGMENTS = 4
GATES_THAT_NEED_ACCEPTANCE = ("G1", "G2", "G3", "G4")
VAL_LOSS = "val_loss"


class AcceptanceError(RuntimeError):
    """The acceptance runs cannot be compared."""


class GateRunRefusedError(RuntimeError):
    """A gate run may not start: no acceptance record covers the code in use."""


@dataclass(frozen=True)
class RunResult:
    """One finished run of the acceptance test, as the comparison needs it."""

    run: str
    seed: int
    val_loss: float
    checkpoint_checksum: str
    config_hash: str
    code_commit: str
    eval_precision: str
    # The device its validation loss was measured on.
    eval_gpu_type: str
    # Of the segments that trained at least one step.
    gpu_types: tuple[str, ...]
    accounts: tuple[str, ...]
    training_segments: int


@dataclass(frozen=True)
class AcceptanceRecord:
    created_at: str
    config_hash: str
    code_commit: str
    eval_precision: str
    eval_gpu_type: str
    # The uninterrupted runs, one per seed.
    seeds: tuple[RunResult, ...]
    # Highest final validation loss among the seeds minus the lowest.
    tolerance: float
    # The four-segment relay, and how far it is from the same seed uninterrupted.
    relay: RunResult
    relay_difference: float
    relay_within: bool
    # The relay whose segments ran on different GPU types. None if it was not run.
    mixed: RunResult | None
    mixed_difference: float | None
    mixed_within: bool | None
    # The same seed uninterrupted a second time (NFR-01). Reported, not judged.
    repeat: RunResult | None
    repeat_difference: float | None
    # Whether every run trained on a GPU.
    on_gpus: bool
    not_tested: tuple[str, ...]
    schema: int = ACCEPTANCE_SCHEMA

    @property
    def satisfies_gate_guard(self) -> bool:
        """Whether this record lets a gate run start (FR-RLY-18).

        Both relays within the tolerance, every run on a GPU, and the mixed
        relay really mixed: at least two GPU types among its segments.
        """
        return (
            self.relay_within
            and self.mixed is not None
            and self.mixed_within is True
            and self.on_gpus
            and len(set(self.mixed.gpu_types)) >= 2
        )

    @property
    def repeat_exceeds_tolerance(self) -> bool:
        """Whether one seed run twice differs by more than five seeds do.

        If it does, the comparison cannot tell a broken relay from ordinary
        run-to-run noise, and neither a pass nor a fail of the relay means
        much. It is reported and not judged.
        """
        return self.repeat_difference is not None and self.repeat_difference > self.tolerance

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, indent=1, allow_nan=False) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "AcceptanceRecord":
        try:
            data: dict[str, Any] = json.loads(text)
            if data.get("schema") != ACCEPTANCE_SCHEMA:
                raise AcceptanceError(
                    f"unsupported acceptance-record schema {data.get('schema')!r}"
                )

            def run(item: dict[str, Any] | None) -> RunResult | None:
                if item is None:
                    return None
                return RunResult(
                    **{
                        **item,
                        "gpu_types": tuple(item["gpu_types"]),
                        "accounts": tuple(item["accounts"]),
                    }
                )

            relay = run(data["relay"])
            if relay is None:
                raise AcceptanceError("an acceptance record needs its relay")
            return cls(
                **{
                    **data,
                    "seeds": tuple(item for item in map(run, data["seeds"]) if item is not None),
                    "relay": relay,
                    "mixed": run(data["mixed"]),
                    "repeat": run(data["repeat"]),
                    "not_tested": tuple(data["not_tested"]),
                }
            )
        except (ValueError, KeyError, TypeError) as error:
            raise AcceptanceError(f"an acceptance record cannot be read: {error}") from error


def result_key(run: str, metric: str, step: int) -> str:
    """Where a run's result record for ``metric`` at ``step`` lives in the store."""
    return f"{results_prefix(run)}{metric}-step{step:09d}.json"


def collect(storage: Storage, run: str) -> RunResult:
    """Read one finished, evaluated run from the store.

    Refuses a run that is not complete, or was not evaluated at its last step:
    a comparison of unfinished runs would mean nothing.
    """
    found = read_baton(storage, run)
    if found is None:
        raise AcceptanceError(f"run {run!r} does not exist in the store")
    baton = found[0]
    if baton.state != COMPLETE:
        raise AcceptanceError(f"run {run!r} is not complete, so it cannot be compared")
    total = baton.identity.total_steps
    try:
        record = json.loads(storage.get(result_key(run, VAL_LOSS, total)).decode("utf-8"))
    except ObjectNotFoundError as error:
        raise AcceptanceError(
            f"run {run!r} has no validation-loss record at its last step {total}; evaluate it first"
        ) from error
    trained = [line for line in read_run_log(storage, run) if line.end_step > line.start_step]
    return RunResult(
        run=run,
        seed=baton.identity.seed,
        val_loss=float(record["value"]),
        checkpoint_checksum=str(record["checkpoint_checksum"]),
        config_hash=baton.identity.config_hash,
        code_commit=_one(
            {line.code_commit for line in trained} | {str(record["code_commit"])},
            f"run {run!r} was trained on more than one code commit",
        ),
        eval_precision=str(record.get("eval_precision", "")),
        eval_gpu_type=str(record.get("eval_gpu_type", "")),
        gpu_types=tuple(sorted({line.gpu_type for line in trained})),
        accounts=tuple(sorted({line.account for line in trained})),
        training_segments=len(trained),
    )


def _one(values: set[str], complaint: str) -> str:
    if len(values) != 1:
        raise AcceptanceError(f"{complaint}: {', '.join(sorted(values))}")
    return next(iter(values))


def build_acceptance_record(
    *,
    seeds: Sequence[RunResult],
    relay: RunResult,
    mixed: RunResult | None,
    repeat: RunResult | None,
    now: float,
    not_tested: Sequence[str] = (),
) -> AcceptanceRecord:
    """Compare the runs and state the outcome.

    The tolerance is the highest final validation loss among the uninterrupted
    runs minus the lowest. A relay is within it when its final validation loss
    differs from the uninterrupted run of its own seed by no more than that.
    """
    runs = [*seeds, relay, *(item for item in (mixed, repeat) if item is not None)]
    config_hash = _one({item.config_hash for item in runs}, "the runs have different configs")
    code_commit = _one({item.code_commit for item in runs}, "the runs used different code")
    precision = _one(
        {item.eval_precision for item in runs}, "the runs were evaluated in different precisions"
    )
    eval_gpu = _one(
        {item.eval_gpu_type for item in runs},
        "the runs were evaluated on different devices; evaluate them all on one GPU type",
    )
    if len({item.seed for item in seeds}) != len(seeds) or len(seeds) != REQUIRED_SEEDS:
        raise AcceptanceError(
            f"the spread needs {REQUIRED_SEEDS} uninterrupted runs with different seeds, "
            f"got seeds {sorted(item.seed for item in seeds)}"
        )
    for item in seeds if repeat is None else (*seeds, repeat):
        if item.training_segments != 1:
            raise AcceptanceError(
                f"run {item.run!r} should be uninterrupted, but it has "
                f"{item.training_segments} segments"
            )
    base = next((item for item in seeds if item.seed == relay.seed), None)
    if base is None:
        raise AcceptanceError(f"no uninterrupted run has the relay's seed {relay.seed}")
    for other in (mixed, repeat):
        if other is not None and other.seed != relay.seed:
            raise AcceptanceError(f"run {other.run!r} must use the relay's seed {relay.seed}")
    if relay.training_segments < REQUIRED_SEGMENTS:
        raise AcceptanceError(
            f"the relay must have {REQUIRED_SEGMENTS} segments that trained, and "
            f"{relay.run!r} has {relay.training_segments}"
        )
    if mixed is not None and (mixed.training_segments < 2 or len(set(mixed.gpu_types)) < 2):
        raise AcceptanceError(
            f"the mixed relay {mixed.run!r} trained on {', '.join(mixed.gpu_types) or 'nothing'}: "
            "it needs segments on at least two GPU types"
        )

    losses = [item.val_loss for item in seeds]
    tolerance = max(losses) - min(losses)
    relay_difference = abs(relay.val_loss - base.val_loss)
    mixed_difference = None if mixed is None else abs(mixed.val_loss - base.val_loss)
    return AcceptanceRecord(
        created_at=iso_time(now),
        config_hash=config_hash,
        code_commit=code_commit,
        eval_precision=precision,
        eval_gpu_type=eval_gpu,
        seeds=tuple(sorted(seeds, key=lambda item: item.seed)),
        tolerance=tolerance,
        relay=relay,
        relay_difference=relay_difference,
        relay_within=relay_difference <= tolerance,
        mixed=mixed,
        mixed_difference=mixed_difference,
        mixed_within=None if mixed_difference is None else mixed_difference <= tolerance,
        repeat=repeat,
        repeat_difference=None if repeat is None else abs(repeat.val_loss - base.val_loss),
        on_gpus=all(gpu != "cpu" for item in runs for gpu in item.gpu_types),
        not_tested=tuple(not_tested),
    )


def accept(
    storage: Storage,
    *,
    seed_runs: Sequence[str],
    relay_run: str,
    mixed_run: str | None,
    repeat_run: str | None,
    now: float,
    not_tested: Sequence[str] = (),
) -> AcceptanceRecord:
    """Read the acceptance runs from the store and compare them."""
    return build_acceptance_record(
        seeds=[collect(storage, run) for run in seed_runs],
        relay=collect(storage, relay_run),
        mixed=None if mixed_run is None else collect(storage, mixed_run),
        repeat=None if repeat_run is None else collect(storage, repeat_run),
        now=now,
        not_tested=not_tested,
    )


def needs_acceptance(config: Config) -> bool:
    return config.meta.gate in GATES_THAT_NEED_ACCEPTANCE


def require_acceptance_for_gate(
    config: Config,
    code: CodeState,
    *,
    root: Path,
    code_differs: Callable[[str, str], bool],
) -> None:
    """Refuse to start a gate run that no acceptance record covers (FR-RLY-18).

    A record covers the code in use when it passed the guard, is committed,
    and was measured on this commit or on an earlier one with no later change
    to the code that affects results. There is no override.
    """
    if not needs_acceptance(config):
        return
    gate = config.meta.gate
    if code.dirty:
        raise GateRunRefusedError(
            f"a {gate} run may not start with uncommitted changes: no acceptance record can "
            "cover code that is not committed"
        )
    seen: list[str] = []
    committed_state = read_code_state(root)
    for path in sorted((root / ACCEPTANCE_DIR).glob("*.json")):
        relative = path.relative_to(root).as_posix()
        if relative in committed_state.dirty_paths or not commit_of_path(path, root):
            seen.append(f"{path.name}: not committed")
            continue
        try:
            record = AcceptanceRecord.from_json(path.read_text(encoding="utf-8"))
        except AcceptanceError as error:
            seen.append(f"{path.name}: {error}")
            continue
        if not record.satisfies_gate_guard:
            seen.append(f"{path.name}: the test did not pass on GPUs with a mixed relay")
            continue
        try:
            covered = record.code_commit == code.commit or (
                is_ancestor(record.code_commit, code.commit, root)
                and not code_differs(record.code_commit, code.commit)
            )
        except ProvenanceError as error:
            seen.append(f"{path.name}: {error}")
            continue
        if covered:
            return
        seen.append(
            f"{path.name}: measured on {record.code_commit[:12]}, and the code that affects "
            "results has changed since"
        )
    looked = "; ".join(seen) if seen else f"no record in {ACCEPTANCE_DIR}/"
    raise GateRunRefusedError(
        f"a {gate} run may not start until the relay acceptance test has passed on Colab for "
        f"this code and its record is committed ({looked}). The test on a CPU does not count."
    )
