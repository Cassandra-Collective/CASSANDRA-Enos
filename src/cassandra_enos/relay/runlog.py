"""The run log: one line per segment (FR-RLY-12).

``runs/<run>/runlog.jsonl`` records what each segment did and what it cost:
who trained, on which GPU, from which step to which, how fast, for how many
compute units, when, and why it stopped. Accounting is summed from it
(NFR-15), and it is copied to the repository at each gate.

A line is identified by its epoch and its session. Adding a line that is
already there does nothing, so a writer that is unsure whether its line
arrived can simply add it again. The baton relies on this: lines reach the
log only through ``baton.settle``, never from a holder directly.

Adding a line is not one of the five storage operations. It is done with
them: read the log with its version, add the line, and write it back only if
the version is unchanged.
"""

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from cassandra_enos.accounts import validate_account_label
from cassandra_enos.relay.checkpoint import run_prefix
from cassandra_enos.relay.storage import Storage, VersionConflictError

RUNLOG_SCHEMA = 1
SESSION_LOST = "session_lost"
NON_FINITE_LOSS = "non_finite_loss"
PUBLISH_FAILED = "publish_failed"
REFUSED = "refused"
ERROR = "error"
STOP_REASONS = (
    "completed",
    "step_budget",
    "time_budget",
    "stop_requested",
    NON_FINITE_LOSS,
    # The session died. The next holder wrote this line from the baton.
    SESSION_LOST,
    # A checkpoint could not be stored, so the segment ends at an earlier one.
    PUBLISH_FAILED,
    # The baton was claimed, then a resume check refused to train.
    REFUSED,
    # Training raised an error.
    ERROR,
)
# The GPU type of a segment that used no device: a baton freed by command.
NO_DEVICE = "none"
_APPEND_TRIES = 8


class RunLogError(RuntimeError):
    """The run log cannot be read, or a line is not valid."""


def iso_time(seconds: float) -> str:
    """A wall-clock time as it is written in records: UTC, to the second."""
    return datetime.fromtimestamp(seconds, tz=UTC).isoformat(timespec="seconds")


@dataclass(frozen=True)
class SegmentRecord:
    """One line of the run log: one segment of one run."""

    run: str
    # The baton epoch the segment trained under, and its session. Together
    # they identify the line.
    epoch: int
    session: str
    # A label, never an email address (NFR-10).
    account: str
    gpu_type: str
    # The precision the segment computed in.
    precision: str
    start_step: int
    end_step: int
    tokens_trained: int
    # Training speed as the trainer measured it, over training time only.
    tokens_per_second: float
    # Compute units per hour, as the member read it from Colab.
    burn_rate: float
    # From claiming the baton to releasing it. For a lost session, to its
    # last heartbeat: the last moment the store has proof of.
    seconds: float
    # burn_rate x seconds / 3600.
    compute_units: float
    start_time: str
    end_time: str
    stop_reason: str
    # Whether the segment began by taking the baton over (FR-RLY-08).
    takeover: bool
    # Whether it resumed from an older checkpoint than the newest (FR-RLY-10).
    fallback: bool
    # The gate the run's config belongs to, for accounting. Empty for none.
    gate: str
    config_hash: str
    seed: int
    code_commit: str
    torch_version: str
    # Each explicit override the segment started with (FR-TRN-06, FR-MOD-09).
    overrides: tuple[str, ...] = ()
    # Whether the segment was asked to train with torch.compile. It is what
    # the session asked for, so it is known even for a session that died.
    # A line written before the field existed reads as False: nothing
    # compiled had been through the relay then.
    compiled: bool = False
    schema: int = RUNLOG_SCHEMA

    def __post_init__(self) -> None:
        validate_account_label(self.account)
        if self.stop_reason not in STOP_REASONS:
            raise RunLogError(f"unknown stop reason {self.stop_reason!r}")
        if not 0 <= self.start_step <= self.end_step:
            raise RunLogError(
                f"a segment cannot run from step {self.start_step} to step {self.end_step}"
            )
        for name in ("tokens_trained", "tokens_per_second", "burn_rate", "seconds"):
            if not getattr(self, name) >= 0:
                raise RunLogError(f"{name} must not be negative")
        expected = self.burn_rate * self.seconds / 3600.0
        if not math.isclose(self.compute_units, expected, rel_tol=1e-9, abs_tol=1e-12):
            raise RunLogError("compute_units is not burn_rate x seconds / 3600")
        if not self.session or self.epoch < 1:
            raise RunLogError("a segment needs its session and its epoch")

    @property
    def identity(self) -> tuple[int, str]:
        return (self.epoch, self.session)

    @property
    def lost(self) -> bool:
        """Whether the session died, so its cost is a lower bound."""
        return self.stop_reason == SESSION_LOST

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["overrides"] = list(self.overrides)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SegmentRecord":
        if not isinstance(data, dict) or data.get("schema") != RUNLOG_SCHEMA:
            raise RunLogError("unsupported run-log line")
        try:
            return cls(**{**data, "overrides": tuple(data.get("overrides", ()))})
        except TypeError as error:
            raise RunLogError(f"a run-log line has the wrong fields: {error}") from error

    def to_json_line(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)


def build_segment_record(
    *,
    started_at: float,
    ended_at: float,
    burn_rate: float,
    **fields: Any,
) -> SegmentRecord:
    """A record whose hours and compute units follow from its two times."""
    seconds = max(0.0, ended_at - started_at)
    return SegmentRecord(
        burn_rate=burn_rate,
        seconds=seconds,
        compute_units=burn_rate * seconds / 3600.0,
        start_time=iso_time(started_at),
        end_time=iso_time(ended_at),
        **fields,
    )


def runlog_key(run: str) -> str:
    return f"{run_prefix(run)}/runlog.jsonl"


def parse_run_log(data: bytes, run: str) -> list[SegmentRecord]:
    records = []
    for number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = SegmentRecord.from_dict(json.loads(line))
        except (ValueError, RunLogError) as error:
            raise RunLogError(f"run log of {run!r}, line {number}: {error}") from error
        if record.run != run:
            raise RunLogError(f"run log of {run!r}, line {number} belongs to {record.run!r}")
        records.append(record)
    return records


def read_run_log(storage: Storage, run: str) -> list[SegmentRecord]:
    """Every segment of ``run``, in the order the lines were added."""
    found = storage.get_versioned(runlog_key(run))
    return [] if found is None else parse_run_log(found.data, run)


def append_segments(storage: Storage, run: str, records: Sequence[SegmentRecord]) -> int:
    """Add the lines that are not in the log yet, and return how many were added.

    A record whose epoch and session are already in the log is left out, so
    calling this again with the same records changes nothing.
    """
    for _ in range(_APPEND_TRIES):
        found = storage.get_versioned(runlog_key(run))
        present = [] if found is None else parse_run_log(found.data, run)
        known = {record.identity for record in present}
        missing = []
        for record in records:
            if record.run != run:
                raise RunLogError(f"a line of run {record.run!r} was given to run {run!r}")
            if record.identity not in known:
                known.add(record.identity)
                missing.append(record)
        if not missing:
            return 0
        lines = [record.to_json_line() for record in (*present, *missing)]
        try:
            storage.conditional_put(
                runlog_key(run),
                ("\n".join(lines) + "\n").encode("utf-8"),
                expected_version=None if found is None else found.version,
            )
        except VersionConflictError:
            # Someone else added a line, or the refusal was spurious. Read again.
            continue
        return len(missing)
    raise RunLogError(f"the run log of {run!r} kept changing; the line was not added")
