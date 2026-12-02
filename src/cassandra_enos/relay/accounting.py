"""Accounting: what the runs cost, summed from the run logs (NFR-15).

Compute units, GPU hours and tokens are summed per run, per gate and per
account. Nothing here is measured or estimated: every figure is a sum of
run-log lines.

Hours are wall-clock hours by GPU type. ``l4_hours`` is the hours on L4 cards
only; hours on other types are not converted into it. Compute units are the
one total across GPU types.

A segment whose session died is counted only up to its last heartbeat, so its
cost is a lower bound. Every sum says how many such segments it contains.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from cassandra_enos.relay.runlog import NO_DEVICE, SegmentRecord, read_run_log
from cassandra_enos.relay.storage import Storage

_RUNLOG_SUFFIX = "/runlog.jsonl"
NO_GATE = "(no gate)"


@dataclass(frozen=True)
class Usage:
    """The cost of a set of segments."""

    segments: int
    # Segments whose session died. Their hours and units are lower bounds.
    lost_segments: int
    compute_units: float
    gpu_hours_by_type: dict[str, float]
    tokens_trained: int

    @property
    def l4_hours(self) -> float:
        """Hours on L4 cards only."""
        return self.gpu_hours_by_type.get("L4", 0.0)

    @property
    def is_lower_bound(self) -> bool:
        return self.lost_segments > 0


def summarise(records: Iterable[SegmentRecord]) -> Usage:
    segments = lost = tokens = 0
    units = 0.0
    hours: dict[str, float] = {}
    for record in records:
        segments += 1
        lost += record.lost
        tokens += record.tokens_trained
        units += record.compute_units
        if record.gpu_type != NO_DEVICE:
            hours[record.gpu_type] = hours.get(record.gpu_type, 0.0) + record.seconds / 3600.0
    return Usage(
        segments=segments,
        lost_segments=lost,
        compute_units=units,
        gpu_hours_by_type=dict(sorted(hours.items())),
        tokens_trained=tokens,
    )


def _grouped(
    records: Iterable[SegmentRecord], key: Callable[[SegmentRecord], str]
) -> dict[str, Usage]:
    groups: dict[str, list[SegmentRecord]] = {}
    for record in records:
        groups.setdefault(key(record), []).append(record)
    return {name: summarise(group) for name, group in sorted(groups.items())}


def by_run(records: Iterable[SegmentRecord]) -> dict[str, Usage]:
    return _grouped(records, lambda record: record.run)


def by_gate(records: Iterable[SegmentRecord]) -> dict[str, Usage]:
    return _grouped(records, lambda record: record.gate or NO_GATE)


def by_account(records: Iterable[SegmentRecord]) -> dict[str, Usage]:
    return _grouped(records, lambda record: record.account)


def run_usage(storage: Storage, run: str) -> Usage:
    """The cost of one run so far. This is what a result record states (FR-EVL-06)."""
    return summarise(read_run_log(storage, run))


def read_all_run_logs(storage: Storage) -> list[SegmentRecord]:
    """Every segment of every run in the store."""
    records: list[SegmentRecord] = []
    for key in storage.list_keys("runs/"):
        parts = key.split("/")
        if len(parts) == 3 and key.endswith(_RUNLOG_SUFFIX):
            records.extend(read_run_log(storage, parts[1]))
    return records
