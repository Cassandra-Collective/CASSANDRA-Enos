"""Where the trainer sends its log records (FR-TRN-05, NFR-13)."""

import json
from pathlib import Path
from typing import Any, Protocol

Record = dict[str, Any]


class MetricsSink(Protocol):
    def log(self, record: Record) -> None: ...


class ListSink:
    """Keeps records in memory. For tests."""

    def __init__(self) -> None:
        self.records: list[Record] = []

    def log(self, record: Record) -> None:
        self.records.append(record)

    def of_kind(self, kind: str) -> list[Record]:
        return [record for record in self.records if record["kind"] == kind]


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    minutes, secs = divmod(int(max(seconds, 0.0)), 60)
    return f"{minutes}m{secs:02d}s"


def format_record(record: Record) -> str:
    """One readable line: what a member watches during a segment (NFR-13)."""
    if record["kind"] == "val":
        return f"step {record['step']:>7}  val loss {record['val_loss']:.4f}"
    memory = record.get("gpu_memory_bytes")
    memory_text = "-" if memory is None else f"{memory / (1 << 30):.2f} GiB"
    return (
        f"step {record['step']:>7}  loss {record['loss']:.4f}  "
        f"lr x{record['lr_multiplier']:.3f}  {record['tokens_per_second']:,.0f} tok/s  "
        f"mem {memory_text}  next checkpoint {_duration(record['seconds_to_next_checkpoint'])}  "
        f"budget left {_duration(record['seconds_left_in_budget'])}"
    )


class ConsoleSink:
    def log(self, record: Record) -> None:
        print(format_record(record), flush=True)


class JsonlSink:
    """Appends each record as one JSON line."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path

    def log(self, record: Record) -> None:
        with self._path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


class TeeSink:
    def __init__(self, *sinks: MetricsSink) -> None:
        self._sinks = sinks

    def log(self, record: Record) -> None:
        for sink in self._sinks:
            sink.log(record)
