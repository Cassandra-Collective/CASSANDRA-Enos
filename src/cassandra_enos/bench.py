"""The G0 benchmark (FR-BEN-01 to FR-BEN-05).

G0 has no pass line. It measures how many tokens one compute unit buys on a
GPU type, which decides the hardware every later run uses.

The benchmark drives the one trainer through a config. For each batch size in
a sweep it trains a few warm-up steps, then times a fixed number of steps and
reads the peak GPU memory. It stops at the first size that does not fit. The
record keeps every size tried and reports the fastest as the headline.

Everything here has run only on a CPU with a tiny model. Out-of-memory
handling and the memory readings are written for a GPU and are unverified
until the benchmark runs on Colab.
"""

import gc
import json
import platform
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from cassandra_enos.accounts import validate_account_label
from cassandra_enos.clock import Clock, SystemClock
from cassandra_enos.config import Config
from cassandra_enos.device import DeviceInfo, detect_device
from cassandra_enos.metrics import ListSink
from cassandra_enos.provenance import CodeState
from cassandra_enos.run import prepare_run
from cassandra_enos.trainer import SegmentBudget, Trainer

BENCH_SCHEMA = 1
DEFAULT_SIZES = (4, 8, 16, 32)


class BenchError(RuntimeError):
    """The benchmark could not produce a measurement."""


@dataclass(frozen=True)
class BenchPoint:
    """One batch size of the sweep."""

    # Sequences per forward pass.
    batch_size: int
    fits: bool
    # Steps that were timed. Warm-up steps are not counted.
    steps: int
    tokens_per_second: float | None
    peak_memory_bytes: int | None
    # The arithmetic estimate for this size, kept beside the reading to calibrate it.
    estimated_memory_bytes: int
    seconds: float
    note: str = ""


@dataclass(frozen=True)
class BenchRecord:
    """One line of the benchmark log (FR-BEN-04)."""

    account: str
    gpu_type: str
    gpu_name: str
    date: str
    # The headline numbers: those of the fastest batch size that fitted.
    tokens_per_second: float
    peak_memory_bytes: int | None
    batch_size: int
    # Compute units per hour, as entered by the member (FR-BEN-02).
    burn_rate: float
    tokens_per_compute_unit: float
    code_commit: str
    code_dirty: bool
    config: str
    config_hash: str
    precision: str
    compiled: bool
    context_length: int
    parameters: int
    warmup_steps: int
    sweep: tuple[BenchPoint, ...]
    torch_version: str
    python_version: str
    schema: int = BENCH_SCHEMA

    def to_json_line(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, allow_nan=False)

    @classmethod
    def from_json_line(cls, line: str) -> "BenchRecord":
        data: dict[str, Any] = json.loads(line)
        if data.get("schema") != BENCH_SCHEMA:
            raise BenchError(f"unsupported benchmark-record schema {data.get('schema')!r}")
        data["sweep"] = tuple(BenchPoint(**point) for point in data["sweep"])
        record = cls(**data)
        validate_account_label(record.account)
        return record


def tokens_per_compute_unit(tokens_per_second: float, burn_rate: float) -> float:
    """Tokens trained per Colab compute unit, from the units burned per hour (FR-BEN-02)."""
    if burn_rate <= 0:
        raise BenchError("the burn rate must be a positive number of compute units per hour")
    return tokens_per_second * 3600.0 / burn_rate


def _release(device: DeviceInfo) -> None:
    gc.collect()
    if device.kind == "cuda":
        torch.cuda.empty_cache()


def _synchronise(device: DeviceInfo) -> None:
    if device.kind == "cuda":
        torch.cuda.synchronize()


def measure_point(
    config: Config,
    batch_size: int,
    *,
    steps: int,
    warmup_steps: int,
    time_cap_seconds: float | None,
    cache_dir: Path,
    device: DeviceInfo,
    code: CodeState,
    allow_dirty: bool,
    compile_model: bool,
    clock: Clock,
) -> BenchPoint:
    """Train ``warmup_steps`` then time up to ``steps`` steps at one batch size."""
    sized = config.with_overrides(
        {
            "train.batch_size": batch_size,
            "train.micro_batch_size": batch_size,
            # One step more than is trained, so the end-of-run validation never starts.
            "train.total_steps": warmup_steps + steps + 1,
            "eval.val_interval": 0,
            "log.log_interval": warmup_steps + steps + 1,
        }
    )
    # The estimate is what is being calibrated, so it may not stop the sweep:
    # a size that truly does not fit is caught as an out-of-memory error.
    setup = prepare_run(
        sized,
        seed=0,
        cache_dir=cache_dir,
        device=device,
        code=code,
        allow_dirty=allow_dirty,
        allow_memory_overrun=True,
        keep_shards=True,
    )
    estimate = setup.memory.total
    started = clock.monotonic()
    trainer: Trainer | None = None
    try:
        if device.kind == "cuda":
            torch.cuda.reset_peak_memory_stats()
        trainer = Trainer(setup, clock=clock, metrics=ListSink(), compile_model=compile_model)
        trainer.train(SegmentBudget(max_steps=warmup_steps))
        _synchronise(device)
        timed_from = clock.monotonic()
        report = trainer.train(SegmentBudget(max_steps=steps, time_seconds=time_cap_seconds))
        _synchronise(device)
        elapsed = clock.monotonic() - timed_from
    except torch.OutOfMemoryError:
        del trainer
        _release(device)
        return BenchPoint(
            batch_size=batch_size,
            fits=False,
            steps=0,
            tokens_per_second=None,
            peak_memory_bytes=None,
            estimated_memory_bytes=estimate,
            seconds=clock.monotonic() - started,
            note="out of memory",
        )

    timed_steps = report.end_step - report.start_step
    if report.stop_reason == "non_finite_loss" or timed_steps == 0 or elapsed <= 0:
        raise BenchError(
            f"batch size {batch_size}: no step could be timed (stopped: {report.stop_reason})"
        )
    peak = report.peak_memory_bytes
    del trainer
    _release(device)
    return BenchPoint(
        batch_size=batch_size,
        fits=True,
        steps=timed_steps,
        tokens_per_second=report.tokens_trained / elapsed,
        peak_memory_bytes=peak,
        estimated_memory_bytes=estimate,
        seconds=clock.monotonic() - started,
        note="" if timed_steps == steps else "stopped early by the time budget",
    )


def run_benchmark(
    config: Config,
    *,
    account: str,
    burn_rate: float,
    cache_dir: Path,
    sizes: Sequence[int] = DEFAULT_SIZES,
    steps: int = 30,
    warmup_steps: int = 5,
    time_budget_seconds: float | None = 600.0,
    compile_model: bool = False,
    allow_dirty: bool = False,
    device: DeviceInfo | None = None,
    code: CodeState | None = None,
    clock: Clock | None = None,
) -> BenchRecord:
    """Sweep ``sizes`` on this machine's device and return the benchmark record."""
    validate_account_label(account)
    tokens_per_compute_unit(1.0, burn_rate)
    if not sizes or any(size < 1 for size in sizes) or list(sizes) != sorted(set(sizes)):
        raise BenchError("batch sizes must be positive, distinct and in increasing order")
    if steps < 1 or warmup_steps < 0:
        raise BenchError("the benchmark needs at least one timed step")

    clock = clock or SystemClock()
    device = device or detect_device()
    first = prepare_run(
        config.with_overrides({"train.batch_size": sizes[0], "train.micro_batch_size": sizes[0]}),
        seed=0,
        cache_dir=cache_dir,
        device=device,
        code=code,
        allow_dirty=allow_dirty,
        allow_memory_overrun=True,
    )

    started = clock.monotonic()
    points: list[BenchPoint] = []
    for index, size in enumerate(sizes):
        cap: float | None = None
        if time_budget_seconds is not None:
            remaining = time_budget_seconds - (clock.monotonic() - started)
            if remaining <= 0:
                break
            cap = remaining / (len(sizes) - index)
        point = measure_point(
            config,
            size,
            steps=steps,
            warmup_steps=warmup_steps,
            time_cap_seconds=cap,
            cache_dir=cache_dir,
            device=device,
            code=first.code,
            allow_dirty=allow_dirty,
            compile_model=compile_model,
            clock=clock,
        )
        points.append(point)
        if not point.fits:
            # A larger batch will not fit either.
            break

    fitted = [point for point in points if point.fits and point.tokens_per_second is not None]
    if not fitted:
        raise BenchError("no batch size fitted on this device, so nothing was measured")
    best = max(fitted, key=lambda point: point.tokens_per_second or 0.0)
    assert best.tokens_per_second is not None

    return BenchRecord(
        account=account,
        gpu_type=device.gpu_type,
        gpu_name=device.name,
        date=datetime.fromtimestamp(clock.now(), tz=UTC).isoformat(timespec="seconds"),
        tokens_per_second=best.tokens_per_second,
        peak_memory_bytes=best.peak_memory_bytes,
        batch_size=best.batch_size,
        burn_rate=burn_rate,
        tokens_per_compute_unit=tokens_per_compute_unit(best.tokens_per_second, burn_rate),
        code_commit=first.code.commit,
        code_dirty=first.code.dirty,
        config=config.meta.name,
        config_hash=config.canonical_hash(),
        precision=first.precision,
        compiled=compile_model,
        context_length=config.model.context_length,
        parameters=first.parameters.total,
        warmup_steps=warmup_steps,
        sweep=tuple(points),
        torch_version=torch.__version__,
        python_version=platform.python_version(),
    )


def format_record(record: BenchRecord) -> str:
    """A readable summary of one benchmark record."""
    gib = 1 << 30
    lines = [
        f"account {record.account}   GPU {record.gpu_type} ({record.gpu_name})   "
        f"{record.precision}{'   compiled' if record.compiled else ''}",
        f"config {record.config}   {record.parameters:,} parameters   "
        f"context {record.context_length}   commit {record.code_commit[:12]}"
        f"{' (uncommitted changes)' if record.code_dirty else ''}",
        "",
        "  batch   steps   tokens/s   peak memory   estimate   note",
    ]
    for point in record.sweep:
        rate = "-" if point.tokens_per_second is None else f"{point.tokens_per_second:,.0f}"
        peak = (
            "-" if point.peak_memory_bytes is None else f"{point.peak_memory_bytes / gib:.2f} GiB"
        )
        lines.append(
            f"  {point.batch_size:>5}   {point.steps:>5}   {rate:>8}   {peak:>11}   "
            f"{point.estimated_memory_bytes / gib:>5.2f} GiB   {point.note}"
        )
    lines += [
        "",
        f"best: batch {record.batch_size}, {record.tokens_per_second:,.0f} tokens per second",
        f"at {record.burn_rate:g} compute units per hour: "
        f"{record.tokens_per_compute_unit:,.0f} tokens per compute unit",
    ]
    return "\n".join(lines)


def read_log(path: Path) -> list[BenchRecord]:
    """Every record of a benchmark log. Blank lines are ignored."""
    return [
        BenchRecord.from_json_line(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def append_to_log(path: Path, record: BenchRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(record.to_json_line() + "\n")
