"""The G0 benchmark (FR-BEN-01 to FR-BEN-05, NFR-10), on a CPU with the tiny model."""

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from cassandra_enos.accounts import AccountLabelError, validate_account_label
from cassandra_enos.bench import (
    BenchError,
    BenchRecord,
    append_to_log,
    format_record,
    read_log,
    run_benchmark,
    tokens_per_compute_unit,
)
from cassandra_enos.config import Config
from cassandra_enos.device import DeviceInfo
from cassandra_enos.provenance import CodeState, UncommittedChangesError
from cassandra_enos.run import prepare_run
from cassandra_enos.trainer import Trainer

from .conftest import CLEAN_CODE, REPO, TickingClock

SHARED_LOG = REPO / "registry" / "benchmark_log.jsonl"
T4 = DeviceInfo("cuda", "Tesla T4", "T4", 15 * 10**9, ("fp16", "fp32"))
L4 = DeviceInfo("cuda", "NVIDIA L4", "L4", 22 * 10**9, ("bf16", "fp16", "fp32"))
A100 = DeviceInfo("cuda", "NVIDIA A100-SXM4-40GB", "A100", 40 * 10**9, ("bf16", "fp16", "fp32"))


def bench(tiny_config: Config, tmp_path: Path, **overrides: Any) -> BenchRecord:
    arguments: dict[str, Any] = {
        "account": "member-a",
        "burn_rate": 1.71,
        "cache_dir": tmp_path / "cache",
        "sizes": (2, 4),
        "steps": 4,
        "warmup_steps": 1,
        "time_budget_seconds": None,
        "code": CLEAN_CODE,
        "clock": TickingClock(0.25),
    }
    arguments.update(overrides)
    return run_benchmark(tiny_config, **arguments)


def test_tokens_per_compute_unit_follows_from_the_burn_rate() -> None:
    # 1,000 tokens a second for an hour, at 2 units an hour, is 1.8M tokens a unit.
    assert tokens_per_compute_unit(1000.0, 2.0) == pytest.approx(1_800_000.0)
    assert tokens_per_compute_unit(1000.0, 1.0) == 2 * tokens_per_compute_unit(1000.0, 2.0)
    for bad in (0.0, -1.0):
        with pytest.raises(BenchError, match="burn rate"):
            tokens_per_compute_unit(1000.0, bad)


def test_the_benchmark_times_each_size_and_reports_the_fastest(
    tiny_config: Config, tmp_path: Path
) -> None:
    record = bench(tiny_config, tmp_path)

    assert [point.batch_size for point in record.sweep] == [2, 4]
    for point in record.sweep:
        assert point.fits
        assert point.steps == 4, "the timed steps are a fixed number"
        assert point.tokens_per_second is not None
        assert point.tokens_per_second > 0
        assert point.estimated_memory_bytes > 0
        assert point.peak_memory_bytes is None, "there is no GPU here to read memory from"
    best = max(record.sweep, key=lambda point: point.tokens_per_second or 0.0)
    assert (record.batch_size, record.tokens_per_second) == (
        best.batch_size,
        best.tokens_per_second,
    )
    assert record.tokens_per_compute_unit == pytest.approx(record.tokens_per_second * 3600 / 1.71)


def test_a_benchmark_record_carries_every_required_field(
    tiny_config: Config, tmp_path: Path
) -> None:
    record = bench(tiny_config, tmp_path)
    line = record.to_json_line()
    assert "\n" not in line
    data = json.loads(line)

    # The fields of FR-BEN-04, by the names the record uses.
    assert data["account"] == "member-a"
    assert data["gpu_type"] == "cpu"
    assert data["date"].startswith("20")
    assert data["date"].endswith("+00:00")
    assert data["tokens_per_second"] > 0
    assert "peak_memory_bytes" in data
    assert data["burn_rate"] == 1.71
    assert data["tokens_per_compute_unit"] > 0
    assert data["code_commit"] == "c" * 40
    # What makes two records comparable.
    assert data["config"] == "tiny"
    assert data["config_hash"] == tiny_config.canonical_hash()
    assert data["precision"] == "fp32"
    assert data["compiled"] is False
    assert data["parameters"] == 147_650
    assert data["torch_version"] == torch.__version__
    assert BenchRecord.from_json_line(line) == record


def test_an_email_address_is_never_accepted_as_an_account(
    tiny_config: Config, tmp_path: Path
) -> None:
    with pytest.raises(AccountLabelError, match="never by an email address"):
        bench(tiny_config, tmp_path, account="someone@example.invalid")
    for bad in ("", "has space", "-leading", "x" * 33):
        with pytest.raises(AccountLabelError):
            validate_account_label(bad)
    assert validate_account_label("member-a_2") == "member-a_2"

    record = bench(tiny_config, tmp_path)
    forged = record.to_json_line().replace("member-a", "someone@example.invalid")
    with pytest.raises(AccountLabelError):
        BenchRecord.from_json_line(forged)


def test_invalid_sweeps_are_refused(tiny_config: Config, tmp_path: Path) -> None:
    for sizes in ((), (4, 2), (2, 2), (0, 2)):
        with pytest.raises(BenchError, match="batch sizes"):
            bench(tiny_config, tmp_path, sizes=sizes)
    with pytest.raises(BenchError, match="at least one timed step"):
        bench(tiny_config, tmp_path, steps=0)
    with pytest.raises(BenchError, match="burn rate"):
        bench(tiny_config, tmp_path, burn_rate=0.0)


def fail_from(size: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make training run out of memory at ``size`` sequences or more."""
    real_train = Trainer.train

    def train(self: Trainer, *args: Any, **kwargs: Any) -> Any:
        if self.config.train.batch_size >= size:
            raise torch.OutOfMemoryError("simulated")
        return real_train(self, *args, **kwargs)

    monkeypatch.setattr(Trainer, "train", train)


def test_the_sweep_stops_at_the_first_size_that_does_not_fit(
    tiny_config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fail_from(4, monkeypatch)
    record = bench(tiny_config, tmp_path, sizes=(2, 4, 8))

    assert [(point.batch_size, point.fits) for point in record.sweep] == [(2, True), (4, False)]
    assert record.sweep[1].note == "out of memory"
    assert record.sweep[1].tokens_per_second is None
    assert record.batch_size == 2, "the headline is the largest size that was measured"
    assert "out of memory" in format_record(record)


def test_a_benchmark_where_nothing_fits_reports_that(
    tiny_config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fail_from(1, monkeypatch)
    with pytest.raises(BenchError, match="no batch size fitted"):
        bench(tiny_config, tmp_path)


def test_the_time_budget_bounds_the_sweep(tiny_config: Config, tmp_path: Path) -> None:
    """With a clock that jumps a minute per reading, a ten-minute budget cuts the sweep short."""
    record = bench(
        tiny_config,
        tmp_path,
        sizes=(2, 4, 8),
        steps=50,
        time_budget_seconds=600.0,
        clock=TickingClock(60.0),
    )
    assert len(record.sweep) < 3 or any(point.steps < 50 for point in record.sweep)
    assert all(point.steps >= 1 for point in record.sweep)
    assert any("time budget" in point.note for point in record.sweep)


def test_uncommitted_code_is_refused_unless_allowed_and_then_recorded(
    tiny_config: Config, tmp_path: Path
) -> None:
    dirty = CodeState(commit="d" * 40, dirty=True, dirty_paths=("src/x.py",))
    with pytest.raises(UncommittedChangesError):
        bench(tiny_config, tmp_path, code=dirty)
    record = bench(tiny_config, tmp_path, code=dirty, allow_dirty=True, sizes=(2,))
    assert record.code_dirty is True
    assert "uncommitted changes" in format_record(record)


def test_the_summary_shows_the_sweep_and_the_headline(tiny_config: Config, tmp_path: Path) -> None:
    text = format_record(bench(tiny_config, tmp_path))
    assert "tokens/s" in text
    assert "peak memory" in text
    assert "tokens per compute unit" in text
    assert "member-a" in text


# The benchmark config (FR-BEN-01, FR-BEN-03)


def test_the_benchmark_config_is_ready_and_has_the_gate_g1_model_shape() -> None:
    config = Config.named("bench")
    config.require_ready()
    assert config.model == Config.named("g1").model
    assert config.tokenizer == Config.named("g1").tokenizer
    assert config.meta.gate == "G0"


@pytest.mark.parametrize(
    ("device", "precision"), [(T4, "fp16"), (L4, "bf16"), (A100, "bf16")], ids=["T4", "L4", "A100"]
)
def test_the_same_config_is_accepted_on_every_gpu_type(
    tmp_path: Path, device: DeviceInfo, precision: str
) -> None:
    """bf16 where the GPU has it, fp16 on a T4. Checked without a GPU: nothing is trained."""
    setup = prepare_run(
        Config.named("bench"),
        seed=0,
        cache_dir=tmp_path,
        device=device,
        code=CLEAN_CODE,
        allow_memory_overrun=True,
    )
    assert setup.precision == precision
    assert setup.parameters.total == 277_921_542


# The shared log (FR-BEN-04)


def test_records_append_to_a_log_one_line_each(tiny_config: Config, tmp_path: Path) -> None:
    log = tmp_path / "logs" / "benchmark_log.jsonl"
    first = bench(tiny_config, tmp_path, sizes=(2,))
    second = bench(tiny_config, tmp_path, sizes=(2,), account="member-b")
    append_to_log(log, first)
    append_to_log(log, second)
    assert len(log.read_text().splitlines()) == 2
    assert read_log(log) == [first, second]


def test_the_shared_benchmark_log_in_the_repository_is_valid() -> None:
    """Every line a member commits must parse and name its account by a label."""
    for record in read_log(SHARED_LOG):
        assert record.tokens_per_compute_unit > 0
        assert record.code_commit
