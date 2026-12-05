"""The run log and accounting (FR-RLY-12, NFR-10, NFR-15). No model is involved."""

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from cassandra_enos.accounts import AccountLabelError
from cassandra_enos.eval.record import build_result_record
from cassandra_enos.relay.accounting import (
    NO_GATE,
    by_account,
    by_gate,
    by_run,
    read_all_run_logs,
    run_usage,
    summarise,
)
from cassandra_enos.relay.local import LocalFolderStorage
from cassandra_enos.relay.runlog import (
    RunLogError,
    SegmentRecord,
    append_segments,
    build_segment_record,
    read_run_log,
    runlog_key,
)
from cassandra_enos.relay.storage import VersionConflictError

RUN = "g1-seed0"
START = 1_800_000_000.0


def record(epoch: int = 1, **changes: Any) -> SegmentRecord:
    """One hour on an L4 at 4 compute units an hour, 100 steps of 1,000 tokens."""
    fields: dict[str, Any] = {
        "run": RUN,
        "epoch": epoch,
        "session": f"session-{epoch}",
        "account": "member-a",
        "gpu_type": "L4",
        "precision": "bf16",
        "start_step": (epoch - 1) * 100,
        "end_step": epoch * 100,
        "tokens_trained": 100_000,
        "tokens_per_second": 31.5,
        "burn_rate": 4.0,
        "started_at": START + (epoch - 1) * 3600,
        "ended_at": START + epoch * 3600,
        "stop_reason": "time_budget",
        "takeover": False,
        "fallback": False,
        "gate": "G1",
        "config_hash": "c" * 64,
        "seed": 0,
        "code_commit": "a" * 40,
        "torch_version": "2.10.0",
    }
    fields.update(changes)
    return build_segment_record(**fields)


@pytest.fixture
def storage(tmp_path: Path) -> LocalFolderStorage:
    return LocalFolderStorage(tmp_path / "store")


# The line (FR-RLY-12)


def test_a_line_carries_everything_the_requirement_lists() -> None:
    line = json.loads(record(overrides=("uncommitted_code",)).to_json_line())
    required = {
        "account": "member-a",
        "gpu_type": "L4",
        "start_step": 0,
        "end_step": 100,
        "tokens_per_second": 31.5,
        "compute_units": 4.0,
        "start_time": "2027-01-15T08:00:00+00:00",
        "end_time": "2027-01-15T09:00:00+00:00",
        "stop_reason": "time_budget",
        # The SRS record also asks for these two flags.
        "takeover": False,
        "fallback": False,
    }
    for name, value in required.items():
        assert line[name] == value, name
    assert line["overrides"] == ["uncommitted_code"], "overrides are recorded (FR-TRN-06)"
    assert (line["seconds"], line["burn_rate"], line["tokens_trained"]) == (3600.0, 4.0, 100_000)
    assert "\n" not in record().to_json_line()


def test_compute_units_are_the_burn_rate_times_the_hours() -> None:
    assert record(burn_rate=11.5, ended_at=START + 1800).compute_units == pytest.approx(5.75)
    assert record(burn_rate=0.0).compute_units == 0.0, "a CPU segment costs nothing"
    with pytest.raises(RunLogError, match="compute_units"):
        SegmentRecord.from_dict({**record().to_dict(), "compute_units": 99.0})


def test_a_line_survives_a_round_trip() -> None:
    original = record(overrides=("memory", "uncommitted_code"), takeover=True)
    assert SegmentRecord.from_dict(json.loads(original.to_json_line())) == original


def test_a_line_says_whether_the_segment_was_compiled() -> None:
    """The acceptance test must know which segments used torch.compile (FR-RLY-16)."""
    assert json.loads(record().to_json_line())["compiled"] is False
    compiled = record(compiled=True)
    assert SegmentRecord.from_dict(json.loads(compiled.to_json_line())).compiled is True
    # A line written before the field existed.
    old = record().to_dict()
    del old["compiled"]
    assert SegmentRecord.from_dict(old).compiled is False


def test_an_account_is_a_label_never_an_email_address() -> None:
    with pytest.raises(AccountLabelError, match="never by an email address"):
        record(account="someone@example.com")


@pytest.mark.parametrize(
    "changes",
    [
        {"stop_reason": "bored"},
        {"start_step": 200},
        {"start_step": -1},
        {"tokens_trained": -5},
        {"burn_rate": -1.0},
        {"session": ""},
        {"epoch": 0},
    ],
    ids=["reason", "backwards", "negative-step", "tokens", "burn-rate", "session", "epoch"],
)
def test_a_line_that_makes_no_sense_is_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(RunLogError):
        record(**changes)


# The log


def test_lines_are_added_in_order_and_read_back(storage: LocalFolderStorage) -> None:
    assert read_run_log(storage, RUN) == []
    assert append_segments(storage, RUN, [record(1)]) == 1
    assert append_segments(storage, RUN, [record(2), record(3)]) == 2

    assert read_run_log(storage, RUN) == [record(1), record(2), record(3)]
    text = storage.get(runlog_key(RUN)).decode()
    assert text.count("\n") == 3
    assert text.endswith("\n")
    assert "@" not in text


def test_adding_a_line_that_is_already_there_changes_nothing(
    storage: LocalFolderStorage,
) -> None:
    append_segments(storage, RUN, [record(1), record(2)])
    before = storage.get_versioned(runlog_key(RUN))

    assert append_segments(storage, RUN, [record(2), record(1)]) == 0
    assert storage.get_versioned(runlog_key(RUN)) == before

    # A line is the same line by its epoch and session, whatever else it says.
    assert append_segments(storage, RUN, [record(2, stop_reason="session_lost")]) == 0
    assert append_segments(storage, RUN, [record(2), record(3), record(3)]) == 1
    assert [line.epoch for line in read_run_log(storage, RUN)] == [1, 2, 3]

    # Two sessions can share an epoch on a store without an atomic write.
    assert append_segments(storage, RUN, [record(3, session="another")]) == 1


def test_lines_added_at_the_same_moment_are_all_kept(tmp_path: Path) -> None:
    root = tmp_path / "store"
    writers = 8
    barrier = threading.Barrier(writers)
    failures: list[BaseException] = []

    def add(epoch: int) -> None:
        barrier.wait()
        try:
            append_segments(LocalFolderStorage(root), RUN, [record(epoch)])
        except BaseException as error:
            failures.append(error)

    threads = [threading.Thread(target=add, args=(epoch,)) for epoch in range(1, writers + 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert failures == []
    lines = read_run_log(LocalFolderStorage(root), RUN)
    assert sorted(line.epoch for line in lines) == list(range(1, writers + 1))


def test_a_refusal_that_changed_nothing_is_tried_again(tmp_path: Path) -> None:
    class RefusesOnce(LocalFolderStorage):
        refused = 0

        def conditional_put(self, key: str, data: bytes, *, expected_version: str | None) -> str:
            if self.refused == 0:
                self.refused += 1
                raise VersionConflictError("the store moved, though the log did not")
            return super().conditional_put(key, data, expected_version=expected_version)

    storage = RefusesOnce(tmp_path / "store")
    assert append_segments(storage, RUN, [record(1)]) == 1
    assert read_run_log(storage, RUN) == [record(1)]


def test_a_log_that_cannot_be_read_is_refused(storage: LocalFolderStorage) -> None:
    with pytest.raises(RunLogError, match="was given to run"):
        append_segments(storage, RUN, [record(1, run="another-run")])

    storage.put(runlog_key(RUN), record(1).to_json_line().encode() + b"\nnot json\n")
    with pytest.raises(RunLogError, match="line 2"):
        read_run_log(storage, RUN)
    with pytest.raises(RunLogError, match="line 2"):
        append_segments(storage, RUN, [record(2)])

    storage.put(runlog_key(RUN), record(1, run="another-run").to_json_line().encode())
    with pytest.raises(RunLogError, match="belongs to"):
        read_run_log(storage, RUN)

    storage.put(runlog_key(RUN), b'{"schema": 99}\n')
    with pytest.raises(RunLogError, match="unsupported"):
        read_run_log(storage, RUN)


# Accounting (NFR-15)


def segments() -> list[SegmentRecord]:
    return [
        # g1-seed0: an hour on an L4, a lost half hour on an L4, two hours on an A100.
        record(1),
        record(2, account="member-b", ended_at=START + 5400, stop_reason="session_lost"),
        record(3, account="member-b", gpu_type="A100", burn_rate=11.0, ended_at=START + 4 * 3600),
        # g2-seed0: an hour on a T4, by member-a.
        record(1, run="g2-seed0", gate="G2", gpu_type="T4", burn_rate=1.5),
        # A run that belongs to no gate.
        record(1, run="scratch", gate="", burn_rate=0.0, gpu_type="cpu"),
    ]


def test_sums_are_per_run_per_gate_and_per_account() -> None:
    lines = segments()

    total = summarise(lines)
    assert total.segments == 5
    assert total.lost_segments == 1
    assert total.compute_units == pytest.approx(4.0 + 2.0 + 22.0 + 1.5 + 0.0)
    assert total.tokens_trained == 500_000

    runs = by_run(lines)
    assert list(runs) == ["g1-seed0", "g2-seed0", "scratch"]
    assert runs["g1-seed0"].compute_units == pytest.approx(28.0)
    assert runs["g1-seed0"].gpu_hours_by_type == pytest.approx({"A100": 2.0, "L4": 1.5})
    assert runs["g1-seed0"].segments == 3

    gates = by_gate(lines)
    assert list(gates) == [NO_GATE, "G1", "G2"]
    assert gates["G1"].compute_units == pytest.approx(28.0)
    assert gates["G2"].gpu_hours_by_type == pytest.approx({"T4": 1.0})

    accounts = by_account(lines)
    assert accounts["member-a"].compute_units == pytest.approx(4.0 + 1.5 + 0.0)
    assert accounts["member-a"].segments == 3
    assert accounts["member-b"].compute_units == pytest.approx(24.0)
    assert accounts["member-b"].gpu_hours_by_type == pytest.approx({"A100": 2.0, "L4": 0.5})


def test_l4_hours_are_hours_on_l4_cards_only() -> None:
    usage = by_run(segments())
    assert usage["g1-seed0"].l4_hours == pytest.approx(1.5), "the two A100 hours are not in it"
    assert usage["g2-seed0"].l4_hours == 0.0, "an hour on a T4 is not an L4-hour"
    assert usage["g2-seed0"].compute_units == pytest.approx(1.5), "but its units are counted"


def test_a_sum_says_when_it_is_a_lower_bound() -> None:
    usage = by_account(segments())
    assert usage["member-b"].lost_segments == 1
    assert usage["member-b"].is_lower_bound
    assert not usage["member-a"].is_lower_bound
    assert summarise([]).segments == 0
    assert summarise([]).gpu_hours_by_type == {}


def test_the_sums_are_read_from_the_run_logs_in_the_store(storage: LocalFolderStorage) -> None:
    lines = segments()
    for run in ("g1-seed0", "g2-seed0", "scratch"):
        append_segments(storage, run, [line for line in lines if line.run == run])
    storage.put("runs/g1-seed0/LATEST", b"not a run log")

    assert sorted(read_all_run_logs(storage), key=lambda line: (line.run, line.epoch)) == sorted(
        lines, key=lambda line: (line.run, line.epoch)
    )
    assert summarise(read_all_run_logs(storage)) == summarise(lines)
    assert run_usage(storage, "g1-seed0") == by_run(lines)["g1-seed0"]
    assert run_usage(storage, "never-trained").segments == 0


def test_a_result_record_takes_its_hours_and_units_from_the_run_log(
    storage: LocalFolderStorage,
) -> None:
    """FR-EVL-06: until now these were typed in by hand."""
    append_segments(storage, RUN, [line for line in segments() if line.run == RUN])
    usage = run_usage(storage, RUN)

    result = build_result_record(
        run=RUN,
        checkpoint_checksum="f" * 64,
        checkpoint_step=300,
        metric="val_loss",
        value=3.25,
        gpu_hours_by_type=usage.gpu_hours_by_type,
        compute_units=usage.compute_units,
        tokens_trained=usage.tokens_trained,
        seeds=(0,),
        code_commit="a" * 40,
        config_hash="c" * 64,
        tokenizer_hash="d" * 64,
        not_tested=("One segment was a lost session, so hours and units are a lower bound",),
        created_at=START,
    )
    assert result.l4_hours == pytest.approx(1.5)
    assert result.gpu_types == ("A100", "L4")
    assert result.compute_units == pytest.approx(28.0)
    assert result.tokens_trained == 300_000
