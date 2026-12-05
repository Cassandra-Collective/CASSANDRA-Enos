"""One session of the shape probe (FR-BEN, gate G0): order, resume, budgets, failures.

Most tests give the harness a stand-in for the child processes, so the real
plans of the L4 and the A100 are walked in full without a GPU. That shows the
harness's own logic and nothing about a card. The tests at the end run the
real tasks with tiny shapes, and one runs the whole command with real child
processes on a CPU.
"""

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from cassandra_enos import cli
from cassandra_enos.accounts import AccountLabelError
from cassandra_enos.clock import FakeClock
from cassandra_enos.device import cpu_device
from cassandra_enos.probe.harness import (
    ERRORS_IN_A_ROW,
    STORE_PATIENCE_SECONDS,
    ProbeError,
    ProbeOptions,
    ProbeReport,
    SubprocessRunner,
    TaskError,
    run_probe,
)
from cassandra_enos.probe.results import REQUIRED_FIELDS, parse, results_key
from cassandra_enos.probe.worker import Context, run_task
from cassandra_enos.provenance import CodeState, UncommittedChangesError
from cassandra_enos.relay.local import LocalFolderStorage
from cassandra_enos.relay.storage import StorageError, Versioned

from .conftest import CLEAN_CODE

JsonDict = dict[str, Any]


def environment(gpu_type: str = "L4", *, native_bf16: bool = True) -> JsonDict:
    kind = "cpu" if gpu_type == "cpu" else "cuda"
    return {
        "status": "ok",
        "device_kind": kind,
        "gpu_type": gpu_type,
        "gpu_name": "cpu" if kind == "cpu" else f"NVIDIA {gpu_type}",
        "native_bf16": native_bf16 and kind == "cuda",
        "torch_version": "2.10.0+cu128",
    }


class FakeRunner:
    """Stands in for the child processes: answers each task from a rule, and takes time."""

    def __init__(
        self,
        clock: FakeClock,
        *,
        env: JsonDict | None = None,
        largest: Callable[[JsonDict], int] = lambda task: 4,
        seconds: float = 10.0,
        first_contact: str = "ok",
        reload: str = "ok",
        fail: Callable[[JsonDict], bool] = lambda task: False,
        interrupt_at: str | None = None,
    ) -> None:
        self.clock = clock
        self.env = env or environment()
        self.largest = largest
        self.seconds = seconds
        self.first_contact = first_contact
        self.reload = reload
        self.fail = fail
        self.interrupt_at = interrupt_at
        self.calls: list[str] = []
        self.tasks: list[JsonDict] = []

    def __call__(self, task: JsonDict) -> JsonDict:
        kind, key = task["kind"], task["key"]
        if kind == "environment":
            return dict(self.env)
        if key == self.interrupt_at:
            raise KeyboardInterrupt
        self.calls.append(key)
        self.tasks.append(task)
        self.clock.advance(self.seconds)
        if self.fail(task):
            raise TaskError(
                "the process ended with code 1 and no result",
                returncode=1,
                output="Traceback ...\nRuntimeError: CUDA error: out of memory",
            )
        if kind == "cell":
            if task["micro_batch"] > self.largest(task):
                return {"status": "does_not_fit", "failed_in": "warmup", "simulated": False}
            return {
                "status": "fits",
                "tokens_per_second": 1000.0 * task["micro_batch"] * (2 if task["compiled"] else 1),
                "optimizer_share_of_step": 0.2,
                "peak_allocated_bytes": task["micro_batch"] << 30,
                "peak_reserved_bytes": (task["micro_batch"] << 30) + (1 << 29),
                "warmup_step_seconds": [40.0 if task["compiled"] else 2.0, 1.0],
            }
        if kind == "first_contact":
            if self.first_contact == "error":
                raise TaskError("the process ended with code 1 and no result", returncode=1)
            return {
                "status": self.first_contact,
                "first_loss": 10.8,
                "last_loss": 0.5,
                "steps_trained": 50,
                "loss_finite": True,
                "loss_falls": self.first_contact == "ok",
                "fixed_batch_loss_hex": "0x1.0p-1",
                "losses_after_hex": ["0x1.0p-2"],
                "checkpoint_checksum": "a" * 64,
                "checkpoint_bytes": {"total": 3 << 30},
                "save_seconds": 12.0,
            }
        if kind == "reload":
            return {
                "status": self.reload,
                "fixed_batch_loss_identical": self.reload == "ok",
                "fixed_batch_loss_difference": 0.0 if self.reload == "ok" else 1e-6,
                "losses_after_identical": True,
            }
        if kind == "checkpoint":
            return {"status": "ok", "checkpoint_bytes": {"total": 8 << 30}, "save_seconds": 90.0}
        raise AssertionError(f"unexpected task {kind}")


class Probe:
    """A store, a clock and a way to run sessions against them."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.storage = LocalFolderStorage(tmp_path / "store")
        self.clock = FakeClock()
        self.said: list[str] = []
        self.sessions = 0

    def run(self, runner: Any, **options: Any) -> ProbeReport:
        self.sessions += 1
        options.setdefault("account", "owner")
        options.setdefault("burn_rate", 2.0)
        options.setdefault("scratch", self.tmp_path / "scratch")
        options.setdefault("session", f"session-{self.sessions}")
        code = options.pop("code", CLEAN_CODE)
        self.said.clear()
        return run_probe(
            self.storage,
            ProbeOptions(**options),
            runner=runner,
            clock=self.clock,
            code=code,
            say=self.said.append,
        )

    def lines(self) -> list[JsonDict]:
        found = self.storage.get_versioned(results_key("g0"))
        return [] if found is None else parse(found.data)

    def tasks(self) -> list[JsonDict]:
        return [line for line in self.lines() if line["kind"] != "session"]

    @property
    def text(self) -> str:
        return "\n".join(self.said)


@pytest.fixture
def probe(tmp_path: Path) -> Probe:
    return Probe(tmp_path)


# The full plan on a stand-in for an L4


def test_the_l4_session_runs_the_whole_plan_in_order(probe: Probe) -> None:
    runner = FakeRunner(probe.clock)
    report = probe.run(runner)
    assert report.mode == "full"
    assert report.complete
    assert report.stop_reason == "complete"
    calls = runner.calls
    # Part A first, then the gate shapes: the flagship's rows before all others.
    assert calls[:2] == ["first_contact/bench", "reload/bench"]
    assert calls[2:5] == [
        "cell/d24-c2048-v32768-b32-m1-plain",
        "cell/d24-c2048-v32768-b32-m2-plain",
        "cell/d24-c2048-v32768-b32-m4-plain",
    ]
    # Twelve rows of four cells each: up to 4 fits, 8 does not, 16 and 32 are never tried.
    cells = [key for key in calls if key.startswith("cell/") and key.endswith("-plain")]
    assert len(cells) == 12 * 4
    assert not [key for key in cells if "-m16-" in key or "-m32-" in key]
    # Then torch.compile on the three shapes, each at the largest micro-batch that fitted.
    assert calls[-4:] == [
        "cell/d12-c1024-v50257-b32-m4-compiled",
        "cell/d16-c1024-v50257-b32-m4-compiled",
        "cell/d24-c2048-v32768-b32-m4-compiled",
        "checkpoint/d24-c1024-v32768",
    ]
    assert report.ran == len(calls) == 2 + 48 + 3 + 1
    assert "2.00 times the plain speed" in probe.text


def test_every_line_carries_the_fields_a_report_needs(probe: Probe) -> None:
    probe.run(FakeRunner(probe.clock), burn_rate=1.75)
    lines = probe.lines()
    assert lines[0]["kind"] == "session"
    # The session line holds what the runtime is.
    assert lines[0]["result"]["gpu_type"] == "L4"
    assert lines[0]["max_units"] == 8.0
    assert len({line["id"] for line in lines}) == len(lines)
    for line in lines:
        assert set(REQUIRED_FIELDS) <= set(line)
        assert line["account"] == "owner"
        assert line["gpu_type"] == "L4"
        assert line["torch_version"] == "2.10.0+cu128"
        assert line["code_commit"] == "c" * 40
        assert line["burn_rate"] == 1.75
        assert line["precision"] == "bf16"
        assert line["purpose"] == "measure"
        assert line["plan"] == "full"
        assert line["date"].endswith("Z")
        # Measured on a GPU by a plan that measures.
        assert line["measurement"] is True
    cell = next(line for line in lines if line["kind"] == "cell")
    assert cell["task"]["shape"]["depth"] == 24
    assert cell["result"]["status"] == cell["status"] == "fits"
    assert cell["seconds"] == 10.0
    seconds = [line["session_seconds"] for line in lines]
    assert seconds == sorted(seconds)


def test_a_row_stops_at_the_first_micro_batch_that_does_not_fit(probe: Probe) -> None:
    def largest(task: JsonDict) -> int:
        # Depth 24 at the long context holds one sequence; everything else holds all 32.
        return 1 if task["shape"]["depth"] == 24 and task["shape"]["context"] == 2048 else 32

    runner = FakeRunner(probe.clock, largest=largest)
    probe.run(runner, minutes=10_000, max_units=10_000)
    flagship = [key for key in runner.calls if "d24-c2048" in key and key.endswith("plain")]
    assert flagship == ["cell/d24-c2048-v32768-b32-m1-plain", "cell/d24-c2048-v32768-b32-m2-plain"]
    statuses = {line["key"]: line["status"] for line in probe.tasks()}
    assert statuses["cell/d24-c2048-v32768-b32-m2-plain"] == "does_not_fit"
    assert "cell/d24-c2048-v32768-b32-m4-plain" not in statuses
    assert statuses["cell/d12-c1024-v32768-b32-m32-plain"] == "fits"
    # torch.compile is measured where the plain cell fitted: micro-batch 1 here.
    assert "cell/d24-c2048-v32768-b32-m1-compiled" in statuses
    assert "d24-c2048-v32768: fits up to micro-batch 1" in probe.text


def test_a_shape_that_never_fits_gets_no_compiled_cell(probe: Probe) -> None:
    def largest(task: JsonDict) -> int:
        return 0 if task["shape"]["depth"] == 24 and task["shape"]["context"] == 2048 else 2

    runner = FakeRunner(probe.clock, largest=largest)
    report = probe.run(runner)
    assert report.complete
    assert not [key for key in runner.calls if "d24-c2048" in key and "compiled" in key]
    assert "no torch.compile cell for d24-c2048-v32768" in probe.text
    assert "d24-c2048-v32768: no micro-batch recorded as fitting" in probe.text


def test_the_a100_gets_the_reduced_grid_and_no_part_a(probe: Probe) -> None:
    runner = FakeRunner(probe.clock, env=environment("A100"))
    report = probe.run(runner, burn_rate=6.0)
    assert report.mode == "reduced"
    assert report.complete
    assert not [key for key in runner.calls if not key.startswith("cell/")]
    depths = {task["shape"]["depth"] for task in runner.tasks}
    assert depths == {12, 24}


# Resume


def test_a_rerun_skips_what_is_recorded(probe: Probe) -> None:
    first = FakeRunner(probe.clock)
    probe.run(first)
    before = probe.tasks()
    second = FakeRunner(probe.clock)
    report = probe.run(second)
    assert second.calls == []
    assert report.ran == 0
    assert report.skipped == len(first.calls)
    assert report.complete
    # Nothing was added but the second session's own line.
    assert probe.tasks() == before
    assert [line["session"] for line in probe.lines() if line["kind"] == "session"] == [
        "session-1",
        "session-2",
    ]
    # --redo runs everything again.
    third = FakeRunner(probe.clock)
    probe.run(third, redo=True, minutes=10_000, max_units=10_000)
    assert third.calls == first.calls


def test_a_session_that_was_cut_off_is_continued(probe: Probe) -> None:
    cut = "cell/d16-c1024-v50257-b32-m2-plain"
    first = FakeRunner(probe.clock, interrupt_at=cut)
    report = probe.run(first)
    assert report.stop_reason == "interrupted"
    assert not report.complete
    assert report.not_reached[0] == cut
    # Every row after the cut has its first cell listed, and nothing ran after it.
    assert "cell/d12-c1024-v32768-b32-m1-plain" in report.not_reached
    assert "checkpoint/d24-c1024-v32768" in report.not_reached
    recorded = [line["key"] for line in probe.tasks()]
    assert recorded == first.calls
    assert cut not in recorded

    second = FakeRunner(probe.clock)
    report = probe.run(second)
    assert report.complete
    assert second.calls[0] == cut
    assert not set(second.calls) & set(first.calls)
    assert len(first.calls) + len(second.calls) == 2 + 48 + 3 + 1


def test_lines_of_another_card_or_a_smoke_run_never_cause_a_skip(probe: Probe) -> None:
    probe.run(FakeRunner(probe.clock, env=environment("T4", native_bf16=False)), smoke=True)
    probe.run(FakeRunner(probe.clock))
    a100 = FakeRunner(probe.clock, env=environment("A100"))
    report = probe.run(a100, minutes=10_000, max_units=10_000)
    # The L4 recorded these very keys, and the A100 still measures them itself.
    assert report.skipped == 0
    assert "cell/d24-c2048-v32768-b32-m1-plain" in a100.calls
    l4 = FakeRunner(probe.clock)
    report = probe.run(l4, minutes=10_000, max_units=10_000)
    assert l4.calls == []


def test_part_a_is_run_again_as_a_whole_when_its_reload_is_missing(probe: Probe) -> None:
    first = FakeRunner(probe.clock, interrupt_at="reload/bench")
    report = probe.run(first)
    assert report.stop_reason == "interrupted"
    assert [line["key"] for line in probe.tasks()] == ["first_contact/bench"]
    # The checkpoint may be gone with the session that saved it, so the first
    # process runs again although its line is recorded.
    second = FakeRunner(probe.clock)
    probe.run(second)
    assert second.calls[:2] == ["first_contact/bench", "reload/bench"]


# Budgets


def test_the_time_target_ends_the_session_and_a_rerun_goes_on(probe: Probe) -> None:
    runner = FakeRunner(probe.clock, seconds=300.0)
    report = probe.run(runner, minutes=60.0)
    assert report.stop_reason == "time_budget"
    # Each task takes five minutes, and the harness leaves room for one more:
    # after twelve, a thirteenth could pass the hour.
    assert len(runner.calls) == 12
    assert report.session_seconds == 12 * 300.0
    assert report.not_reached
    assert "STOPPED EARLY" in probe.text
    assert "could pass this session's 60 minutes" in probe.text
    # The gate shapes came first, so they are what was measured: part A, the
    # flagship's long row, the flagship's short row, and two cells of G1.
    assert runner.calls[-1] == "cell/d12-c1024-v50257-b32-m2-plain"
    again = FakeRunner(probe.clock, seconds=300.0)
    probe.run(again, minutes=60.0, max_units=10_000)
    assert again.calls[0] == "cell/d12-c1024-v50257-b32-m4-plain"


def test_the_unit_limit_ends_the_session(probe: Probe) -> None:
    # 36 units an hour is 0.1 units for each ten-second task.
    runner = FakeRunner(probe.clock)
    report = probe.run(runner, burn_rate=36.0, max_units=2.0, minutes=10_000)
    assert report.stop_reason == "unit_budget"
    # Fifteen tasks are 1.5 units; one more, with a minute allowed for it, would pass 2.
    assert len(runner.calls) == 15
    assert report.units_this_session == pytest.approx(1.5)
    assert report.units_in_total == pytest.approx(1.5)
    assert "could pass 2 compute units" in probe.text


def test_units_of_earlier_sessions_count_towards_the_limit(probe: Probe) -> None:
    probe.run(FakeRunner(probe.clock), burn_rate=36.0, max_units=2.0, minutes=10_000)
    # A second session, at another rate: the first one's 1.5 units are still spent.
    runner = FakeRunner(probe.clock, env=environment("A100"))
    report = probe.run(runner, burn_rate=72.0, max_units=8.0, minutes=10_000)
    session = next(line for line in probe.lines() if line["session"] == "session-2")
    assert session["units_spent_before"] == pytest.approx(1.5)
    assert report.units_in_total == pytest.approx(1.5 + report.units_this_session)
    # A figure from Colab's balance is used when it is the larger of the two.
    runner = FakeRunner(probe.clock, env=environment("A100"))
    report = probe.run(runner, burn_rate=72.0, units_spent=7.9, minutes=10_000, redo=True)
    assert report.stop_reason == "unit_budget"
    assert runner.calls == []
    # A stale figure, smaller than what the harness counted itself, changes nothing.
    report = probe.run(FakeRunner(probe.clock), units_spent=0.0, max_units=0.5, redo=True)
    assert report.stop_reason == "unit_budget"
    assert report.ran == 0


def test_a_plan_that_measures_needs_the_burn_rate(probe: Probe) -> None:
    with pytest.raises(ProbeError, match="--burn-rate"):
        probe.run(FakeRunner(probe.clock), burn_rate=None)
    with pytest.raises(ProbeError, match="--burn-rate"):
        probe.run(FakeRunner(probe.clock), burn_rate=0.0)
    with pytest.raises(ProbeError, match="negative"):
        probe.run(FakeRunner(probe.clock), burn_rate=-1.0)
    assert probe.lines() == []


# Which card


def test_a_t4_runs_nothing_unless_it_is_a_smoke_run(probe: Probe) -> None:
    runner = FakeRunner(probe.clock, env=environment("T4", native_bf16=False))
    with pytest.raises(ProbeError, match="nothing else runs"):
        probe.run(runner)
    assert runner.calls == []
    assert probe.lines() == []
    for grid in ("full", "reduced"):
        with pytest.raises(ProbeError, match="no native bf16"):
            probe.run(runner, grid=grid)


def test_a_smoke_run_is_a_trial_and_never_a_measurement(probe: Probe) -> None:
    runner = FakeRunner(
        probe.clock,
        env=environment("T4", native_bf16=False),
        largest=lambda task: 1,
        reload="differs",
    )
    # A free runtime has no burn rate.
    report = probe.run(runner, smoke=True, burn_rate=None)
    assert report.mode == "smoke"
    # A first contact that is not in order is recorded, and the smoke run goes on.
    assert report.stop_reason == "complete"
    assert runner.calls == [
        "first_contact/bench",
        "reload/bench",
        "cell/d12-c1024-v32768-b32-m1-plain",
        "cell/d24-c2048-v32768-b32-m32-plain",
    ]
    lines = probe.lines()
    assert all(line["measurement"] is False for line in lines)
    assert all(line["purpose"] == "smoke" for line in lines)
    assert lines[-1]["status"] == "does_not_fit"
    assert "It measured nothing about a GPU" in probe.text
    # Every cell of a smoke run may compute in the card's own precision.
    assert all(task["allow_mixed_precision"] for task in runner.tasks if task["kind"] == "cell")


def test_a_named_grid_is_checked_against_the_card(probe: Probe) -> None:
    cpu = FakeRunner(probe.clock, env=environment("cpu"))
    with pytest.raises(ProbeError, match="measures a GPU"):
        probe.run(cpu, grid="full")
    with pytest.raises(ProbeError, match="trial on a GPU"):
        probe.run(cpu, grid="smoke")
    with pytest.raises(ProbeError, match="two plans"):
        probe.run(FakeRunner(probe.clock), grid="reduced", smoke=True)
    with pytest.raises(ProbeError, match="unknown grid"):
        probe.run(FakeRunner(probe.clock), grid="everything")
    with pytest.raises(ProbeError, match="CPU trial only"):
        probe.run(FakeRunner(probe.clock), simulate_oom_from=2)
    # An L4 can be given the A100's shorter grid by name.
    report = probe.run(FakeRunner(probe.clock), grid="reduced")
    assert report.mode == "reduced"


def test_a_runtime_that_cannot_be_read_stops_the_probe(probe: Probe) -> None:
    def runner(task: JsonDict) -> JsonDict:
        raise TaskError("the process ended with code 1 and no result", output="ImportError: torch")

    with pytest.raises(ProbeError, match="could not be read") as raised:
        probe.run(runner)
    assert "ImportError: torch" in str(raised.value)


# Part A decides whether the grid runs


@pytest.mark.parametrize(
    ("first_contact", "reload", "recorded"),
    [("failed", "ok", 2), ("ok", "differs", 2), ("error", "ok", 1)],
    ids=["loss-does-not-fall", "reload-differs", "no-checkpoint"],
)
def test_a_first_contact_that_is_not_in_order_stops_before_the_grid(
    probe: Probe, first_contact: str, reload: str, recorded: int
) -> None:
    runner = FakeRunner(probe.clock, first_contact=first_contact, reload=reload)
    report = probe.run(runner)
    assert report.stop_reason == "first_contact"
    assert len(runner.calls) == recorded
    assert not [key for key in runner.calls if key.startswith("cell/")]
    assert "cell/d24-c2048-v32768-b32-m1-plain" in report.not_reached
    assert "--past-first-contact" in probe.text
    # The owner may decide to run the grid regardless.
    onward = FakeRunner(probe.clock, first_contact=first_contact, reload=reload)
    report = probe.run(onward, past_first_contact=True, redo=True)
    assert report.stop_reason == "complete"
    assert [key for key in onward.calls if key.startswith("cell/")]


def test_two_sessions_never_share_an_id(tmp_path: Path) -> None:
    """Two sessions started within one second keep every line of both."""
    storage = LocalFolderStorage(tmp_path / "store")
    clock = FakeClock()
    for _ in range(2):
        run_probe(
            storage,
            ProbeOptions(account="owner", burn_rate=2.0, scratch=tmp_path / "scratch", redo=True),
            runner=FakeRunner(clock, seconds=0.0, env=environment("A100")),
            clock=clock,
            code=CLEAN_CODE,
            say=lambda text: None,
        )
    found = storage.get_versioned(results_key("g0"))
    assert found is not None
    lines = parse(found.data)
    assert len({line["session"] for line in lines}) == 2
    assert len({line["id"] for line in lines}) == len(lines)
    with pytest.raises(ProbeError, match="already holds a session"):
        run_probe(
            storage,
            ProbeOptions(
                account="owner",
                burn_rate=2.0,
                scratch=tmp_path / "scratch",
                session=lines[0]["session"],
            ),
            runner=FakeRunner(clock, env=environment("A100")),
            clock=clock,
            code=CLEAN_CODE,
            say=lambda text: None,
        )


def test_a_reload_that_differs_is_a_result_and_still_stops_a_rerun(probe: Probe) -> None:
    probe.run(FakeRunner(probe.clock, reload="differs"))
    statuses = {line["key"]: line["status"] for line in probe.tasks()}
    assert statuses == {"first_contact/bench": "ok", "reload/bench": "differs"}
    # "differs" is a result: the rerun does not repeat part A, and does not go past it.
    again = FakeRunner(probe.clock)
    report = probe.run(again)
    assert again.calls == []
    assert report.stop_reason == "first_contact"


def test_a_failed_first_contact_is_tried_again_by_a_rerun(probe: Probe) -> None:
    probe.run(FakeRunner(probe.clock, first_contact="failed"))
    again = FakeRunner(probe.clock)
    report = probe.run(again)
    assert again.calls[:2] == ["first_contact/bench", "reload/bench"]
    assert report.complete


# Errors


def test_an_error_is_recorded_as_an_error_and_never_as_does_not_fit(probe: Probe) -> None:
    broken = "cell/d24-c2048-v32768-b32-m2-plain"
    runner = FakeRunner(probe.clock, fail=lambda task: task["key"] == broken)
    report = probe.run(runner)
    assert report.errors == 1
    assert not report.complete
    assert report.stop_reason == "complete"
    line = next(line for line in probe.tasks() if line["key"] == broken)
    assert line["status"] == "error"
    assert line["returncode"] == 1
    assert "CUDA error: out of memory" in line["output"]
    # A hint for the reader. The status stays "error".
    assert line["looks_like_out_of_memory"] is True
    assert "result" not in line
    # Nothing larger in that row was tried, and the other rows went on.
    assert "cell/d24-c2048-v32768-b32-m4-plain" not in runner.calls
    assert "cell/d24-c1024-v32768-b32-m1-plain" in runner.calls
    assert "ERROR" in probe.text
    # A rerun tries the task again, and then goes up the row.
    again = FakeRunner(probe.clock)
    report = probe.run(again, minutes=10_000, max_units=10_000)
    assert again.calls[:2] == [broken, "cell/d24-c2048-v32768-b32-m4-plain"]
    assert report.complete


def test_errors_in_a_row_end_the_session(probe: Probe) -> None:
    runner = FakeRunner(probe.clock, fail=lambda task: task["kind"] == "cell")
    report = probe.run(runner)
    assert report.stop_reason == "errors"
    assert report.errors == ERRORS_IN_A_ROW == 3
    # Part A, then the first cell of three rows, and no more units were spent.
    assert len(runner.calls) == 2 + 3
    assert "3 tasks in a row ended in an error" in probe.text


def test_a_store_that_fails_during_the_session_is_reported(probe: Probe) -> None:
    class Failing:
        atomic_conditional_put = True

        def __init__(self, inner: LocalFolderStorage) -> None:
            self.inner = inner
            self.down = False

        def get_versioned(self, key: str) -> Versioned | None:
            if self.down:
                raise StorageError("the store cannot be reached")
            return self.inner.get_versioned(key)

        def conditional_put(self, key: str, data: bytes, *, expected_version: str | None) -> str:
            return self.inner.conditional_put(key, data, expected_version=expected_version)

    store = Failing(probe.storage)
    runner = FakeRunner(probe.clock, env=environment("A100"))

    def failing_later(task: JsonDict) -> JsonDict:
        if len(runner.calls) == 3:
            store.down = True
        return runner(task)

    report = run_probe(
        store,  # type: ignore[arg-type]
        ProbeOptions(account="owner", burn_rate=6.0, scratch=probe.tmp_path / "scratch"),
        runner=failing_later,
        clock=probe.clock,
        code=CLEAN_CODE,
        say=probe.said.append,
    )
    # The session went on, every line is in the local file, and the report says so.
    assert report.store_problem is not None
    assert report.stop_reason == "complete"
    local = parse(report.results_local.read_bytes())
    assert len(local) == 1 + len(runner.calls)
    assert len(probe.lines()) < len(local)
    assert "THE STORE IS BEHIND" in probe.text
    assert "the only full copy" in probe.text


# Provenance and labels


def test_uncommitted_code_is_refused_unless_allowed_and_then_recorded(probe: Probe) -> None:
    dirty = CodeState(commit="d" * 40, dirty=True, dirty_paths=("src/x.py",))
    with pytest.raises(UncommittedChangesError):
        probe.run(FakeRunner(probe.clock), code=dirty)
    runner = FakeRunner(probe.clock)
    probe.run(runner, code=dirty, allow_dirty=True)
    assert all(line["code_dirty"] is True for line in probe.lines())
    assert all(task["allow_dirty"] is True for task in runner.tasks)
    assert probe.lines()[0]["code_commit"] == "d" * 40


def test_an_email_address_is_never_accepted_as_an_account(probe: Probe) -> None:
    with pytest.raises(AccountLabelError):
        probe.run(FakeRunner(probe.clock), account="someone@example.com")
    assert probe.lines() == []


# The real tasks, with tiny shapes, on a CPU


class InProcessRunner:
    """Runs the real tasks in this process, on the CPU. Any exception is a task error."""

    def __init__(self, scratch: Path, *, stop_at: str | None = None) -> None:
        self.scratch = scratch
        self.stop_at = stop_at
        self.calls: list[str] = []

    def __call__(self, task: JsonDict) -> JsonDict:
        if task["key"] == self.stop_at:
            raise KeyboardInterrupt
        self.calls.append(task["key"])
        context = Context(device=cpu_device(), code=CLEAN_CODE)
        try:
            return run_task(task, self.scratch, context)
        except Exception as error:
            raise TaskError(str(error), returncode=1, output=repr(error)) from error


TINY_KEYS = [
    "first_contact/tiny",
    "reload/tiny",
    "cell/d2-c64-v300-b4-m1-plain",
    "cell/d2-c64-v300-b4-m2-plain",
    "cell/d2-c64-v300-b4-m4-plain",
    "cell/d2-c128-v300-b4-m1-plain",
    "cell/d2-c128-v300-b4-m2-plain",
    "cell/d2-c128-v300-b4-m4-plain",
    "checkpoint/d2-c64-v300",
]


def run_tiny(tmp_path: Path, runner: InProcessRunner, **options: Any) -> ProbeReport:
    return run_probe(
        LocalFolderStorage(tmp_path / "store"),
        ProbeOptions(account="owner", scratch=tmp_path / "scratch", **options),
        runner=runner,
        code=CLEAN_CODE,
        say=lambda text: None,
    )


def test_the_tiny_plan_runs_every_real_task_on_a_cpu(tmp_path: Path) -> None:
    """Validates the harness only. Nothing here is a number about a GPU."""
    scratch = tmp_path / "scratch" / "g0"
    runner = InProcessRunner(scratch)
    report = run_tiny(tmp_path, runner)
    assert report.mode == "tiny"
    assert report.complete
    assert runner.calls == ["environment", *TINY_KEYS]
    lines = parse((scratch / "results.jsonl").read_bytes())
    assert [line["key"] for line in lines] == ["session", *TINY_KEYS]
    assert all(line["measurement"] is False for line in lines)
    assert all(line["purpose"] == "tiny" and line["gpu_type"] == "cpu" for line in lines)
    statuses = {line["key"]: line["status"] for line in lines}
    assert statuses["first_contact/tiny"] == statuses["reload/tiny"] == "ok"
    assert statuses["checkpoint/d2-c64-v300"] == "ok"
    assert all(statuses[key] == "fits" for key in TINY_KEYS if key.startswith("cell/"))
    reload = next(line for line in lines if line["kind"] == "reload")["result"]
    assert reload["fixed_batch_loss_identical"] is True
    assert reload["losses_after_identical"] is True
    # The second run of the command finds everything recorded.
    again = InProcessRunner(scratch)
    report = run_tiny(tmp_path, again)
    assert again.calls == ["environment"]
    assert report.skipped == len(TINY_KEYS)


def test_out_of_memory_ends_a_row_and_is_recorded_as_a_result(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch" / "g0"
    runner = InProcessRunner(scratch)
    report = run_tiny(tmp_path, runner, simulate_oom_from=2)
    # An out-of-memory result is not an error, and the session is complete.
    assert report.complete
    assert report.errors == 0
    lines = parse((scratch / "results.jsonl").read_bytes())
    statuses = {line["key"]: line["status"] for line in lines}
    assert statuses["cell/d2-c64-v300-b4-m1-plain"] == "fits"
    assert statuses["cell/d2-c64-v300-b4-m2-plain"] == "does_not_fit"
    # Micro-batch 4 was never tried, in either row.
    assert "cell/d2-c64-v300-b4-m4-plain" not in statuses
    assert "cell/d2-c128-v300-b4-m4-plain" not in statuses
    unfit = next(line for line in lines if line["status"] == "does_not_fit")
    assert unfit["result"]["simulated"] is True
    assert unfit["result"]["failed_in"] in ("warmup", "timed")
    # A rerun does not try it again: it is a result.
    again = InProcessRunner(scratch)
    run_tiny(tmp_path, again, simulate_oom_from=2)
    assert again.calls == ["environment"]


def test_part_a_survives_a_session_lost_between_its_two_processes(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch" / "g0"
    first = InProcessRunner(scratch, stop_at="reload/tiny")
    report = run_tiny(tmp_path, first)
    assert report.stop_reason == "interrupted"
    # The runtime is gone: its disk, and the checkpoint on it, with it.
    shutil.rmtree(tmp_path / "scratch")
    second = InProcessRunner(scratch)
    report = run_tiny(tmp_path, second)
    assert report.complete
    assert second.calls[:3] == ["environment", "first_contact/tiny", "reload/tiny"]
    lines = parse((scratch / "results.jsonl").read_bytes())
    assert [line["status"] for line in lines if line["kind"] == "reload"] == ["ok"]


# The command, and real child processes


def test_the_command_prints_a_plan_without_running_anything(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["probe", "--plan", "--grid", "full"]) == 0
    out = capsys.readouterr().out
    assert "plan full: measure, bf16, target 60 minutes" in out
    assert "row d24-c2048-v32768" in out
    assert cli.main(["probe", "--plan"]) == 2
    assert "--grid" in capsys.readouterr().err


def test_the_command_passes_its_arguments_to_the_harness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[ProbeOptions] = []

    def fake(storage: Any, options: ProbeOptions) -> ProbeReport:
        seen.append(options)
        return ProbeReport(mode="full", purpose="measure", gpu_type="L4", stop_reason="time_budget")

    monkeypatch.setattr(cli, "run_probe", fake)
    monkeypatch.setenv("ENOS_STORE", str(tmp_path / "store"))
    code = cli.main(
        ["probe", "--account", "owner", "--burn-rate", "1.9", "--minutes", "45",
         "--max-units", "6", "--units-spent", "2.5", "--past-first-contact"]
    )  # fmt: skip
    # A session that ended early is not a success for the cell that ran it.
    assert code == 1
    (options,) = seen
    assert (options.account, options.burn_rate, options.minutes) == ("owner", 1.9, 45.0)
    assert (options.max_units, options.units_spent) == (6.0, 2.5)
    assert options.past_first_contact is True
    assert options.grid == "auto"
    assert options.smoke is False
    assert options.name == "g0"
    # Without an account label, and without a store, the command refuses.
    assert cli.main(["probe", "--burn-rate", "1.9"]) == 2
    assert "--account" in capsys.readouterr().err
    monkeypatch.delenv("ENOS_STORE")
    assert cli.main(["probe", "--account", "owner", "--burn-rate", "1.9"]) == 2
    assert "ENOS_STORE" in capsys.readouterr().err


def test_the_command_gives_the_store_little_patience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A write that fails is given up on in seconds: the GPU is waiting, and paid for."""
    seen: list[dict[str, Any]] = []

    def open_store(value: str | None, **options: Any) -> LocalFolderStorage:
        seen.append(options)
        return LocalFolderStorage(tmp_path / "store")

    def fake(storage: Any, options: ProbeOptions) -> ProbeReport:
        return ProbeReport(mode="full", purpose="measure", gpu_type="L4")

    monkeypatch.setattr(cli, "_open_store", open_store)
    monkeypatch.setattr(cli, "run_probe", fake)
    assert cli.main(["probe", "--account", "owner", "--burn-rate", "1.9"]) == 0
    assert seen == [{"retry_seconds": STORE_PATIENCE_SECONDS}]
    assert STORE_PATIENCE_SECONDS <= 60


def test_a_child_process_that_fails_is_a_task_error(tmp_path: Path) -> None:
    runner = SubprocessRunner(tmp_path / "scratch", timeout_seconds=300)
    with pytest.raises(TaskError) as raised:
        runner({"kind": "holiday", "key": "no such task"})
    assert raised.value.returncode == 1
    assert "unknown probe task" in raised.value.output


def test_the_whole_command_with_real_child_processes_on_a_cpu(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One entry point runs everything, each task in a process of its own.

    This validates the harness only, on a CPU with tiny shapes. It says
    nothing about a GPU: not memory, not speed, not the out-of-memory path of
    a real card.
    """
    arguments = [
        "probe", "--account", "owner", "--allow-dirty", "--simulate-oom-from", "4",
        "--store", str(tmp_path / "store"), "--scratch-dir", str(tmp_path / "scratch"),
    ]  # fmt: skip
    assert cli.main(arguments) == 0
    out = capsys.readouterr().out
    assert "plan tiny: tiny, fp32" in out
    assert "It measured nothing about a GPU" in out
    lines = parse((tmp_path / "store" / "probe" / "g0" / "results.jsonl").read_bytes())
    statuses = {line["key"]: line["status"] for line in lines}
    assert statuses == {
        "session": "ok",
        "first_contact/tiny": "ok",
        "reload/tiny": "ok",
        "cell/d2-c64-v300-b4-m1-plain": "fits",
        "cell/d2-c64-v300-b4-m2-plain": "fits",
        "cell/d2-c64-v300-b4-m4-plain": "does_not_fit",
        "cell/d2-c128-v300-b4-m1-plain": "fits",
        "cell/d2-c128-v300-b4-m2-plain": "fits",
        "cell/d2-c128-v300-b4-m4-plain": "does_not_fit",
        "checkpoint/d2-c64-v300": "ok",
    }
    for line in lines:
        assert set(REQUIRED_FIELDS) <= set(line)
        json.dumps(line, allow_nan=False)
    # The checkpoint was loaded by another process than the one that saved it,
    # and the loss on the same batch is identical, bit for bit.
    saved = next(line for line in lines if line["kind"] == "first_contact")["result"]
    loaded = next(line for line in lines if line["kind"] == "reload")["result"]
    assert saved["process_id"] != loaded["process_id"]
    assert loaded["fixed_batch_loss_hex"] == saved["fixed_batch_loss_hex"]
    assert loaded["fixed_batch_loss_identical"] is True
    assert loaded["losses_after_identical"] is True
    # Run again: every task is recorded, so nothing is repeated.
    assert cli.main(arguments) == 0
    out = capsys.readouterr().out
    assert "tasks run 0, already recorded 9" in out
    assert len(parse((tmp_path / "store" / "probe" / "g0" / "results.jsonl").read_bytes())) == 11
