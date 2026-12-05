"""The relay acceptance test, on a CPU (FR-RLY-16, NFR-01, NFR-02).

This is the test FR-RLY-16 describes, run end to end with the ``tiny`` config
in fp32: five uninterrupted runs with seeds 0 to 4, seed 0 a second time, and
seed 0 as a relay of four segments by four accounts. Every run goes through
``run_turn``, the function behind ``enos train``, and is evaluated and
compared the way the real test on Colab will be.

On a CPU in fp32 a relayed run can be held to more than the SRS asks: it must
be bit-identical to the uninterrupted run, not merely within the spread
between seeds.

What this does not show: anything about a GPU, bf16 or fp16, a real
checkpoint store, or a relay across GPU types (FR-RLY-17). The record it
produces must therefore not let a gate run start.

The compiled runs of the test go the same way, with ``torch.compile`` stood
in for by the model itself. That tries the path a compiled segment takes
through the turn, the run log and the comparison, on every platform. It
says nothing about what compiling does to a result.
"""

from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from cassandra_enos.clock import FakeClock
from cassandra_enos.config import Config
from cassandra_enos.eval.run_eval import evaluate_val_loss
from cassandra_enos.metrics import ListSink
from cassandra_enos.relay.acceptance import (
    AcceptanceError,
    AcceptanceRecord,
    accept,
    collect,
)
from cassandra_enos.relay.accounting import run_usage
from cassandra_enos.relay.checkpoint import load_checkpoint
from cassandra_enos.relay.local import LocalFolderStorage
from cassandra_enos.relay.runlog import read_run_log
from cassandra_enos.relay.turn import TurnRequest, TurnResult, run_turn
from cassandra_enos.trainer import Snapshot

from .conftest import CLEAN_CODE

SEEDS = [f"accept-seed{seed}" for seed in range(5)]
RELAY = "accept-relay"
REPEAT = "accept-repeat"
COMPILED = "accept-compiled"
COMPILED_RELAY = "accept-compiled-relay"
PARTLY_COMPILED = "accept-partly-compiled"
MEMBERS = [f"member-{letter}" for letter in "abcd"]


@dataclass
class Acceptance:
    storage: LocalFolderStorage
    root: Path
    config: Config
    record: AcceptanceRecord

    def turn(
        self,
        run: str,
        seed: int,
        account: str,
        *,
        max_steps: int | None = None,
        compile_model: bool = False,
        **changes: object,
    ) -> TurnResult:
        config = changes.pop("config", self.config)
        assert isinstance(config, Config)
        return run_turn(
            self.storage,
            TurnRequest(
                config=config,
                seed=seed,
                account=account,
                burn_rate=0.0,
                hours=None,
                run=run,
                max_steps=max_steps,
                compile_model=compile_model,
            ),
            cache_dir=self.root / "cache" / run,
            scratch=self.root / "scratch" / run,
            clock=FakeClock(),
            code=CLEAN_CODE,
            metrics=ListSink(),
            torch_version=torch.__version__,
            code_differs=lambda old, new: False,
            repository=self.root,
            say=lambda text: None,
        )

    def final(self, run: str) -> Snapshot:
        loaded = load_checkpoint(self.storage, run, scratch=self.root / "scratch" / "read")
        assert loaded is not None
        assert not loaded.fallback
        return loaded.snapshot


@pytest.fixture(scope="module")
def acceptance(tmp_path_factory: pytest.TempPathFactory, tiny_config: Config) -> Acceptance:
    """Train, evaluate and compare the seven runs once for this module."""
    root = tmp_path_factory.mktemp("acceptance")
    test = Acceptance(LocalFolderStorage(root / "store"), root, tiny_config, record=None)  # type: ignore[arg-type]

    for seed, run in enumerate(SEEDS):
        assert test.turn(run, seed, "member-a").complete
    assert test.turn(REPEAT, 0, "member-b").complete
    for number, member in enumerate(MEMBERS, start=1):
        result = test.turn(RELAY, 0, member, max_steps=30)
        assert result.complete is (number == len(MEMBERS))

    for run in (*SEEDS, REPEAT, RELAY):
        evaluate_val_loss(
            test.storage,
            run,
            tiny_config,
            cache_dir=root / "cache" / "eval",
            scratch=root / "scratch" / "eval",
            clock=FakeClock(),
            code=CLEAN_CODE,
        )
    test.record = accept(
        test.storage,
        seed_runs=SEEDS,
        relay_run=RELAY,
        mixed_run=None,
        repeat_run=REPEAT,
        now=FakeClock().now(),
    )
    return test


def assert_bit_identical(first: Snapshot, second: Snapshot) -> None:
    assert first.state == second.state
    for mine, theirs in ((first.weights, second.weights), (first.optimizer, second.optimizer)):
        assert mine.keys() == theirs.keys()
        for name, value in mine.items():
            assert torch.equal(value, theirs[name]), name


def test_a_relay_of_four_segments_is_bit_identical_to_an_uninterrupted_run(
    acceptance: Acceptance,
) -> None:
    """Stricter than FR-RLY-16: not within a tolerance, but exactly equal."""
    relayed = acceptance.final(RELAY)
    whole = acceptance.final(SEEDS[0])
    assert relayed.state["step"] == 120
    assert_bit_identical(relayed, whole)
    assert relayed.state["last_val_loss"] == whole.state["last_val_loss"]


def test_two_uninterrupted_runs_of_one_seed_are_bit_identical(acceptance: Acceptance) -> None:
    """NFR-01 on a CPU, where it can be exact."""
    assert_bit_identical(acceptance.final(REPEAT), acceptance.final(SEEDS[0]))


def test_the_relay_was_four_segments_by_four_accounts(acceptance: Acceptance) -> None:
    lines = read_run_log(acceptance.storage, RELAY)
    assert [line.account for line in lines] == MEMBERS
    assert [(line.start_step, line.end_step) for line in lines] == [
        (0, 30),
        (30, 60),
        (60, 90),
        (90, 120),
    ]
    assert [line.stop_reason for line in lines] == ["step_budget"] * 3 + ["completed"]
    assert not any(line.takeover or line.fallback or line.overrides for line in lines)
    assert run_usage(acceptance.storage, RELAY).tokens_trained == 120 * 8 * 64
    assert len(read_run_log(acceptance.storage, SEEDS[0])) == 1, "the other is one segment"


def test_the_relay_is_within_the_spread_between_five_seeds(acceptance: Acceptance) -> None:
    """The comparison FR-RLY-16 asks for, with the tolerance the owner chose."""
    record = acceptance.record
    losses = [run.val_loss for run in record.seeds]
    assert [run.seed for run in record.seeds] == [0, 1, 2, 3, 4]
    assert len(set(losses)) == 5, "five seeds give five different runs"
    assert record.tolerance == max(losses) - min(losses)
    assert record.tolerance > 0

    assert record.relay.training_segments == 4
    assert record.relay.accounts == tuple(MEMBERS)
    assert record.relay_difference == 0.0
    assert record.relay_within
    assert record.repeat_difference == 0.0
    assert record.eval_precision == "fp32"


def test_the_validation_loss_compared_is_the_one_training_itself_measured(
    acceptance: Acceptance,
) -> None:
    for result in (*acceptance.record.seeds, acceptance.record.relay):
        assert result.val_loss == acceptance.final(result.run).state["last_val_loss"]


def test_a_record_made_on_a_cpu_lets_no_gate_run_start(acceptance: Acceptance) -> None:
    """FR-RLY-18: the real test is on Colab, on GPUs."""
    record = acceptance.record
    assert record.relay_within
    assert not record.on_gpus
    assert record.mixed is None
    assert (record.compiled, record.compiled_relay) == (None, None)
    assert not record.satisfies_gate_guard
    assert not record.satisfies_compiled_guard
    assert AcceptanceRecord.from_json(record.to_json()) == record


def test_the_compiled_runs_go_through_the_turn_the_run_log_and_the_comparison(
    acceptance: Acceptance, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR-RLY-16: a compiled run and a compiled relay, against the plain seed 0.

    ``torch.compile`` is stood in for by the model itself, so the runs come
    out equal to the plain ones and no compiler is needed. What is under
    test is that ``--compile`` reaches the run log of every segment, that
    the comparison reads it from there, and that it refuses a compiled relay
    with a plain segment in it.
    """
    monkeypatch.setattr(torch, "compile", lambda model, *args, **kwargs: model)
    storage = acceptance.storage
    assert acceptance.turn(COMPILED, 0, "member-a", compile_model=True).complete
    for number, member in enumerate(MEMBERS, start=1):
        result = acceptance.turn(COMPILED_RELAY, 0, member, max_steps=30, compile_model=True)
        assert result.record.compiled
        assert result.complete is (number == len(MEMBERS))
    # The third segment of this one forgets the flag.
    for number, member in enumerate(MEMBERS, start=1):
        acceptance.turn(PARTLY_COMPILED, 0, member, max_steps=30, compile_model=number != 3)
    for run in (COMPILED, COMPILED_RELAY, PARTLY_COMPILED):
        evaluate_val_loss(
            storage,
            run,
            acceptance.config,
            cache_dir=acceptance.root / "cache" / "eval",
            scratch=acceptance.root / "scratch" / "eval",
            clock=FakeClock(),
            code=CLEAN_CODE,
        )

    assert [line.compiled for line in read_run_log(storage, COMPILED_RELAY)] == [True] * 4
    assert [line.compiled for line in read_run_log(storage, RELAY)] == [False] * 4
    segments = {
        run: (collect(storage, run).training_segments, collect(storage, run).compiled_segments)
        for run in (SEEDS[0], RELAY, COMPILED, COMPILED_RELAY, PARTLY_COMPILED)
    }
    assert segments == {
        SEEDS[0]: (1, 0),
        RELAY: (4, 0),
        COMPILED: (1, 1),
        COMPILED_RELAY: (4, 4),
        PARTLY_COMPILED: (4, 3),
    }

    def compare(**changes: object) -> AcceptanceRecord:
        arguments: dict[str, object] = {
            "seed_runs": SEEDS,
            "relay_run": RELAY,
            "mixed_run": None,
            "repeat_run": REPEAT,
            "compiled_run": COMPILED,
            "compiled_relay_run": COMPILED_RELAY,
            "now": FakeClock().now(),
        }
        arguments.update(changes)
        return accept(storage, **arguments)  # type: ignore[arg-type]

    record = compare()
    assert record.compiled is not None
    assert record.compiled_relay is not None
    assert (record.compiled.run, record.compiled_relay.run) == (COMPILED, COMPILED_RELAY)
    # The stand-in compiles nothing, so the runs are the plain ones again.
    assert (record.compiled_difference, record.compiled_relay_difference) == (0.0, 0.0)
    assert (record.compiled_within, record.compiled_relay_within) == (True, True)
    assert not record.on_gpus
    assert not record.satisfies_compiled_guard, "a CPU record allows nothing"
    assert AcceptanceRecord.from_json(record.to_json()) == record

    with pytest.raises(AcceptanceError, match="only 3 of its 4 segment"):
        compare(compiled_relay_run=PARTLY_COMPILED)
    # A compiled run given as one of the runs that set the tolerance.
    with pytest.raises(AcceptanceError, match="must be plain"):
        compare(seed_runs=[COMPILED, *SEEDS[1:]], compiled_run=None, compiled_relay_run=None)
    with pytest.raises(AcceptanceError, match="must be plain"):
        compare(relay_run=COMPILED_RELAY, compiled_run=None, compiled_relay_run=None)


def test_runs_that_are_unfinished_or_not_evaluated_cannot_be_compared(
    acceptance: Acceptance,
) -> None:
    short = acceptance.config.with_overrides({"train.total_steps": 8, "log.log_interval": 4})
    acceptance.turn("unfinished", 0, "member-a", max_steps=4, config=short)
    with pytest.raises(AcceptanceError, match="is not complete"):
        collect(acceptance.storage, "unfinished")

    acceptance.turn("unfinished", 0, "member-b", config=short)
    with pytest.raises(AcceptanceError, match="evaluate it first"):
        collect(acceptance.storage, "unfinished")
    with pytest.raises(AcceptanceError, match="does not exist"):
        collect(acceptance.storage, "never-trained")
