"""The trainer (FR-TRN-01 to FR-TRN-08), on a CPU with the tiny model."""

import json
import math
import os
import shutil
from typing import Any

import pytest
import torch

from cassandra_enos.clock import FakeClock
from cassandra_enos.config import Config
from cassandra_enos.data import (
    Cursor,
    FixedBatchStream,
    RandomTokenStream,
    SequenceStream,
    TokenStream,
)
from cassandra_enos.metrics import ListSink, format_record
from cassandra_enos.run import prepare_synthetic
from cassandra_enos.state import StateError
from cassandra_enos.trainer import SegmentBudget, Snapshot, Trainer

from .conftest import CLEAN_CODE, SetupFactory, TickingClock, TrainerFactory


@pytest.fixture(scope="module")
def quick(tiny_config: Config) -> Config:
    """The tiny model on a 24-step schedule."""
    return tiny_config.with_overrides(
        {
            "train.total_steps": 24,
            "log.log_interval": 4,
            "eval.val_interval": 8,
            "eval.val_tokens": 2048,
        }
    )


def sink(trainer: Trainer) -> ListSink:
    assert isinstance(trainer.metrics, ListSink)
    return trainer.metrics


def same_weights(first: Trainer, second: Trainer) -> bool:
    a, b = first.model.state_dict(), second.model.state_dict()
    return a.keys() == b.keys() and all(torch.equal(a[name], b[name]) for name in a)


def test_the_tiny_model_learns_the_synthetic_corpus(
    make_trainer: TrainerFactory, tiny_config: Config
) -> None:
    trainer = make_trainer(tiny_config)
    report = trainer.train()
    losses = [record["loss"] for record in sink(trainer).of_kind("train")]
    val = [record["val_loss"] for record in sink(trainer).of_kind("val")]
    assert report.stop_reason == "completed"
    assert losses[0] < math.log(257)
    assert losses[-1] < losses[0] / 2
    assert val == sorted(val, reverse=True), "validation loss falls at every check"
    assert report.last_val_loss == val[-1]


def test_log_records_carry_what_a_member_watches(
    make_trainer: TrainerFactory, quick: Config
) -> None:
    trainer = make_trainer(quick, clock=TickingClock(0.5))
    trainer.train(SegmentBudget(time_seconds=10_000.0), checkpoint_interval_seconds=600.0)
    records = sink(trainer).of_kind("train")
    assert [record["step"] for record in records] == [4, 8, 12, 16, 20, 24]
    for record in records:
        assert set(record) == {
            "kind", "step", "loss", "lr_multiplier", "tokens_per_second",
            "gpu_memory_bytes", "seconds_to_next_checkpoint", "seconds_left_in_budget",
        }  # fmt: skip
        assert record["tokens_per_second"] > 0
        assert 0 < record["seconds_to_next_checkpoint"] <= 600.0
        assert 0 < record["seconds_left_in_budget"] < 10_000.0
        assert record["gpu_memory_bytes"] is None, "there is no GPU here"
        line = format_record(record)
        assert "tok/s" in line
        assert "next checkpoint" in line
        assert "budget left" in line
    assert records[0]["lr_multiplier"] < 1.0 or quick.schedule.warmup_steps < 4


def test_validation_runs_at_its_interval_and_at_the_last_step(
    make_trainer: TrainerFactory, quick: Config
) -> None:
    trainer = make_trainer(quick.with_overrides({"eval.val_interval": 10}))
    trainer.train()
    records = sink(trainer).of_kind("val")
    assert [record["step"] for record in records] == [10, 20, 24]
    assert all(record["val_tokens"] == 2048 for record in records)
    assert "val loss" in format_record(records[0])


def test_training_stops_at_the_last_step_of_the_schedule(
    make_trainer: TrainerFactory, quick: Config
) -> None:
    trainer = make_trainer(quick)
    report = trainer.train()
    assert (report.start_step, report.end_step, report.stop_reason) == (0, 24, "completed")
    assert report.tokens_trained == 24 * 8 * 64
    again = trainer.train()
    assert (again.start_step, again.end_step, again.stop_reason) == (24, 24, "completed")


def test_a_step_budget_stops_cleanly_and_checkpoints(
    make_trainer: TrainerFactory, quick: Config
) -> None:
    trainer = make_trainer(quick)
    saved: list[int] = []
    report = trainer.train(SegmentBudget(max_steps=5), checkpoint=lambda t: saved.append(t.step))
    assert (report.end_step, report.stop_reason) == (5, "step_budget")
    assert saved == [5]
    assert report.checkpoints == 1


def test_a_time_budget_stops_cleanly_and_checkpoints(
    make_trainer: TrainerFactory, quick: Config
) -> None:
    trainer = make_trainer(quick, clock=TickingClock(1.0))
    saved: list[int] = []
    report = trainer.train(
        SegmentBudget(time_seconds=20.0), checkpoint=lambda t: saved.append(t.step)
    )
    assert report.stop_reason == "time_budget"
    assert 0 < report.end_step < 24
    assert saved == [report.end_step]
    assert report.elapsed_seconds >= 20.0


def test_a_stop_request_stops_cleanly_and_checkpoints(
    make_trainer: TrainerFactory, quick: Config
) -> None:
    trainer = make_trainer(quick)
    saved: list[int] = []
    report = trainer.train(
        checkpoint=lambda t: saved.append(t.step), stop_requested=lambda: trainer.step >= 3
    )
    assert (report.end_step, report.stop_reason) == (3, "stop_requested")
    assert saved == [3]


def test_checkpoints_are_written_at_the_interval_and_at_the_end(
    make_trainer: TrainerFactory, quick: Config
) -> None:
    trainer = make_trainer(quick, clock=TickingClock(1.0))
    saved: list[int] = []
    report = trainer.train(
        checkpoint=lambda t: saved.append(t.step), checkpoint_interval_seconds=30.0
    )
    assert report.stop_reason == "completed"
    assert len(saved) >= 3
    assert saved == sorted(set(saved)), "never two checkpoints of the same step"
    assert saved[-1] == 24
    assert report.checkpoints == len(saved)


def test_a_non_finite_loss_stops_without_touching_weights_or_checkpointing(
    make_trainer: TrainerFactory, quick: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = make_trainer(quick)
    saved: list[int] = []
    trainer.train(SegmentBudget(max_steps=3), checkpoint=lambda t: saved.append(t.step))
    before = {name: value.clone() for name, value in trainer.model.state_dict().items()}

    real_forward = trainer.model.forward

    def poisoned(*args: Any, **kwargs: Any) -> torch.Tensor:
        loss: torch.Tensor = real_forward(*args, **kwargs) * float("nan")
        return loss

    monkeypatch.setattr(trainer.model, "forward", poisoned)
    report = trainer.train(checkpoint=lambda t: saved.append(t.step))

    assert (report.start_step, report.end_step, report.stop_reason) == (3, 3, "non_finite_loss")
    assert saved == [3], "the last good checkpoint is the one from before"
    assert report.checkpoints == 0
    for name, value in trainer.model.state_dict().items():
        assert torch.equal(value, before[name]), name


@pytest.mark.parametrize("segments", [[24], [12, 12], [7, 5, 9, 3], [1, 22, 1]])
def test_a_run_resumed_from_snapshots_is_bit_identical_to_an_uninterrupted_one(
    make_trainer: TrainerFactory, quick: Config, segments: list[int]
) -> None:
    whole = make_trainer(quick, cache="whole")
    whole.train()

    files: dict[str, bytes] | None = None
    relayed = None
    val_records: list[dict[str, Any]] = []
    for index, steps in enumerate(segments):
        # A new session: a new trainer, an empty cache, and only the saved bytes.
        relayed = make_trainer(quick, cache=f"segment-{index}")
        if files is not None:
            relayed.restore(Snapshot.from_files(files))
        report = relayed.train(SegmentBudget(max_steps=steps))
        files = relayed.snapshot().to_files()
        val_records += sink(relayed).of_kind("val")
    assert relayed is not None
    assert report.stop_reason == "completed"

    assert same_weights(whole, relayed)
    final, expected = relayed.snapshot(), whole.snapshot()
    assert final.optimizer.keys() == expected.optimizer.keys()
    for name, value in expected.optimizer.items():
        assert torch.equal(final.optimizer[name], value), name
    assert final.state["cursor"] == expected.state["cursor"]
    assert final.state["step"] == expected.state["step"] == 24
    assert val_records == sink(whole).of_kind("val")
    assert relayed.validate().loss == whole.validate().loss


def test_a_snapshot_holds_everything_needed_to_resume(
    make_trainer: TrainerFactory, quick: Config
) -> None:
    trainer = make_trainer(quick, seed=7)
    trainer.train(SegmentBudget(max_steps=4))
    snapshot = trainer.snapshot()
    state = snapshot.state

    assert set(snapshot.weights) == set(trainer.model.state_dict())
    assert any(name.startswith("muon.") for name in snapshot.optimizer)
    assert any(name.startswith("adam.") for name in snapshot.optimizer)
    assert state["step"] == 4
    assert state["cursor"] == trainer.stream.cursor.to_dict()
    assert state["cursor"]["offset"] > 0
    assert set(state["rng"]) == {"torch", "python", "numpy", "cuda"}
    assert state["config_hash"] == quick.canonical_hash()
    assert state["code_commit"] == "c" * 40
    assert state["seed"] == 7
    assert state["tokens_trained"] == 4 * 8 * 64

    files = snapshot.to_files()
    assert set(files) == {"weights", "optimizer", "state.json"}
    assert json.loads(files["state.json"])["step"] == 4
    assert Snapshot.from_files(files).state == state


def test_a_snapshot_of_another_run_is_refused(make_trainer: TrainerFactory, quick: Config) -> None:
    source = make_trainer(quick, cache="a")
    source.train(SegmentBudget(max_steps=2))
    snapshot = source.snapshot()

    other_config = make_trainer(quick.with_overrides({"optim.matrix_lr": 0.01}), cache="b")
    with pytest.raises(StateError, match="config hash"):
        other_config.restore(snapshot)
    other_seed = make_trainer(quick, seed=1, cache="c")
    with pytest.raises(StateError, match="seed"):
        other_seed.restore(snapshot)
    snapshot.state["format"] = 999
    with pytest.raises(StateError, match="format"):
        make_trainer(quick, cache="d").restore(snapshot)


def test_a_config_change_that_is_not_hashed_does_not_block_a_resume(
    make_trainer: TrainerFactory, quick: Config
) -> None:
    source = make_trainer(quick, cache="a")
    source.train(SegmentBudget(max_steps=2))
    relabelled = quick.with_overrides({"log.log_interval": 1, "eval.val_interval": 3})
    resumed = make_trainer(relabelled, cache="b")
    resumed.restore(source.snapshot())
    assert resumed.step == 2


def test_gradient_accumulation_gives_the_same_training_as_one_large_batch(
    make_trainer: TrainerFactory, quick: Config
) -> None:
    """The effective batch does not depend on how it is split (FR-TRN-03)."""
    whole = make_trainer(quick.with_overrides({"train.micro_batch_size": 8}), cache="a")
    split = make_trainer(quick.with_overrides({"train.micro_batch_size": 2}), cache="b")
    assert split.config.train.accumulation_steps == 4
    assert whole.config.canonical_hash() == split.config.canonical_hash()
    for trainer in (whole, split):
        trainer.train(SegmentBudget(max_steps=6))

    assert whole.stream.cursor == split.stream.cursor, "both read the same tokens"
    assert whole.last_train_loss == pytest.approx(split.last_train_loss, rel=1e-3)
    for name, value in whole.model.state_dict().items():
        assert torch.allclose(value, split.model.state_dict()[name], atol=2e-3), name


def test_the_same_seed_reproduces_and_another_seed_differs(
    make_trainer: TrainerFactory, quick: Config
) -> None:
    first = make_trainer(quick, seed=3, cache="a")
    second = make_trainer(quick, seed=3, cache="b")
    other = make_trainer(quick, seed=4, cache="c")
    for trainer in (first, second, other):
        trainer.train(SegmentBudget(max_steps=6))
    assert same_weights(first, second)
    assert not same_weights(first, other)
    assert first.last_train_loss == second.last_train_loss


def test_training_in_bf16_keeps_fp32_weights_and_still_learns(
    make_trainer: TrainerFactory, quick: Config
) -> None:
    """bf16 on a CPU exercises the mixed-precision path, not GPU numerics (FR-MOD-07)."""
    trainer = make_trainer(quick.with_overrides({"train.precision": "bf16"}))
    assert trainer.precision == "bf16"
    assert trainer.scaler is None
    report = trainer.train()
    losses = [record["loss"] for record in sink(trainer).of_kind("train")]
    assert report.stop_reason == "completed"
    assert losses[-1] < losses[0]
    assert all(parameter.dtype == torch.float32 for parameter in trainer.model.parameters())
    assert all(value.dtype == torch.float32 for value in trainer.snapshot().optimizer.values())


def test_the_trainer_uses_one_device(make_trainer: TrainerFactory, quick: Config) -> None:
    trainer = make_trainer(quick)
    devices = {parameter.device for parameter in trainer.model.parameters()}
    assert devices == {torch.device("cpu")}
    assert not isinstance(trainer.model, torch.nn.DataParallel)


def test_schedule_position_comes_from_the_step_not_from_the_session(
    make_trainer: TrainerFactory, quick: Config
) -> None:
    """A segment that starts at step 12 logs the multipliers of steps 12 onward."""
    whole = make_trainer(quick, cache="a", clock=FakeClock())
    whole.train()
    first = make_trainer(quick, cache="b")
    first.train(SegmentBudget(max_steps=12))
    second = make_trainer(quick, cache="c")
    second.restore(first.snapshot())
    second.train()
    expected = {r["step"]: r["lr_multiplier"] for r in sink(whole).of_kind("train")}
    resumed = {r["step"]: r["lr_multiplier"] for r in sink(second).of_kind("train")}
    assert resumed == {step: value for step, value in expected.items() if step > 12}


@pytest.mark.skipif(
    os.name == "nt" and shutil.which("cl") is None,
    reason="torch.compile on Windows needs the Microsoft C++ compiler (cl), which is not on PATH",
)
def test_a_compiled_model_trains_the_same_run_and_saves_the_same_state(
    make_trainer: TrainerFactory, quick: Config
) -> None:
    """torch.compile changes speed only. A CPU smoke test: about a minute of compiling."""
    plain = make_trainer(quick, cache="a")
    compiled = make_trainer(quick, cache="b", compile_model=True)
    assert compiled.compiled
    for trainer in (plain, compiled):
        trainer.train(SegmentBudget(max_steps=3))

    first, second = plain.snapshot(), compiled.snapshot()
    assert first.weights.keys() == second.weights.keys(), "no compile prefix in saved names"
    assert first.optimizer.keys() == second.optimizer.keys()
    for name, value in first.weights.items():
        assert torch.allclose(value, second.weights[name], atol=1e-4), name

    # A run can move between compiled and uncompiled segments.
    resumed = make_trainer(quick, cache="c")
    resumed.restore(Snapshot.from_files(second.to_files()))
    assert resumed.step == 3


# The two hooks for the shape probe: a token stream and a step timer (FR-BEN)


class ListTimer:
    def __init__(self) -> None:
        self.steps: list[tuple[float, float]] = []

    def record(self, *, forward_backward: float, optimizer: float) -> None:
        self.steps.append((forward_backward, optimizer))


def fixed_batch_trainer(make_setup: SetupFactory, config: Config, cache: str) -> Trainer:
    """A trainer that reads the first batch of the dataset over and over."""
    setup = make_setup(config, cache=cache)
    context = config.model.context_length

    def dataset(cursor: Cursor | None) -> TokenStream:
        return SequenceStream(setup.store, context, cursor)

    def fixed(cursor: Cursor | None) -> TokenStream:
        return FixedBatchStream(dataset, config.train.batch_size, cursor)

    return Trainer(setup, clock=FakeClock(), metrics=ListSink(), stream_factory=fixed)


def test_one_fixed_batch_is_learned_far_below_the_loss_on_fresh_text(
    make_setup: SetupFactory, tiny_config: Config
) -> None:
    config = tiny_config.with_overrides({"log.log_interval": 1, "eval.val_interval": 0})
    trainer = fixed_batch_trainer(make_setup, config, "fixed")
    trainer.train(SegmentBudget(max_steps=40))
    losses = [record["loss"] for record in sink(trainer).of_kind("train")]
    assert len(losses) == 40
    assert all(math.isfinite(loss) for loss in losses)
    assert losses[-1] < 0.5 * losses[0], "the same batch every step is memorised"
    assert trainer.stream.cursor.offset == 40 * config.train.batch_size


def test_an_injected_stream_survives_a_restore(
    make_setup: SetupFactory, tiny_config: Config
) -> None:
    """A restored trainer must read the stream it was given, not the dataset."""
    config = tiny_config.with_overrides({"eval.val_interval": 0})
    straight = fixed_batch_trainer(make_setup, config, "straight")
    straight.train(SegmentBudget(max_steps=9))

    first = fixed_batch_trainer(make_setup, config, "first")
    first.train(SegmentBudget(max_steps=5))
    files = first.snapshot().to_files()
    resumed = fixed_batch_trainer(make_setup, config, "resumed")
    resumed.restore(Snapshot.from_files(files))
    assert isinstance(resumed.stream, FixedBatchStream)
    assert resumed.stream.cursor == first.stream.cursor
    resumed.train(SegmentBudget(max_steps=4))

    assert resumed.step == straight.step == 9
    assert same_weights(straight, resumed)
    assert resumed.last_train_loss == straight.last_train_loss


def probe_like_config(tiny_config: Config) -> Config:
    """A provisional config that names no tokenizer and no dataset that exists."""
    return tiny_config.with_overrides(
        {
            "meta.status": "provisional",
            "meta.provisional_reason": "random tokens, no dataset",
            "tokenizer.name": "none",
            "tokenizer.vocab_size": 300,
            "tokenizer.vocab_hash": "",
            "data.manifest": "",
            "data.manifest_hash": "",
            "eval.val_interval": 0,
        }
    )


def random_token_trainer(config: Config, **kwargs: Any) -> Trainer:
    setup = prepare_synthetic(config, seed=0, code=CLEAN_CODE)

    def stream(cursor: Cursor | None) -> TokenStream:
        return RandomTokenStream(300, config.model.context_length, seed=0, cursor=cursor)

    return Trainer(
        setup, clock=kwargs.pop("clock", FakeClock()), metrics=ListSink(), stream_factory=stream,
        **kwargs,
    )  # fmt: skip


def test_a_setup_without_a_dataset_trains_on_random_tokens_and_resumes_exactly(
    tiny_config: Config,
) -> None:
    config = probe_like_config(tiny_config)
    straight = random_token_trainer(config)
    assert straight.validation is None
    report = straight.train(SegmentBudget(max_steps=6))
    assert report.stop_reason == "step_budget"
    assert report.last_train_loss is not None
    assert math.isfinite(report.last_train_loss)
    assert report.last_val_loss is None

    first = random_token_trainer(config)
    first.train(SegmentBudget(max_steps=2))
    resumed = random_token_trainer(config)
    resumed.restore(Snapshot.from_files(first.snapshot().to_files()))
    resumed.train(SegmentBudget(max_steps=4))
    assert same_weights(straight, resumed)


def test_a_setup_without_a_dataset_needs_a_token_stream(tiny_config: Config) -> None:
    setup = prepare_synthetic(probe_like_config(tiny_config), seed=0, code=CLEAN_CODE)
    with pytest.raises(StateError, match="needs a token stream"):
        Trainer(setup, clock=FakeClock(), metrics=ListSink())


def test_a_step_timer_is_told_both_parts_of_every_step(tiny_config: Config) -> None:
    timer = ListTimer()
    # Every reading of this clock is a quarter of a second after the last.
    trainer = random_token_trainer(
        probe_like_config(tiny_config), clock=TickingClock(0.25), step_timer=timer
    )
    trainer.train(SegmentBudget(max_steps=5))
    # Three readings a step: before the passes, after them, after the update.
    assert timer.steps == [(0.25, 0.25)] * 5


def test_a_step_that_hits_a_non_finite_loss_is_not_timed(tiny_config: Config) -> None:
    timer = ListTimer()
    trainer = random_token_trainer(probe_like_config(tiny_config), step_timer=timer)
    trainer.train(SegmentBudget(max_steps=2))
    with torch.no_grad():
        next(trainer.model.parameters()).fill_(float("nan"))
    report = trainer.train(SegmentBudget(max_steps=2))
    assert report.stop_reason == "non_finite_loss"
    assert len(timer.steps) == 2


def test_a_timer_does_not_change_what_is_trained(tiny_config: Config) -> None:
    config = probe_like_config(tiny_config)
    plain, timed = (
        random_token_trainer(config),
        random_token_trainer(config, step_timer=ListTimer()),
    )
    plain.train(SegmentBudget(max_steps=4))
    timed.train(SegmentBudget(max_steps=4))
    assert same_weights(plain, timed)
