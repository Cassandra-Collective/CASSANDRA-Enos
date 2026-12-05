"""Validation loss on the fixed split (FR-EVL-01, FR-EVL-07, FR-DAT-08)."""

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from cassandra_enos.config import Config
from cassandra_enos.eval import (
    ResultRecord,
    build_result_record,
    validation_loss,
)
from cassandra_enos.run import RunSetup
from cassandra_enos.trainer import SegmentBudget, Trainer

from .conftest import TrainerFactory


@pytest.fixture
def trained(make_trainer: TrainerFactory, tiny_config: Config) -> Trainer:
    config = tiny_config.with_overrides({"train.total_steps": 12, "eval.val_tokens": 2048})
    trainer: Trainer = make_trainer(config)
    trainer.train(SegmentBudget(max_steps=6))
    return trainer


def run_setup(trainer: Trainer) -> RunSetup:
    """The trainer's setup, which for a run always holds its tokenizer and dataset."""
    assert isinstance(trainer.setup, RunSetup)
    return trainer.setup


# Validation loss (FR-EVL-01, FR-EVL-07)


def test_validation_loss_is_the_mean_cross_entropy_over_the_fixed_split(trained: Trainer) -> None:
    assert trained.validation is not None
    result = trained.validate()

    total, count = 0.0, 0
    trained.model.eval()
    with torch.no_grad():
        for inputs, targets in trained.validation.batches(3):
            logits = trained.model(torch.from_numpy(inputs))
            flat = logits.view(-1, logits.size(-1)).double()
            total += F.cross_entropy(
                flat, torch.from_numpy(targets).reshape(-1), reduction="sum"
            ).item()
            count += targets.size
    trained.model.train()

    assert result.tokens == count == 2048
    assert result.loss == pytest.approx(total / count, rel=1e-5)
    assert result.split_checksum == run_setup(trained).store.manifest.val_split_checksum()


def test_validation_gives_the_same_number_every_time_and_for_any_batch_size(
    trained: Trainer,
) -> None:
    assert trained.validation is not None
    first = trained.validate()
    assert trained.validate() == first
    for batch_size in (1, 5, 32):
        other = validation_loss(
            trained.model,
            trained.validation,
            device=trained.device,
            precision="fp32",
            batch_size=batch_size,
        )
        assert other.tokens == first.tokens
        assert other.loss == pytest.approx(first.loss, rel=1e-5)


def test_validation_changes_nothing_about_the_run(trained: Trainer) -> None:
    """It only reads: weights, optimizer, cursor, random state and mode are untouched."""
    before = trained.snapshot()
    assert trained.model.training
    trained.validate()
    after = trained.snapshot()

    assert trained.model.training
    assert all(parameter.grad is None for parameter in trained.model.parameters())
    assert before.state == after.state, "step, cursor and random state are unchanged"
    for name, value in before.weights.items():
        assert torch.equal(after.weights[name], value)
    for name, value in before.optimizer.items():
        assert torch.equal(after.optimizer[name], value)


def test_validating_during_training_does_not_change_the_training_result(
    make_trainer: TrainerFactory, tiny_config: Config
) -> None:
    base = tiny_config.with_overrides({"train.total_steps": 10, "eval.val_tokens": 1024})
    often = make_trainer(base.with_overrides({"eval.val_interval": 2}), cache="a")
    never = make_trainer(base.with_overrides({"eval.val_interval": 0}), cache="b")
    often.train()
    never.train()
    for name, value in often.model.state_dict().items():
        assert torch.equal(value, never.model.state_dict()[name]), name


def test_a_record_built_from_a_real_tiny_run(trained: Trainer) -> None:
    """Validation loss of a tiny CPU run, written as a result record end to end."""
    result = trained.validate()
    snapshot = trained.snapshot()
    record = build_result_record(
        run="tiny-s0",
        checkpoint_checksum="0" * 64,
        checkpoint_step=snapshot.state["step"],
        metric="validation_loss",
        value=result.loss,
        gpu_hours_by_type={"cpu": 0.001},
        compute_units=0.0,
        tokens_trained=snapshot.state["tokens_trained"],
        seeds=(trained.setup.seed,),
        code_commit=snapshot.state["code_commit"],
        config_hash=snapshot.state["config_hash"],
        tokenizer_hash=run_setup(trained).tokenizer.vocab_hash,
        not_tested=("Run on a CPU with a tiny model; nothing was measured on a GPU",),
        created_at=trained.clock.now(),
        val_split_checksum=result.split_checksum,
        val_tokens=result.tokens,
    )
    assert record.l4_hours == 0.0
    assert record.val_split_checksum == run_setup(trained).store.manifest.val_split_checksum()
    assert ResultRecord.from_json(record.to_json()) == record
