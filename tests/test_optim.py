"""Muon, AdamW groups and the schedules (FR-TRN-01, FR-TRN-02)."""

import itertools

import pytest
import torch

from cassandra_enos.config import Config
from cassandra_enos.model import GPT
from cassandra_enos.optim import (
    Muon,
    apply_schedule,
    build_optimizers,
    lr_multiplier,
    muon_momentum,
    orthogonalise,
)
from cassandra_enos.state import (
    bytes_to_json,
    bytes_to_tensors,
    json_to_bytes,
    pack_optimizer,
    tensors_to_bytes,
    unpack_optimizer,
)


@pytest.mark.parametrize("shape", [(32, 128), (128, 32), (48, 96)])
def test_orthogonalise_pushes_singular_values_towards_one(shape: tuple[int, int]) -> None:
    generator = torch.Generator().manual_seed(0)
    matrix = torch.randn(shape, generator=generator) * 37.0
    values = torch.linalg.svdvals(orthogonalise(matrix, 5, torch.float32))
    assert values.min().item() > 0.5
    assert values.max().item() < 1.3


def test_orthogonalise_keeps_the_direction_of_the_update() -> None:
    generator = torch.Generator().manual_seed(1)
    matrix = torch.randn((16, 64), generator=generator)
    assert (orthogonalise(matrix, 5, torch.float32) * matrix).sum().item() > 0


def test_orthogonalise_ignores_the_scale_of_its_input() -> None:
    generator = torch.Generator().manual_seed(2)
    matrix = torch.randn((16, 64), generator=generator)
    small = orthogonalise(matrix * 1e-3, 5, torch.float32)
    large = orthogonalise(matrix * 1e3, 5, torch.float32)
    assert torch.allclose(small, large, atol=1e-3)


def test_muon_only_takes_matrices() -> None:
    vector = torch.nn.Parameter(torch.ones(4))
    vector.grad = torch.ones(4)
    with pytest.raises(ValueError, match="matrices only"):
        Muon([vector], lr=0.1).step()


def test_muon_lowers_a_simple_loss() -> None:
    torch.manual_seed(0)
    weight = torch.nn.Parameter(torch.randn(8, 16))
    target = torch.randn(8, 16)
    optimizer = Muon([weight], lr=0.1)
    first = ((weight - target) ** 2).sum().item()
    for _ in range(200):
        loss = ((weight - target) ** 2).sum()
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()
        optimizer.zero_grad()
    assert ((weight - target) ** 2).sum().item() < first / 4


def tiny_model(config: Config, seed: int = 0) -> GPT:
    torch.manual_seed(seed)
    return GPT(config.model, config.tokenizer.vocab_size)


def step(model: GPT, optimizers: object, seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 257, (4, 32), generator=generator)
    model(x, x.roll(-1, dims=1)).backward()
    for optimizer in optimizers.named().values():  # type: ignore[attr-defined]
        optimizer.step()
        optimizer.zero_grad()


def test_matrices_go_to_muon_and_everything_else_to_adamw(tiny_config: Config) -> None:
    model = tiny_model(tiny_config)
    optimizers = build_optimizers(model, tiny_config, torch.float32)
    muon_ids = {id(p) for g in optimizers.muon.param_groups for p in g["params"]}
    adam_ids = {id(p) for g in optimizers.adam.param_groups for p in g["params"]}
    groups = model.parameter_groups()
    assert muon_ids == {id(p) for p in groups["matrix"]}
    assert adam_ids == {
        id(p) for name in ("embedding", "unembedding", "scalar") for p in groups[name]
    }
    assert not muon_ids & adam_ids
    assert muon_ids | adam_ids == {id(p) for p in model.parameters()}
    names = {g["name"]: g["lr"] for g in optimizers.adam.param_groups}
    assert names == {
        "embedding": tiny_config.optim.embedding_lr,
        "unembedding": tiny_config.optim.unembedding_lr,
        "scalar": tiny_config.optim.scalar_lr,
    }


def test_all_optimizer_state_survives_serialisation(tiny_config: Config) -> None:
    """Saved through bytes and restored, both optimizers take an identical next step."""
    model = tiny_model(tiny_config)
    optimizers = build_optimizers(model, tiny_config, torch.float32)
    for seed in (1, 2, 3):
        step(model, optimizers, seed)

    weights = tensors_to_bytes(dict(model.state_dict()))
    saved = {}
    for name, optimizer in optimizers.named().items():
        tensors, meta = pack_optimizer(optimizer)
        assert tensors, f"{name} has state to save"
        saved[name] = (tensors_to_bytes(tensors), json_to_bytes(meta))

    restored_model = tiny_model(tiny_config, seed=99)
    restored_model.load_state_dict(bytes_to_tensors(weights))
    restored = build_optimizers(restored_model, tiny_config, torch.float32)
    for name, optimizer in restored.named().items():
        tensor_bytes, meta_bytes = saved[name]
        unpack_optimizer(optimizer, bytes_to_tensors(tensor_bytes), bytes_to_json(meta_bytes))

    step(model, optimizers, 4)
    step(restored_model, restored, 4)
    for name, value in model.state_dict().items():
        assert torch.equal(value, restored_model.state_dict()[name]), name


def test_restoring_into_a_differently_shaped_optimizer_is_refused(tiny_config: Config) -> None:
    from cassandra_enos.state import StateError

    model = tiny_model(tiny_config)
    optimizers = build_optimizers(model, tiny_config, torch.float32)
    step(model, optimizers, 1)
    tensors, meta = pack_optimizer(optimizers.adam)
    with pytest.raises(StateError):
        unpack_optimizer(optimizers.muon, tensors, meta)


# Schedules (FR-TRN-02)


def test_learning_rate_shape(tiny_config: Config) -> None:
    schedule = tiny_config.with_overrides(
        {"schedule.warmup_steps": 4, "schedule.cooldown_fraction": 0.5,
         "schedule.final_lr_fraction": 0.1}
    ).schedule  # fmt: skip
    values = [lr_multiplier(step, 20, schedule) for step in range(20)]
    assert values[:4] == pytest.approx([0.25, 0.5, 0.75, 1.0])
    assert values[4:10] == [1.0] * 6
    assert values[10] == 1.0
    assert values[19] == pytest.approx(1.0 - 0.9 * 0.9)
    assert all(a >= b for a, b in itertools.pairwise(values[10:]))
    assert lr_multiplier(20, 20, schedule) == pytest.approx(0.1)


def test_momentum_warms_up_linearly(tiny_config: Config) -> None:
    optim = tiny_config.with_overrides({"optim.muon_momentum_warmup_steps": 10}).optim
    assert muon_momentum(0, optim) == pytest.approx(0.85)
    assert muon_momentum(5, optim) == pytest.approx(0.90)
    assert muon_momentum(10, optim) == pytest.approx(0.95)
    assert muon_momentum(10_000, optim) == pytest.approx(0.95)
    no_warmup = tiny_config.with_overrides({"optim.muon_momentum_warmup_steps": 0}).optim
    assert muon_momentum(0, no_warmup) == pytest.approx(0.95)


def test_schedules_depend_on_the_step_alone(tiny_config: Config) -> None:
    """Asking in any order, any number of times, gives the same value for a step."""
    steps = [0, 7, 3, 119, 60, 7, 0]
    first = [lr_multiplier(s, 120, tiny_config.schedule) for s in steps]
    second = [lr_multiplier(s, 120, tiny_config.schedule) for s in reversed(steps)]
    assert first == list(reversed(second))
    assert [muon_momentum(s, tiny_config.optim) for s in steps] == [
        muon_momentum(s, tiny_config.optim) for s in steps
    ]
    with pytest.raises(ValueError, match="negative"):
        lr_multiplier(-1, 120, tiny_config.schedule)


def test_apply_schedule_sets_rates_and_momentum_from_the_step(tiny_config: Config) -> None:
    model = tiny_model(tiny_config)
    optimizers = build_optimizers(model, tiny_config, torch.float32)
    for step_index in (100, 2, 100):
        multiplier = apply_schedule(optimizers, step_index, tiny_config)
        assert multiplier == lr_multiplier(step_index, 120, tiny_config.schedule)
        for optimizer in optimizers.named().values():
            for group in optimizer.param_groups:
                assert group["lr"] == pytest.approx(group["base_lr"] * multiplier)
        assert optimizers.muon.param_groups[0]["momentum"] == muon_momentum(
            step_index, tiny_config.optim
        )
