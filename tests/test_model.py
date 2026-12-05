"""The dense transformer and its sizing (FR-MOD-01 to 04, 06, 07, 09)."""

import math
import re
from pathlib import Path
from typing import Any

import pytest
import torch

from cassandra_enos.config import Config, ConfigError, ModelConfig
from cassandra_enos.device import DeviceInfo, cpu_device
from cassandra_enos.model import (
    GPT,
    MemoryEstimateError,
    check_memory,
    count_parameters,
    estimate_training_memory,
)
from cassandra_enos.model.gpt import Block, value_embedding_table

from .conftest import REPO

VOCAB = 257
BASE: dict[str, Any] = {
    "depth": 4,
    "width_per_layer": 16,
    "head_dim": 16,
    "context_length": 32,
    "value_embedding_tables": 2,
}

# One entry per switchable baseline component (FR-MOD-02, FR-MOD-03).
SWITCHES: dict[str, dict[str, Any]] = {
    "rotary positions": {"position": "learned"},
    "QK-norm": {"qk_norm": False},
    "RMSNorm": {"norm": "layernorm"},
    "ReLU-squared MLP": {"activation": "gelu"},
    "untied embeddings": {"tied_embeddings": True},
    "zero-initialised projections": {"zero_init_projections": False},
    "value embeddings": {"value_embedding_tables": 0},
    "logit soft-cap": {"logit_softcap": 0.0},
}


def build(seed: int = 0, **overrides: Any) -> GPT:
    torch.manual_seed(seed)
    return GPT(ModelConfig(**{**BASE, **overrides}), VOCAB)


def tokens(batch: int = 2, time: int = 32, seed: int = 1) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (batch, time), generator=generator)


def trained_a_little(model: GPT) -> GPT:
    """Two plain gradient steps, so zero-initialised layers stop hiding other parts."""
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    for _ in range(2):
        x = tokens()
        model(x, x.roll(-1, dims=1)).backward()
        optimizer.step()
        optimizer.zero_grad()
    return model


@pytest.mark.parametrize("overrides", [{}, *SWITCHES.values()], ids=["baseline", *SWITCHES])
def test_parameter_count_from_the_config_matches_the_built_model(
    overrides: dict[str, Any],
) -> None:
    model = build(**overrides)
    counted = count_parameters(model.config, VOCAB)
    assert counted.total == sum(p.numel() for p in model.parameters())
    groups = {name: sum(p.numel() for p in ps) for name, ps in model.parameter_groups().items()}
    assert groups == {
        "matrix": counted.matrix,
        "embedding": counted.embedding,
        "unembedding": counted.unembedding,
        "scalar": counted.scalar,
    }


@pytest.mark.parametrize("overrides", [{}, *SWITCHES.values()], ids=["baseline", *SWITCHES])
def test_every_parameter_is_in_exactly_one_optimizer_group(overrides: dict[str, Any]) -> None:
    model = build(**overrides)
    grouped = [id(p) for ps in model.parameter_groups().values() for p in ps]
    assert len(grouped) == len(set(grouped))
    assert set(grouped) == {id(p) for p in model.parameters()}
    assert all(p.ndim == 2 for p in model.parameter_groups()["matrix"])


@pytest.mark.parametrize("component", list(SWITCHES))
def test_each_baseline_component_can_be_switched_by_config(component: str) -> None:
    """Switching a component changes what the model computes, with no code change."""
    baseline = trained_a_little(build())
    switched = trained_a_little(build(**SWITCHES[component]))
    x = tokens()
    with torch.no_grad():
        assert not torch.allclose(baseline(x), switched(x), atol=1e-6)


@pytest.mark.parametrize("overrides", [{}, *SWITCHES.values()], ids=["baseline", *SWITCHES])
def test_the_model_is_causal(overrides: dict[str, Any]) -> None:
    """Changing a later token never changes the logits at earlier positions."""
    model = trained_a_little(build(**overrides)).eval()
    x = tokens()
    changed = x.clone()
    changed[:, 20:] = (changed[:, 20:] + 1) % VOCAB
    with torch.no_grad():
        first, second = model(x), model(changed)
    assert torch.allclose(first[:, :20], second[:, :20], atol=1e-5)
    assert not torch.allclose(first[:, 20:], second[:, 20:], atol=1e-5)


@pytest.mark.parametrize("position", ["rotary", "learned"])
def test_the_order_of_earlier_tokens_matters(position: str) -> None:
    """Swapping two earlier tokens changes the prediction at the last position.

    The last position attends to the same set of tokens either way, so only
    position information can tell the two sequences apart.
    """
    model = trained_a_little(build(position=position)).eval()
    x = tokens(batch=1)
    swapped = x.clone()
    swapped[0, 2], swapped[0, 10] = x[0, 10], x[0, 2]
    assert x[0, 2] != x[0, 10]
    with torch.no_grad():
        assert not torch.allclose(model(x)[0, -1], model(swapped)[0, -1], atol=1e-5)


def test_zero_initialised_projections_give_the_uniform_loss_at_the_start() -> None:
    model = build()
    x = tokens()
    assert model(x, x).item() == pytest.approx(math.log(VOCAB), abs=1e-4)
    for block in model.blocks:
        assert isinstance(block, Block)
        assert torch.count_nonzero(block.attention.proj.weight) == 0
        assert torch.count_nonzero(block.mlp.proj.weight) == 0


def test_untied_embeddings_are_separate_and_tied_ones_are_shared() -> None:
    untied = build()
    assert untied.unembedding.weight is not untied.token_embedding.weight
    tied = build(tied_embeddings=True)
    assert tied.unembedding.weight is tied.token_embedding.weight


def test_the_soft_cap_bounds_the_logits() -> None:
    capped = trained_a_little(build(logit_softcap=2.0))
    with torch.no_grad():
        assert capped(tokens()).abs().max().item() <= 2.0


def test_value_embedding_tables_feed_the_first_and_last_layers_mirrored() -> None:
    assert [value_embedding_table(layer, 8, 3) for layer in range(8)] == [
        0, 1, 2, None, None, 2, 1, 0,
    ]  # fmt: skip
    assert [value_embedding_table(layer, 4, 0) for layer in range(4)] == [None] * 4


def test_the_same_seed_gives_the_same_weights() -> None:
    first, second, other = build(seed=3), build(seed=3), build(seed=4)
    for name, value in first.state_dict().items():
        assert torch.equal(value, second.state_dict()[name])
    assert not torch.equal(first.token_embedding.weight, other.token_embedding.weight)


@pytest.mark.parametrize("context", [1024, 2048])
def test_context_lengths_of_1024_and_2048_are_supported(context: int) -> None:
    torch.manual_seed(0)
    model = GPT(
        ModelConfig(
            depth=1,
            width_per_layer=16,
            head_dim=8,
            context_length=context,
            value_embedding_tables=0,
        ),
        VOCAB,
    )
    x = tokens(batch=1, time=context)
    with torch.no_grad():
        assert model(x).shape == (1, context, VOCAB)
    with pytest.raises(ValueError, match="exceeds the context length"):
        model(tokens(batch=1, time=context + 1))


def test_weights_stay_fp32_while_the_forward_pass_runs_in_bf16() -> None:
    model = build()
    x = tokens()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = model(x)
        loss = model(x, x.roll(-1, dims=1))
    assert logits.dtype == torch.bfloat16
    assert loss.dtype == torch.float32, "the loss is computed in fp32"
    loss.backward()
    for parameter in model.parameters():
        assert parameter.dtype == torch.float32
        assert parameter.grad is None or parameter.grad.dtype == torch.float32


def test_the_model_code_uses_stock_pytorch_only() -> None:
    """No FP8, Flash Attention 3, compiled extension or custom kernel (FR-MOD-04)."""
    forbidden = re.compile(
        r"flash_attn|float8|fp8|cpp_extension|load_inline|\.cu\b|cupy|numba|triton|xformers",
        re.IGNORECASE,
    )
    sources = [*(REPO / "src").rglob("*.py")]
    assert sources
    for path in sources:
        code = "\n".join(
            line for line in path.read_text().splitlines() if not line.lstrip().startswith("#")
        )
        code = re.sub(r'""".*?"""', "", code, flags=re.DOTALL)
        assert not forbidden.search(code), f"{path} mentions a forbidden dependency"
    assert not [*Path(REPO / "src").rglob("*.c"), *Path(REPO / "src").rglob("*.cpp")]
    assert (
        "scaled_dot_product_attention"
        in (REPO / "src" / "cassandra_enos" / "model" / "gpt.py").read_text()
    )


# Sizing and the memory check (FR-MOD-09)


def test_named_model_sizes() -> None:
    """Exact counts, so a change to the architecture shows up as a changed number."""
    counts = {
        name: count_parameters(config.model, config.tokenizer.vocab_size).total
        for name in ("g1", "g2", "enos")
        for config in [Config.named(name)]
    }
    assert counts == {"g1": 277_921_542, "g2": 458_642_438, "enos": 931_135_494}


def gpu(memory_gb: float) -> DeviceInfo:
    return DeviceInfo(
        kind="cuda",
        name="test",
        gpu_type="L4",
        total_memory_bytes=int(memory_gb * 1e9),
        supported_precisions=("bf16", "fp16", "fp32"),
    )


def test_memory_estimate_grows_with_what_should_make_it_grow(tiny_config: Config) -> None:
    base = estimate_training_memory(tiny_config, "bf16")
    assert base.total > base.weights + base.gradients
    assert base.weights == 4 * count_parameters(tiny_config.model, 257).total
    bigger_batch = tiny_config.with_overrides({"train.micro_batch_size": 8})
    assert estimate_training_memory(bigger_batch, "bf16").activations == 2 * base.activations
    deeper = tiny_config.with_overrides({"model.depth": 4})
    assert estimate_training_memory(deeper, "bf16").total > base.total
    assert estimate_training_memory(tiny_config, "fp32").activations > base.activations


def test_training_is_refused_when_the_estimate_exceeds_the_gpu() -> None:
    estimate = estimate_training_memory(Config.named("g1"), "bf16")
    assert check_memory(estimate, gpu(22.5)) is False
    with pytest.raises(MemoryEstimateError, match="estimated training memory"):
        check_memory(estimate, gpu(8.0))


def test_the_memory_refusal_has_an_explicit_override_that_is_reported() -> None:
    estimate = estimate_training_memory(Config.named("g1"), "bf16")
    assert check_memory(estimate, gpu(8.0), allow_overrun=True) is True
    assert check_memory(estimate, gpu(22.5), allow_overrun=True) is False


# What PyTorch reported on Colab on 5 December 2026.
L4_BYTES = 23_659_151_360
G4_BYTES = 101_974_081_536


def card(total_bytes: int) -> DeviceInfo:
    return DeviceInfo(
        kind="cuda",
        name="test",
        gpu_type="test",
        total_memory_bytes=total_bytes,
        supported_precisions=("bf16", "fp16", "fp32"),
    )


def flagship(context: int, micro_batch: int) -> Config:
    return Config.named("enos").with_overrides(
        {"model.context_length": context, "train.micro_batch_size": micro_batch}
    )


@pytest.mark.parametrize(
    ("context", "micro_batch", "total_bytes", "fitted"),
    [
        # The L4: what fitted and what ran out of memory.
        (2048, 1, L4_BYTES, True),
        (1024, 2, L4_BYTES, True),
        (2048, 2, L4_BYTES, False),
        (1024, 4, L4_BYTES, False),
        # The G4. A flat margin of a GiB let the last two through.
        (2048, 8, G4_BYTES, True),
        (1024, 16, G4_BYTES, True),
        (2048, 16, G4_BYTES, False),
        (1024, 32, G4_BYTES, False),
    ],
)
def test_the_memory_check_agrees_with_what_was_measured_on_colab(
    context: int, micro_batch: int, total_bytes: int, fitted: bool
) -> None:
    """The flagship shape on the two cards of 5 December 2026 (FR-MOD-09).

    Without the factor the check passed four of these that then ran out of
    memory. The cards' sizes are the ones PyTorch reported.
    """
    estimate = estimate_training_memory(flagship(context, micro_batch), "bf16")
    if fitted:
        assert check_memory(estimate, card(total_bytes)) is False
    else:
        with pytest.raises(MemoryEstimateError, match=r"safety factor of 1\.15"):
            check_memory(estimate, card(total_bytes))


def test_the_enos_config_is_the_shape_that_was_measured_to_fit_an_l4() -> None:
    """Context 2,048 at one sequence per forward pass (NFR-04, CFG-1).

    The owner's decision of 5 December 2026, from the probe's result on an
    L4. The config before it, 1,024 at micro-batch 4, ran out of memory.
    """
    enos = Config.named("enos")
    assert (enos.model.context_length, enos.train.micro_batch) == (2048, 1)
    assert enos.train.accumulation_steps == 32
    assert check_memory(estimate_training_memory(enos, "bf16"), card(L4_BYTES)) is False


def test_the_estimate_alone_would_have_passed_what_ran_out_of_memory() -> None:
    """Why the factor exists: these four are inside the card by the estimate."""
    for context, micro_batch, total_bytes in (
        (2048, 2, L4_BYTES),
        (1024, 4, L4_BYTES),
        (2048, 16, G4_BYTES),
        (1024, 32, G4_BYTES),
    ):
        estimate = estimate_training_memory(flagship(context, micro_batch), "bf16")
        assert estimate.total <= total_bytes
        assert check_memory(estimate, card(total_bytes), factor=1.0) is False


def test_a_memory_factor_below_one_is_refused(tiny_config: Config) -> None:
    estimate = estimate_training_memory(tiny_config, "fp32")
    with pytest.raises(ValueError, match="at least 1"):
        check_memory(estimate, card(L4_BYTES), factor=0.9)
    with pytest.raises(ConfigError, match=r"train\.memory_factor must be at least 1"):
        tiny_config.with_overrides({"train.memory_factor": 0.9})
    assert tiny_config.train.memory_factor == 1.15


def test_the_memory_factor_is_not_part_of_a_runs_identity(tiny_config: Config) -> None:
    other = tiny_config.with_overrides({"train.memory_factor": 1.3})
    assert other.canonical_hash() == tiny_config.canonical_hash()


def test_the_memory_check_passes_where_there_is_no_gpu(tiny_config: Config) -> None:
    assert check_memory(estimate_training_memory(tiny_config, "fp32"), cpu_device()) is False
