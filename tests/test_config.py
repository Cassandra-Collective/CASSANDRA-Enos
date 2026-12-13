"""Configs and the canonical hash (FR-MOD-01, FR-MOD-06, FR-MOD-08)."""

import dataclasses
from pathlib import Path
from typing import Any

import pytest

from cassandra_enos.config import (
    Config,
    ConfigError,
    ProvisionalConfigError,
    named_configs,
)
from cassandra_enos.relay.acceptance import needs_acceptance

# A value for each field that differs from the tiny config's and is still valid.
# Fields not listed here are perturbed by type.
PERTURBED: dict[str, dict[str, Any]] = {
    "meta.status": {"meta.status": "provisional", "meta.provisional_reason": "testing"},
    "model.depth": {"model.depth": 4},
    "model.width_per_layer": {"model.width_per_layer": 48},
    "model.head_dim": {"model.head_dim": 32},
    "model.value_embedding_tables": {"model.value_embedding_tables": 0},
    "train.batch_size": {"train.batch_size": 16},
    "train.micro_batch_size": {"train.micro_batch_size": 2},
    # It may not go below 1.
    "train.memory_factor": {"train.memory_factor": 1.3},
}


def all_fields(config: Config) -> list[tuple[str, dataclasses.Field[Any], Any]]:
    found = []
    for section in dataclasses.fields(config):
        value = getattr(config, section.name)
        for spec in dataclasses.fields(value):
            found.append((f"{section.name}.{spec.name}", spec, getattr(value, spec.name)))
    return found


def perturb(dotted: str, spec: dataclasses.Field[Any], value: Any) -> dict[str, Any]:
    if dotted in PERTURBED:
        return PERTURBED[dotted]
    choices = spec.metadata["choices"]
    if choices is not None:
        return {dotted: next(choice for choice in choices if choice != value)}
    if isinstance(value, bool):
        return {dotted: not value}
    if isinstance(value, int):
        return {dotted: value + 1}
    if isinstance(value, float):
        return {dotted: value / 2 + 0.0137}
    return {dotted: value + "x"}


def field_names(hashed: bool) -> list[str]:
    config = Config.named("tiny")
    return [name for name, spec, _ in all_fields(config) if spec.metadata["hashed"] is hashed]


def test_every_field_is_classified_as_hashed_or_not(tiny_config: Config) -> None:
    for name, spec, _ in all_fields(tiny_config):
        assert spec.metadata.get("hashed") in (True, False), f"{name} is not classified"


@pytest.mark.parametrize("dotted", field_names(hashed=True))
def test_changing_a_hashed_field_changes_the_hash(tiny_config: Config, dotted: str) -> None:
    spec, value = next((s, v) for name, s, v in all_fields(tiny_config) if name == dotted)
    changed = tiny_config.with_overrides(perturb(dotted, spec, value))
    assert changed.canonical_hash() != tiny_config.canonical_hash()


@pytest.mark.parametrize("dotted", field_names(hashed=False))
def test_changing_an_unhashed_field_keeps_the_hash(tiny_config: Config, dotted: str) -> None:
    spec, value = next((s, v) for name, s, v in all_fields(tiny_config) if name == dotted)
    changed = tiny_config.with_overrides(perturb(dotted, spec, value))
    assert changed != tiny_config
    assert changed.canonical_hash() == tiny_config.canonical_hash()


def test_the_split_of_hashed_and_unhashed_fields_is_the_agreed_one() -> None:
    assert set(field_names(hashed=False)) == {
        "meta.name",
        "meta.description",
        "meta.status",
        "meta.provisional_reason",
        "meta.gate",
        "data.manifest",
        "train.micro_batch_size",
        "train.memory_factor",
        "eval.val_interval",
        "eval.val_batch_size",
        "log.log_interval",
        "relay.retain_checkpoints",
        "relay.checkpoint_interval_minutes",
        "relay.stale_after_intervals",
        "relay.claim_confirm_seconds",
        "relay.final_save_minutes",
        "relay.save_retry_minutes",
        "relay.compact_after_turn",
        "relay.hub_conditional_write_atomic",
    }


def test_hash_is_stable_and_has_no_seed(tiny_config: Config) -> None:
    again = Config.named("tiny")
    assert again.canonical_hash() == tiny_config.canonical_hash()
    assert len(tiny_config.canonical_hash()) == 64
    # The seed belongs to the run, beside the config, never inside it.
    assert "seed" not in str(tiny_config.hashed_view())
    assert tiny_config.hashed_view()["hash_version"] == 1


def test_hash_survives_a_round_trip_through_a_dict(tiny_config: Config) -> None:
    assert Config.from_dict(tiny_config.to_dict()) == tiny_config


def test_an_integer_and_the_same_float_hash_the_same(tiny_config: Config) -> None:
    as_int = tiny_config.with_overrides({"model.logit_softcap": 15})
    as_float = tiny_config.with_overrides({"model.logit_softcap": 15.0})
    assert as_int.canonical_hash() == as_float.canonical_hash()


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"model.depth": 0}, "depth"),
        ({"model.depth": "two"}, "must be an int"),
        ({"model.qk_norm": 1}, "true or false"),
        ({"model.norm": "batchnorm"}, "must be one of"),
        ({"model.head_dim": 24}, "not a multiple of head_dim"),
        ({"model.value_embedding_tables": 2}, "value_embedding_tables"),
        ({"train.micro_batch_size": 3}, "not a multiple"),
        ({"train.precision": "fp8"}, "must be one of"),
        ({"optim.matrix_lr": 0.0}, "must be positive"),
        ({"schedule.cooldown_fraction": 1.5}, "cooldown_fraction"),
    ],
)
def test_invalid_values_are_refused(
    tiny_config: Config, override: dict[str, Any], message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        tiny_config.with_overrides(override)


def test_unknown_fields_and_sections_are_refused(tiny_config: Config) -> None:
    data = tiny_config.to_dict()
    data["model"]["dropout"] = 0.1
    with pytest.raises(ConfigError, match="unknown field"):
        Config.from_dict(data)
    data = tiny_config.to_dict()
    data["extras"] = {}
    with pytest.raises(ConfigError, match="unknown section"):
        Config.from_dict(data)
    with pytest.raises(ConfigError, match="unknown config field"):
        tiny_config.with_overrides({"model.nonexistent": 1})


def test_a_missing_required_field_is_refused(tiny_config: Config) -> None:
    data = tiny_config.to_dict()
    del data["model"]["depth"]
    with pytest.raises(ConfigError, match=r"model\.depth is required"):
        Config.from_dict(data)


def test_a_ready_config_must_record_tokenizer_and_dataset_hashes(tiny_config: Config) -> None:
    with pytest.raises(ConfigError, match="vocab_hash is required"):
        tiny_config.with_overrides({"tokenizer.vocab_hash": ""})
    with pytest.raises(ConfigError, match="manifest_hash are required"):
        tiny_config.with_overrides({"data.manifest_hash": ""})


def test_a_provisional_config_must_say_why(tiny_config: Config) -> None:
    with pytest.raises(ConfigError, match="must say why"):
        tiny_config.with_overrides({"meta.status": "provisional"})


def test_invalid_toml_and_missing_files_are_reported(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        Config.load(tmp_path / "absent.toml")
    broken = tmp_path / "broken.toml"
    broken.write_text("[model\n")
    with pytest.raises(ConfigError, match="not valid TOML"):
        Config.load(broken)
    with pytest.raises(ConfigError, match="invalid config name"):
        Config.named("../etc/passwd")


def test_the_named_configs_exist() -> None:
    assert {"tiny", "bench", "accept", "rehearse", "g1", "g2", "enos"} <= set(named_configs())


def test_the_rehearsal_trains_what_g1_trains_and_names_no_gate() -> None:
    rehearse, g1 = Config.named("rehearse"), Config.named("g1")
    # Everything that decides the result is G1's, so one hash covers both.
    assert rehearse.canonical_hash() == g1.canonical_hash()
    for section in ("model", "tokenizer", "data", "train", "optim", "schedule", "eval"):
        assert getattr(rehearse, section) == getattr(g1, section), section
    # It may train, and it is not a gate run: its result is never a gate result.
    rehearse.require_ready()
    assert rehearse.meta.gate == ""
    assert g1.meta.gate == "G1"
    # The gate-run guard asks an acceptance record of G1 and nothing of the rehearsal.
    assert needs_acceptance(g1)
    assert not needs_acceptance(rehearse)


@pytest.mark.parametrize(
    ("name", "depth", "width", "heads"),
    [("g1", 12, 768, 6), ("g2", 16, 1024, 8), ("enos", 24, 1536, 12)],
)
def test_size_follows_from_depth_by_the_rule(name: str, depth: int, width: int, heads: int) -> None:
    model = Config.named(name).model
    assert (model.depth, model.width, model.n_heads) == (depth, width, heads)
    assert model.width == model.depth * model.width_per_layer
    assert model.n_heads == model.width // model.head_dim


@pytest.mark.parametrize("name", ["g1", "g2", "enos"])
def test_gate_configs_are_provisional_and_cannot_train(name: str) -> None:
    config = Config.named(name)
    assert config.is_provisional
    with pytest.raises(ProvisionalConfigError, match="provisional"):
        config.require_ready()


def test_the_tiny_config_is_ready(tiny_config: Config) -> None:
    tiny_config.require_ready()


@pytest.mark.parametrize("context", [1024, 2048])
def test_both_context_lengths_are_valid_configs(tiny_config: Config, context: int) -> None:
    config = tiny_config.with_overrides({"model.context_length": context})
    assert config.model.context_length == context
    assert config.canonical_hash() != tiny_config.canonical_hash()
