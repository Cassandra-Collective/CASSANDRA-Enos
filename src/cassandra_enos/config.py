"""Configs: the schema, TOML loading, named configs and the canonical hash.

A run is defined by a config, a seed and a code commit. The config's
canonical hash (FR-MOD-08) covers every field that changes the model or the
training result, and no field that does not. Every field must therefore be
declared with ``hashed(...)`` or ``unhashed(...)``; a test fails if a field is
declared any other way.

What is hashed: the model, the tokenizer's vocabulary hash, the data (through
the manifest hash, which covers shard checksums and their order), the
effective batch size, the optimizer, the schedules, the total number of
steps, the precision mode and the amount of validation data.

What is not hashed: the seed (kept beside the hash), how a batch is split
for gradient accumulation, logging and validation intervals, and anything
that only describes the config.
"""

import hashlib
import json
import tomllib
from collections.abc import Mapping
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from typing import Any, Self, get_type_hints

from cassandra_enos.provenance import repo_root

HASH_VERSION = 1

_HASHED = "hashed"
_CHOICES = "choices"


# The memory estimate is multiplied by this before it is compared with the
# card (FR-MOD-09). On the 72 configurations measured on an L4 and a G4 on
# 5 December 2026, any factor from 1.08 to 1.17 refuses every one that ran
# out of memory and none that fitted; 1.15 is the cautious end.
DEFAULT_MEMORY_FACTOR = 1.15


class ConfigError(ValueError):
    """A config file or value is invalid."""


class ProvisionalConfigError(ConfigError):
    """A provisional config was asked to train."""


def hashed(default: Any = MISSING, *, choices: tuple[str, ...] | None = None) -> Any:
    """A field that changes the model or the training result. It is in the hash."""
    return field(default=default, metadata={_HASHED: True, _CHOICES: choices})


def unhashed(default: Any = MISSING, *, choices: tuple[str, ...] | None = None) -> Any:
    """A field that does not change the result. It is left out of the hash."""
    return field(default=default, metadata={_HASHED: False, _CHOICES: choices})


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


@dataclass(frozen=True)
class MetaConfig:
    name: str = unhashed("")
    description: str = unhashed("")
    # A provisional config can be inspected (hash, parameter count, memory
    # estimate) but the trainer refuses to start a run from it.
    status: str = unhashed("ready", choices=("ready", "provisional"))
    provisional_reason: str = unhashed("")
    # The gate this config belongs to, for accounting. Empty for none.
    gate: str = unhashed("")

    def __post_init__(self) -> None:
        if self.status == "provisional":
            _require(bool(self.provisional_reason), "a provisional config must say why")


@dataclass(frozen=True)
class ModelConfig:
    """The dense transformer. Depth is the one size dial (FR-MOD-01).

    width = depth * width_per_layer, and heads = width / head_dim.
    """

    depth: int = hashed()
    width_per_layer: int = hashed(64)
    head_dim: int = hashed(128)
    context_length: int = hashed(1024)
    mlp_ratio: int = hashed(4)
    # The switchable baseline components (FR-MOD-02, FR-MOD-03). Each default
    # is the baseline; the other value is what an ablation compares against.
    position: str = hashed("rotary", choices=("rotary", "learned"))
    qk_norm: bool = hashed(True)
    norm: str = hashed("rmsnorm", choices=("rmsnorm", "layernorm"))
    activation: str = hashed("relu2", choices=("relu2", "gelu"))
    tied_embeddings: bool = hashed(False)
    zero_init_projections: bool = hashed(True)
    # Number of value-embedding tables. Table i feeds layer i and, mirrored,
    # layer depth-1-i. Zero switches value embeddings off.
    value_embedding_tables: int = hashed(3)
    # logits = cap * tanh(logits / cap). Zero switches the soft-cap off.
    logit_softcap: float = hashed(15.0)

    def __post_init__(self) -> None:
        _require(self.depth >= 1, "model.depth must be at least 1")
        _require(self.width_per_layer >= 1, "model.width_per_layer must be at least 1")
        _require(self.head_dim >= 2, "model.head_dim must be at least 2")
        _require(self.context_length >= 2, "model.context_length must be at least 2")
        _require(self.mlp_ratio >= 1, "model.mlp_ratio must be at least 1")
        _require(self.logit_softcap >= 0.0, "model.logit_softcap must not be negative")
        _require(
            self.width % self.head_dim == 0,
            f"model width {self.width} (depth {self.depth} x {self.width_per_layer}) "
            f"is not a multiple of head_dim {self.head_dim}",
        )
        if self.position == "rotary":
            _require(self.head_dim % 2 == 0, "rotary positions need an even model.head_dim")
        _require(
            0 <= 2 * self.value_embedding_tables <= self.depth,
            "model.value_embedding_tables needs depth of at least twice its value",
        )

    @property
    def width(self) -> int:
        return self.depth * self.width_per_layer

    @property
    def n_heads(self) -> int:
        return self.width // self.head_dim


@dataclass(frozen=True)
class TokenizerConfig:
    name: str = hashed()
    vocab_size: int = hashed()
    # SHA-256 of the vocabulary (FR-DAT-04). Empty only in a provisional config.
    vocab_hash: str = hashed("")

    def __post_init__(self) -> None:
        _require(bool(self.name), "tokenizer.name is required")
        _require(self.vocab_size >= 2, "tokenizer.vocab_size must be at least 2")


@dataclass(frozen=True)
class DataConfig:
    # Path of the dataset manifest, relative to the repository root. The path
    # is not hashed; the content it must have is.
    manifest: str = unhashed("")
    # Hash of the manifest's shard checksums in order. Empty only in a
    # provisional config.
    manifest_hash: str = hashed("")


@dataclass(frozen=True)
class TrainConfig:
    # Sequences per optimizer step. This is the effective batch size.
    batch_size: int = hashed()
    total_steps: int = hashed()
    precision: str = hashed("bf16", choices=("bf16", "fp16", "fp32"))
    # Whether a segment may run on a device that cannot compute in
    # ``precision`` (FR-RLY-11). It changes results, so it is hashed.
    allow_mixed_precision: bool = hashed(False)
    # Sequences per forward pass. Zero means the whole batch at once. The
    # split changes rounding order but not the mathematics, and a smaller GPU
    # needs a different split, so it is not hashed (FR-TRN-03).
    micro_batch_size: int = unhashed(0)
    # The safety factor on the memory estimate (FR-MOD-09). It decides
    # whether a run may start and changes no result, so it is not hashed.
    # A value other than the default is written to the run log.
    memory_factor: float = unhashed(DEFAULT_MEMORY_FACTOR)

    def __post_init__(self) -> None:
        _require(self.batch_size >= 1, "train.batch_size must be at least 1")
        _require(
            self.memory_factor >= 1.0,
            "train.memory_factor must be at least 1: it is a margin on the memory "
            "estimate, and the explicit override is the way past the check",
        )
        _require(self.total_steps >= 1, "train.total_steps must be at least 1")
        _require(self.micro_batch_size >= 0, "train.micro_batch_size must not be negative")
        _require(
            self.batch_size % self.micro_batch == 0,
            f"train.batch_size {self.batch_size} is not a multiple of "
            f"train.micro_batch_size {self.micro_batch}",
        )

    @property
    def micro_batch(self) -> int:
        return self.micro_batch_size or self.batch_size

    @property
    def accumulation_steps(self) -> int:
        return self.batch_size // self.micro_batch


@dataclass(frozen=True)
class OptimConfig:
    """Muon for the matrices, AdamW for embeddings and scalars (FR-TRN-01)."""

    matrix_lr: float = hashed(0.02)
    embedding_lr: float = hashed(0.2)
    unembedding_lr: float = hashed(0.004)
    scalar_lr: float = hashed(0.02)
    adam_beta1: float = hashed(0.8)
    adam_beta2: float = hashed(0.95)
    adam_eps: float = hashed(1e-10)
    weight_decay: float = hashed(0.0)
    muon_momentum: float = hashed(0.95)
    muon_momentum_start: float = hashed(0.85)
    muon_momentum_warmup_steps: int = hashed(300)
    muon_nesterov: bool = hashed(True)
    muon_ns_steps: int = hashed(5)

    def __post_init__(self) -> None:
        for name in ("matrix_lr", "embedding_lr", "unembedding_lr", "scalar_lr", "adam_eps"):
            _require(getattr(self, name) > 0.0, f"optim.{name} must be positive")
        for name in ("adam_beta1", "adam_beta2", "muon_momentum", "muon_momentum_start"):
            _require(0.0 <= getattr(self, name) < 1.0, f"optim.{name} must be in [0, 1)")
        _require(self.weight_decay >= 0.0, "optim.weight_decay must not be negative")
        _require(self.muon_momentum_warmup_steps >= 0, "optim warmup steps must not be negative")
        _require(self.muon_ns_steps >= 1, "optim.muon_ns_steps must be at least 1")


@dataclass(frozen=True)
class ScheduleConfig:
    """Learning-rate shape as a function of the global step only (FR-TRN-02).

    Linear warm-up over ``warmup_steps``, then constant, then a linear decay to
    ``final_lr_fraction`` over the last ``cooldown_fraction`` of the run.
    """

    warmup_steps: int = hashed(0)
    cooldown_fraction: float = hashed(0.4)
    final_lr_fraction: float = hashed(0.0)

    def __post_init__(self) -> None:
        _require(self.warmup_steps >= 0, "schedule.warmup_steps must not be negative")
        _require(0.0 <= self.cooldown_fraction <= 1.0, "schedule.cooldown_fraction not in [0, 1]")
        _require(0.0 <= self.final_lr_fraction <= 1.0, "schedule.final_lr_fraction not in [0, 1]")


@dataclass(frozen=True)
class EvalConfig:
    # Validation tokens scored, counted from the start of the fixed split.
    # Zero means the whole split. It changes the reported loss, so it is hashed.
    val_tokens: int = hashed(0)
    # Validate every this many steps during training. Zero means only at the
    # last step. Validation never changes training, so this is not hashed.
    val_interval: int = unhashed(0)
    # Sequences per validation forward pass. Zero means train.micro_batch_size.
    val_batch_size: int = unhashed(0)

    def __post_init__(self) -> None:
        for name in ("val_tokens", "val_interval", "val_batch_size"):
            _require(getattr(self, name) >= 0, f"eval.{name} must not be negative")


@dataclass(frozen=True)
class LogConfig:
    # Log step, loss, learning rate, tokens per second and memory every this
    # many steps (FR-TRN-05).
    log_interval: int = unhashed(50)

    def __post_init__(self) -> None:
        _require(self.log_interval >= 1, "log.log_interval must be at least 1")


@dataclass(frozen=True)
class RelayConfig:
    """How a run is kept in the checkpoint store. None of it changes the result."""

    # Verified checkpoints kept besides those a gate result was measured on
    # (FR-RLY-04; the SRS proposes two).
    retain_checkpoints: int = unhashed(2)
    # A checkpoint is written this often, and at the end of each segment
    # (FR-RLY-02 asks for 20 to 30 minutes).
    checkpoint_interval_minutes: float = unhashed(25.0)
    # A baton whose heartbeat is older than this many checkpoint intervals is
    # stale (FR-RLY-07; the SRS proposes three).
    stale_after_intervals: int = unhashed(3)
    # On a store without an atomic conditional write, a claim is confirmed by
    # reading the baton back after this long (FR-RLY-06).
    claim_confirm_seconds: float = unhashed(15.0)
    # Training stops this long before a segment's time budget ends, to leave
    # room for the last checkpoint to be written and uploaded (FR-RLY-14).
    final_save_minutes: float = unhashed(15.0)
    # A save that fails because the store fails is retried for this long
    # (proposed).
    save_retry_minutes: float = unhashed(5.0)
    # After a turn has released the baton, reclaim the space that deleted
    # checkpoints still hold, on a store that needs it (the Hugging Face store).
    compact_after_turn: bool = unhashed(True)
    # Whether a baton claim may rely on the Hugging Face store's conditional
    # write alone. False until `enos relay check-store` has passed on the real
    # repository; a claim is then also confirmed by reading it back (FR-RLY-06).
    hub_conditional_write_atomic: bool = unhashed(False)

    def __post_init__(self) -> None:
        _require(self.retain_checkpoints >= 1, "relay.retain_checkpoints must be at least 1")
        _require(
            self.checkpoint_interval_minutes > 0.0,
            "relay.checkpoint_interval_minutes must be positive",
        )
        _require(self.stale_after_intervals >= 1, "relay.stale_after_intervals must be at least 1")
        _require(
            self.claim_confirm_seconds >= 0.0, "relay.claim_confirm_seconds must not be negative"
        )
        _require(self.final_save_minutes >= 0.0, "relay.final_save_minutes must not be negative")
        _require(self.save_retry_minutes >= 0.0, "relay.save_retry_minutes must not be negative")

    @property
    def checkpoint_interval_seconds(self) -> float:
        return self.checkpoint_interval_minutes * 60.0

    @property
    def stale_after_seconds(self) -> float:
        """How old a heartbeat may be before the baton is stale."""
        return self.stale_after_intervals * self.checkpoint_interval_seconds


def _coerce(section: str, name: str, expected: type, value: Any) -> Any:
    where = f"{section}.{name}"
    if expected is bool:
        _require(isinstance(value, bool), f"{where} must be true or false")
        return value
    if expected is int:
        _require(isinstance(value, int) and not isinstance(value, bool), f"{where} must be an int")
        return value
    if expected is float:
        _require(
            isinstance(value, int | float) and not isinstance(value, bool),
            f"{where} must be a number",
        )
        # 1 and 1.0 are the same value and must hash the same.
        return float(value)
    if expected is str:
        _require(isinstance(value, str), f"{where} must be a string")
        return value
    raise ConfigError(f"{where} has an unsupported type {expected!r}")


def _build_section[T](cls: type[T], section: str, data: Mapping[str, Any]) -> T:
    hints = get_type_hints(cls)
    known = {f.name: f for f in fields(cls)}  # type: ignore[arg-type]
    unknown = sorted(set(data) - set(known))
    _require(not unknown, f"unknown field(s) in [{section}]: {', '.join(unknown)}")
    kwargs: dict[str, Any] = {}
    for name, spec in known.items():
        if name not in data:
            _require(spec.default is not MISSING, f"{section}.{name} is required")
            continue
        value = _coerce(section, name, hints[name], data[name])
        choices = spec.metadata.get(_CHOICES)
        if choices is not None:
            _require(value in choices, f"{section}.{name} must be one of {', '.join(choices)}")
        kwargs[name] = value
    return cls(**kwargs)


@dataclass(frozen=True)
class Config:
    meta: MetaConfig
    model: ModelConfig
    tokenizer: TokenizerConfig
    data: DataConfig
    train: TrainConfig
    optim: OptimConfig
    schedule: ScheduleConfig
    eval: EvalConfig
    log: LogConfig
    relay: RelayConfig

    def __post_init__(self) -> None:
        if self.meta.status == "ready":
            _require(
                bool(self.tokenizer.vocab_hash),
                "tokenizer.vocab_hash is required unless the config is provisional",
            )
            _require(
                bool(self.data.manifest) and bool(self.data.manifest_hash),
                "data.manifest and data.manifest_hash are required unless the config is "
                "provisional",
            )

    # Construction

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        sections = {f.name: f for f in fields(cls)}
        unknown = sorted(set(data) - set(sections))
        _require(not unknown, f"unknown section(s): {', '.join(unknown)}")
        hints = get_type_hints(cls)
        built: dict[str, Any] = {}
        for name in sections:
            raw = data.get(name, {})
            _require(isinstance(raw, Mapping), f"[{name}] must be a table")
            built[name] = _build_section(hints[name], name, raw)
        return cls(**built)

    @classmethod
    def load(cls, path: Path) -> Self:
        try:
            with path.open("rb") as handle:
                data = tomllib.load(handle)
        except FileNotFoundError as error:
            raise ConfigError(f"config file not found: {path}") from error
        except tomllib.TOMLDecodeError as error:
            raise ConfigError(f"{path} is not valid TOML: {error}") from error
        return cls.from_dict(data)

    @classmethod
    def named(cls, name: str) -> Self:
        """Load ``configs/<name>.toml`` from the repository (FR-MOD-01)."""
        _require(
            bool(name) and all(char.isalnum() or char in "-_" for char in name),
            f"invalid config name {name!r}",
        )
        return cls.load(named_config_dir() / f"{name}.toml")

    def with_overrides(self, overrides: Mapping[str, Any]) -> Self:
        """A copy with ``{"section.field": value}`` replaced. Revalidated in full."""
        data = self.to_dict()
        for dotted, value in overrides.items():
            section, _, name = dotted.partition(".")
            _require(section in data and bool(name), f"unknown config field {dotted!r}")
            _require(name in data[section], f"unknown config field {dotted!r}")
            data[section][name] = value
        return type(self).from_dict(data)

    # Views

    def to_dict(self) -> dict[str, dict[str, Any]]:
        """Every field, for storing the resolved config with a run."""
        return {
            section.name: {
                f.name: getattr(getattr(self, section.name), f.name)
                for f in fields(getattr(self, section.name))
            }
            for section in fields(self)
        }

    def hashed_view(self) -> dict[str, Any]:
        """Exactly the fields the canonical hash covers."""
        view: dict[str, Any] = {"hash_version": HASH_VERSION}
        for section in fields(self):
            value = getattr(self, section.name)
            chosen = {f.name: getattr(value, f.name) for f in fields(value) if f.metadata[_HASHED]}
            if chosen:
                view[section.name] = chosen
        return view

    def canonical_hash(self) -> str:
        """SHA-256 of the hashed fields in a canonical JSON form (FR-MOD-08)."""
        canonical = json.dumps(
            self.hashed_view(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        return hashlib.sha256(canonical.encode("ascii")).hexdigest()

    # Guards

    @property
    def is_provisional(self) -> bool:
        return self.meta.status == "provisional"

    def require_ready(self) -> None:
        """Refuse to train from a provisional config."""
        if self.is_provisional:
            raise ProvisionalConfigError(
                f"config {self.meta.name!r} is provisional and cannot start a run: "
                f"{self.meta.provisional_reason}"
            )


def named_config_dir() -> Path:
    return repo_root() / "configs"


def named_configs() -> list[str]:
    return sorted(path.stem for path in named_config_dir().glob("*.toml"))
