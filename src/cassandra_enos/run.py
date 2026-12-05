"""Everything checked before a run or a segment may start.

``prepare_run`` is the one place that decides whether training may begin. It
refuses when the config is provisional, the tokenizer or the dataset is not
the one the config recorded, the device cannot compute in the run's
precision, the memory estimate exceeds the GPU, or the code has uncommitted
changes. The last two have explicit overrides, and using one is reported so
the caller can record it (FR-MOD-09, FR-TRN-06).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import cast

from cassandra_enos.config import Config, ConfigError
from cassandra_enos.data.manifest import load_manifest
from cassandra_enos.data.store import ShardStore
from cassandra_enos.device import DeviceInfo, Precision, detect_device, resolve_precision
from cassandra_enos.model.sizing import (
    MemoryEstimate,
    ParameterCount,
    check_memory,
    count_parameters,
    estimate_training_memory,
)
from cassandra_enos.provenance import CodeState, read_code_state, repo_root, require_clean
from cassandra_enos.tokenizer import Tokenizer, load_tokenizer, verify_tokenizer


class DatasetMismatchError(ConfigError):
    """The dataset manifest is not the one the config recorded."""


@dataclass(frozen=True)
class TrainerSetup:
    """What the trainer needs, whatever the tokens come from."""

    config: Config
    seed: int
    device: DeviceInfo
    # The precision this segment computes in on this device.
    precision: Precision
    code: CodeState
    # True when the run started although the code had uncommitted changes.
    dirty_override: bool
    # True when the run started although the memory estimate exceeded the GPU.
    memory_override: bool
    parameters: ParameterCount
    memory: MemoryEstimate


@dataclass(frozen=True)
class RunSetup(TrainerSetup):
    """The setup of a run: a checked tokenizer and dataset as well."""

    tokenizer: Tokenizer
    store: ShardStore


def resolve_manifest_path(config: Config) -> Path:
    path = Path(config.data.manifest)
    return path if path.is_absolute() else repo_root() / path


def prepare_run(
    config: Config,
    *,
    seed: int,
    cache_dir: Path,
    device: DeviceInfo | None = None,
    code: CodeState | None = None,
    allow_dirty: bool = False,
    allow_memory_overrun: bool = False,
    keep_shards: bool = False,
) -> RunSetup:
    config.require_ready()

    tokenizer = load_tokenizer(config.tokenizer.name)
    verify_tokenizer(config.tokenizer, tokenizer)

    manifest = load_manifest(resolve_manifest_path(config))
    if manifest.identity_hash() != config.data.manifest_hash:
        raise DatasetMismatchError(
            f"dataset {manifest.name!r} has manifest hash {manifest.identity_hash()}, "
            f"but the config records {config.data.manifest_hash}"
        )

    device = device or detect_device()
    precision = resolve_precision(
        cast(Precision, config.train.precision),
        device,
        allow_mixed=config.train.allow_mixed_precision,
    )

    parameters = count_parameters(config.model, config.tokenizer.vocab_size)
    memory = estimate_training_memory(config, precision)
    memory_override = check_memory(
        memory, device, factor=config.train.memory_factor, allow_overrun=allow_memory_overrun
    )

    code = code or read_code_state()
    dirty_override = require_clean(code, allow_dirty=allow_dirty)

    return RunSetup(
        config=config,
        seed=seed,
        device=device,
        precision=precision,
        tokenizer=tokenizer,
        store=ShardStore(manifest, tokenizer, cache_dir, evict=not keep_shards),
        code=code,
        dirty_override=dirty_override,
        memory_override=memory_override,
        parameters=parameters,
        memory=memory,
    )


def prepare_synthetic(
    config: Config,
    *,
    seed: int,
    device: DeviceInfo | None = None,
    code: CodeState | None = None,
    allow_dirty: bool = False,
) -> TrainerSetup:
    """The setup of a shape-probe cell: a model shape and no dataset (FR-BEN).

    This is not the setup of a run. The config may be provisional, and it
    names no tokenizer and no dataset that exists: the caller gives the
    trainer a token stream of its own. Nothing made from it can be published
    as a run's checkpoint under a gate, because ``prepare_run`` still refuses
    the same config.

    The precision check and the uncommitted-code check are the run's own. The
    memory estimate is computed and never refuses: the probe exists to test
    that estimate, so ``memory_override`` says whether the check, with its
    safety factor, would have refused.
    """
    device = device or detect_device()
    precision = resolve_precision(
        cast(Precision, config.train.precision),
        device,
        allow_mixed=config.train.allow_mixed_precision,
    )
    parameters = count_parameters(config.model, config.tokenizer.vocab_size)
    memory = estimate_training_memory(config, precision)
    memory_override = check_memory(
        memory, device, factor=config.train.memory_factor, allow_overrun=True
    )
    code = code or read_code_state()
    dirty_override = require_clean(code, allow_dirty=allow_dirty)
    return TrainerSetup(
        config=config,
        seed=seed,
        device=device,
        precision=precision,
        code=code,
        dirty_override=dirty_override,
        memory_override=memory_override,
        parameters=parameters,
        memory=memory,
    )
