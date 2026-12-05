"""What is checked before a run may start (FR-DAT-04, FR-MOD-09, FR-RLY-11, FR-TRN-06)."""

import pytest

from cassandra_enos.config import Config, ProvisionalConfigError
from cassandra_enos.device import DeviceInfo, PrecisionMismatchError, cpu_device
from cassandra_enos.model import MemoryEstimateError
from cassandra_enos.provenance import CodeState, UncommittedChangesError
from cassandra_enos.run import DatasetMismatchError, RunSetup, prepare_synthetic
from cassandra_enos.tokenizer import TokenizerMismatchError

from .conftest import REPO, SetupFactory, git

T4 = DeviceInfo("cuda", "Tesla T4", "T4", 15 * 10**9, ("fp16", "fp32"))
SMALL_GPU = DeviceInfo("cuda", "test", "L4", 100_000, ("bf16", "fp16", "fp32"))
DIRTY = CodeState(commit="d" * 40, dirty=True, dirty_paths=("src/cassandra_enos/trainer.py",))


def test_a_ready_config_on_a_cpu_is_accepted(make_setup: SetupFactory, tiny_config: Config) -> None:
    setup = make_setup()
    assert setup.device == cpu_device()
    assert setup.precision == "fp32"
    assert setup.tokenizer.vocab_hash == tiny_config.tokenizer.vocab_hash
    assert setup.store.manifest.identity_hash() == tiny_config.data.manifest_hash
    assert setup.parameters.total > 0
    assert setup.memory.total > 0
    assert (setup.dirty_override, setup.memory_override) == (False, False)


@pytest.mark.parametrize("name", ["g1", "g2", "enos"])
def test_a_provisional_config_cannot_start_a_run(make_setup: SetupFactory, name: str) -> None:
    with pytest.raises(ProvisionalConfigError):
        make_setup(Config.named(name))


def test_a_tokenizer_other_than_the_recorded_one_is_refused(
    make_setup: SetupFactory, tiny_config: Config
) -> None:
    with pytest.raises(TokenizerMismatchError):
        make_setup(tiny_config.with_overrides({"tokenizer.vocab_hash": "0" * 64}))


def test_a_dataset_other_than_the_recorded_one_is_refused(
    make_setup: SetupFactory, tiny_config: Config
) -> None:
    with pytest.raises(DatasetMismatchError, match="manifest hash"):
        make_setup(tiny_config.with_overrides({"data.manifest_hash": "0" * 64}))


def test_a_gpu_in_another_precision_mode_is_refused_unless_the_config_allows_it(
    make_setup: SetupFactory, tiny_config: Config
) -> None:
    bf16_run = tiny_config.with_overrides({"train.precision": "bf16"})
    with pytest.raises(PrecisionMismatchError):
        make_setup(bf16_run, device=T4)
    mixed = bf16_run.with_overrides({"train.allow_mixed_precision": True})
    assert make_setup(mixed, device=T4).precision == "fp16"


def test_a_run_that_does_not_fit_the_gpu_is_refused_unless_overridden(
    make_setup: SetupFactory, tiny_config: Config
) -> None:
    with pytest.raises(MemoryEstimateError):
        make_setup(device=SMALL_GPU)
    setup = make_setup(device=SMALL_GPU, allow_memory_overrun=True)
    assert setup.memory_override is True, "the override is reported so it can be recorded"


def test_uncommitted_code_is_refused_unless_overridden(make_setup: SetupFactory) -> None:
    with pytest.raises(UncommittedChangesError):
        make_setup(code=DIRTY)
    setup = make_setup(code=DIRTY, allow_dirty=True)
    assert setup.dirty_override is True, "the override is reported so it can be recorded"
    assert setup.code.commit == "d" * 40


def test_the_code_commit_is_read_from_this_checkout_by_default(make_setup: SetupFactory) -> None:
    setup = make_setup(code=None, allow_dirty=True)
    assert setup.code.commit == git(REPO, "rev-parse", "HEAD")


# The setup of a shape-probe cell: a model shape and no dataset (FR-BEN)


def test_a_probe_cell_is_set_up_from_a_config_no_run_could_start_from(
    make_setup: SetupFactory,
) -> None:
    config = Config.named("enos")
    with pytest.raises(ProvisionalConfigError):
        make_setup(config)
    l4 = DeviceInfo("cuda", "NVIDIA L4", "L4", 22 * 10**9, ("bf16", "fp16", "fp32"))
    setup = prepare_synthetic(config, seed=0, device=l4, code=DIRTY, allow_dirty=True)
    assert not isinstance(setup, RunSetup), "it holds no tokenizer and no dataset"
    assert setup.precision == "bf16"
    assert setup.parameters.total == 931_135_494
    assert setup.dirty_override


def test_a_probe_cell_keeps_the_run_s_checks_except_the_memory_refusal(
    tiny_config: Config,
) -> None:
    clean = CodeState(commit="c" * 40, dirty=False)
    # The estimate is what the probe tests, so it never refuses. It is recorded.
    over = prepare_synthetic(tiny_config, seed=0, device=SMALL_GPU, code=clean)
    assert over.memory_override
    assert over.memory.total > 100_000
    assert not prepare_synthetic(tiny_config, seed=0, code=clean).memory_override
    with pytest.raises(UncommittedChangesError):
        prepare_synthetic(tiny_config, seed=0, code=DIRTY)
    with pytest.raises(PrecisionMismatchError):
        prepare_synthetic(Config.named("enos"), seed=0, device=T4, code=clean)
