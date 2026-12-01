"""Supporting modules: device and precision, code provenance, saved state, the clock."""

import pickle
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from cassandra_enos.clock import FakeClock, SystemClock
from cassandra_enos.device import (
    DeviceInfo,
    PrecisionMismatchError,
    cpu_device,
    detect_device,
    needs_grad_scaler,
    normalise_gpu_name,
    resolve_precision,
)
from cassandra_enos.provenance import (
    CodeState,
    ProvenanceError,
    UncommittedChangesError,
    commit_of_path,
    is_ancestor,
    read_code_state,
    require_clean,
)
from cassandra_enos.state import (
    StateError,
    bytes_to_json,
    bytes_to_tensors,
    capture_rng,
    json_to_bytes,
    restore_rng,
    tensors_to_bytes,
)

from .conftest import git

T4 = DeviceInfo("cuda", "Tesla T4", "T4", 15 * 10**9, ("fp16", "fp32"))
L4 = DeviceInfo("cuda", "NVIDIA L4", "L4", 22 * 10**9, ("bf16", "fp16", "fp32"))


# Device and precision (FR-MOD-07, FR-BEN-03, FR-RLY-11)


@pytest.mark.parametrize(
    ("name", "label"),
    [
        ("Tesla T4", "T4"),
        ("NVIDIA L4", "L4"),
        ("NVIDIA A100-SXM4-40GB", "A100"),
        ("NVIDIA H100", "NVIDIA H100"),
        ("", "unknown"),
    ],
)
def test_gpu_names_map_to_labels(name: str, label: str) -> None:
    assert normalise_gpu_name(name) == label


def test_this_machine_is_a_cpu() -> None:
    """Every test in this repository runs without a GPU."""
    device = detect_device()
    assert device == cpu_device()
    assert device.total_memory_bytes is None


def test_a_supported_precision_is_used_as_asked() -> None:
    assert resolve_precision("bf16", L4, allow_mixed=False) == "bf16"
    assert resolve_precision("fp16", T4, allow_mixed=False) == "fp16"
    assert resolve_precision("fp32", cpu_device(), allow_mixed=False) == "fp32"


def test_a_precision_mismatch_is_refused_unless_the_config_allows_it() -> None:
    with pytest.raises(PrecisionMismatchError, match="Refusing to mix precision"):
        resolve_precision("bf16", T4, allow_mixed=False)
    assert resolve_precision("bf16", T4, allow_mixed=True) == "fp16"


def test_only_fp16_on_a_gpu_needs_loss_scaling() -> None:
    assert needs_grad_scaler(T4, "fp16")
    assert not needs_grad_scaler(L4, "bf16")
    assert not needs_grad_scaler(cpu_device(), "fp32")


# Code provenance (FR-TRN-06)


def test_a_clean_checkout_reports_its_commit(scratch_repo: Path) -> None:
    state = read_code_state(scratch_repo)
    assert state.commit == git(scratch_repo, "rev-parse", "HEAD")
    assert not state.dirty
    assert require_clean(state, allow_dirty=False) is False


def test_edits_and_new_files_both_count_as_uncommitted(scratch_repo: Path) -> None:
    (scratch_repo / "README").write_text("edited\n")
    assert read_code_state(scratch_repo).dirty_paths == ("README",)
    git(scratch_repo, "checkout", "README")
    (scratch_repo / "new_module.py").write_text("x = 1\n")
    assert read_code_state(scratch_repo).dirty_paths == ("new_module.py",)


def test_ignored_files_do_not_count_as_uncommitted(scratch_repo: Path) -> None:
    (scratch_repo / ".gitignore").write_text("local/\n")
    git(scratch_repo, "add", ".gitignore")
    git(scratch_repo, "commit", "-q", "-m", "ignore")
    (scratch_repo / "local").mkdir()
    (scratch_repo / "local" / "cache.bin").write_text("x")
    assert not read_code_state(scratch_repo).dirty


def test_uncommitted_code_is_refused_unless_overridden(scratch_repo: Path) -> None:
    (scratch_repo / "README").write_text("edited\n")
    state = read_code_state(scratch_repo)
    with pytest.raises(UncommittedChangesError, match="uncommitted code changes"):
        require_clean(state, allow_dirty=False)
    assert require_clean(state, allow_dirty=True) is True, "the override is reported"


def test_a_folder_that_is_not_a_checkout_has_no_commit(tmp_path: Path) -> None:
    with pytest.raises(ProvenanceError):
        read_code_state(tmp_path)
    assert not CodeState(commit="unknown", dirty=False).is_known


def test_commit_of_a_path_and_ancestry(scratch_repo: Path) -> None:
    first = git(scratch_repo, "rev-parse", "HEAD")
    (scratch_repo / "line.toml").write_text("threshold = 1\n")
    git(scratch_repo, "add", "line.toml")
    git(scratch_repo, "commit", "-q", "-m", "register")
    second = git(scratch_repo, "rev-parse", "HEAD")
    assert commit_of_path(Path("line.toml"), scratch_repo) == second
    assert commit_of_path(Path("README"), scratch_repo) == first
    assert commit_of_path(Path("absent"), scratch_repo) == ""
    assert is_ancestor(first, second, scratch_repo)
    assert is_ancestor(second, second, scratch_repo)
    assert not is_ancestor(second, first, scratch_repo)


# Saved state (FR-RLY-01, NFR-09)


def test_tensors_round_trip_exactly() -> None:
    tensors = {
        "matrix": torch.randn(3, 5),
        "scalar": torch.tensor(2.5),
        "steps": torch.tensor(7, dtype=torch.int64),
        "half": torch.randn(4).to(torch.bfloat16),
    }
    restored = bytes_to_tensors(tensors_to_bytes(tensors))
    assert set(restored) == set(tensors)
    for name, value in tensors.items():
        assert restored[name].dtype == value.dtype
        assert torch.equal(restored[name], value)


def test_saved_tensors_are_not_pickle_and_garbage_does_not_load() -> None:
    data = tensors_to_bytes({"w": torch.ones(2)})
    with pytest.raises(pickle.UnpicklingError):
        pickle.loads(data)
    with pytest.raises(Exception, match=r"(?i)header|invalid|deserial"):
        bytes_to_tensors(pickle.dumps({"w": [1.0, 2.0]}))


def test_json_state_is_canonical() -> None:
    first = json_to_bytes({"b": 1, "a": [1.5, None, "x"]})
    second = json_to_bytes({"a": [1.5, None, "x"], "b": 1})
    assert first == second
    assert bytes_to_json(first) == {"a": [1.5, None, "x"], "b": 1}
    with pytest.raises(StateError):
        bytes_to_json(b"[1, 2]")
    with pytest.raises(ValueError, match="Out of range"):
        json_to_bytes({"loss": float("nan")})


def test_random_state_is_captured_and_restored_through_json() -> None:
    torch.manual_seed(5)
    random.seed(5)
    np.random.seed(5)
    saved = json_to_bytes(capture_rng())
    expected = (torch.rand(3), random.random(), np.random.rand(3))
    for _ in range(4):
        torch.rand(10)
        random.random()
        np.random.rand(10)
    restore_rng(bytes_to_json(saved))
    assert torch.equal(torch.rand(3), expected[0])
    assert random.random() == expected[1]
    assert np.array_equal(np.random.rand(3), expected[2])


# The clock


def test_the_fake_clock_moves_only_when_told() -> None:
    clock = FakeClock()
    start = clock.monotonic()
    assert clock.monotonic() == start
    clock.advance(90.0)
    assert clock.monotonic() == start + 90.0
    assert clock.now() == start + 90.0
    with pytest.raises(ValueError, match="backwards"):
        clock.advance(-1.0)


def test_the_system_clock_moves_forward() -> None:
    clock = SystemClock()
    assert clock.monotonic() <= clock.monotonic()
    assert clock.now() > 1_700_000_000
