"""One task of the shape probe (FR-BEN, gate G0), on a CPU with tiny shapes.

Everything here validates the harness's own code. No number in it says
anything about a GPU.
"""

import json
import math
import os
from pathlib import Path
from typing import Any

import pytest
import torch

from cassandra_enos.device import DeviceInfo, cpu_device
from cassandra_enos.probe import worker
from cassandra_enos.probe.plan import (
    Plan,
    build_plan,
    cell_task,
    checkpoint_task,
    environment_task,
    first_contact_task,
    reload_task,
)
from cassandra_enos.probe.worker import Context, first_contact_setup, run_task
from cassandra_enos.provenance import CodeState, UncommittedChangesError

from .conftest import CLEAN_CODE, TickingClock

T4 = DeviceInfo("cuda", "Tesla T4", "T4", 15 * 10**9, ("fp16", "fp32"))
L4 = DeviceInfo("cuda", "NVIDIA L4", "L4", 22 * 10**9, ("bf16", "fp16", "fp32"))
TINY: Plan = build_plan("tiny")

FITS_FIELDS = {
    "status", "parameters", "matrix_parameters", "segment_precision", "accumulation_steps",
    "tokens_per_step", "estimate_bytes", "estimate_exceeded_card", "code_dirty", "build_seconds",
    "memory_after_build_bytes", "warmup_steps", "warmup_seconds", "warmup_step_seconds",
    "stop_reason", "last_loss", "timed_steps", "timed_seconds", "memory_at_rest_bytes",
    "peak_allocated_bytes", "peak_reserved_bytes", "tokens_per_second",
    "forward_backward_seconds_per_step", "optimizer_seconds_per_step", "optimizer_share_of_step",
    "forward_backward_seconds_per_micro_batch",
}  # fmt: skip


def context(**kwargs: Any) -> Context:
    kwargs.setdefault("device", cpu_device())
    kwargs.setdefault("code", CLEAN_CODE)
    return Context(**kwargs)


def tiny_cell(micro_batch: int = 2, **more: Any) -> dict[str, Any]:
    return {**cell_task(TINY, TINY.rows[0], micro_batch), **more}


# The environment


def test_the_environment_says_what_the_runtime_is(tmp_path: Path) -> None:
    result = run_task(environment_task(), tmp_path / "scratch", context())
    assert result["status"] == "ok"
    assert result["device_kind"] == "cpu"
    assert result["gpu_type"] == "cpu"
    # A CPU's bf16 is not a GPU's native bf16.
    assert result["native_bf16"] is False
    assert result["torch_version"] == torch.__version__
    assert result["python_version"].startswith("3.12.")
    for name in (
        "gpu_name", "gpu_total_memory_bytes", "gpu_free_memory_bytes", "supported_precisions",
        "cuda_version", "cudnn_version", "platform", "cpu_count", "host_memory_bytes",
        "uptime_seconds", "scratch_free_bytes", "nvidia_smi",
    ):  # fmt: skip
        assert name in result
    json.dumps(result, allow_nan=False)


# A grid cell


def test_a_cell_that_fits_reports_every_field(tmp_path: Path) -> None:
    # Every reading of this clock is a quarter of a second after the last, so
    # each of the two timed parts of a step lasts exactly that long.
    result = run_task(tiny_cell(), tmp_path, context(clock=TickingClock(0.25)))
    assert result["status"] == "fits"
    assert set(result) == FITS_FIELDS
    assert result["warmup_steps"] == TINY.timing.warmup_steps == 1
    assert result["timed_steps"] == TINY.timing.min_steps == 2
    assert result["accumulation_steps"] == 2
    assert result["tokens_per_step"] == 4 * 64
    assert result["forward_backward_seconds_per_step"] == 0.25
    assert result["optimizer_seconds_per_step"] == 0.25
    assert result["optimizer_share_of_step"] == 0.5
    assert result["forward_backward_seconds_per_micro_batch"] == 0.125
    assert result["tokens_per_second"] > 0
    assert math.isfinite(result["last_loss"])
    estimate = result["estimate_bytes"]
    assert estimate["total"] >= sum(
        estimate[part] for part in ("weights", "gradients", "optimizer_state", "activations")
    )
    assert result["estimate_exceeded_card"] is False
    # A CPU has no GPU memory to read.
    assert result["peak_allocated_bytes"] is None
    json.dumps(result, allow_nan=False)


def test_the_memory_readings_come_from_the_reader(tmp_path: Path) -> None:
    def reader(device: DeviceInfo) -> dict[str, int | None]:
        return {"allocated": 10, "reserved": 20, "peak_allocated": 30, "peak_reserved": 40}

    result = run_task(tiny_cell(), tmp_path, context(memory=reader))
    assert result["memory_after_build_bytes"] == 10
    assert result["memory_at_rest_bytes"] == 10
    assert result["peak_allocated_bytes"] == 30
    assert result["peak_reserved_bytes"] == 40


def test_timed_steps_go_on_until_the_target_time_or_the_most_steps(tmp_path: Path) -> None:
    timing = {"warmup_steps": 1, "min_steps": 2, "target_seconds": 1e9, "max_steps": 5}
    result = run_task(tiny_cell(timing=timing), tmp_path, context(clock=TickingClock(0.25)))
    assert result["timed_steps"] == 5
    # With a target that is already passed, the least number of steps is timed.
    timing = {"warmup_steps": 2, "min_steps": 3, "target_seconds": 0.0, "max_steps": 50}
    result = run_task(tiny_cell(timing=timing), tmp_path, context(clock=TickingClock(0.25)))
    assert (result["warmup_steps"], result["timed_steps"]) == (2, 3)


@pytest.mark.parametrize(("batch_number", "phase"), [(1, "warmup"), (3, "timed")])
def test_out_of_memory_is_a_result_and_not_a_crash(
    tmp_path: Path, batch_number: int, phase: str
) -> None:
    """The error is raised inside the trainer's step, where a real one would be."""
    task = tiny_cell(simulate_out_of_memory_at_batch=batch_number)
    result = run_task(task, tmp_path, context())
    assert result["status"] == "does_not_fit"
    assert result["failed_in"] == phase
    assert result["simulated"] is True
    assert "tokens_per_second" not in result
    # What is known without training is still reported.
    assert result["parameters"] > 0
    assert result["estimate_bytes"]["total"] > 0
    json.dumps(result, allow_nan=False)


def test_only_out_of_memory_counts_as_does_not_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Any other failure is an error for the harness to record, never "does not fit"."""

    class Broken:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("CUDA error: device-side assert triggered")

    monkeypatch.setattr(worker, "RandomTokenStream", Broken)
    with pytest.raises(RuntimeError, match="device-side assert"):
        run_task(tiny_cell(), tmp_path, context())


def test_a_cell_refuses_uncommitted_code_unless_allowed(tmp_path: Path) -> None:
    dirty = CodeState(commit="d" * 40, dirty=True, dirty_paths=("src/x.py",))
    with pytest.raises(UncommittedChangesError):
        run_task(tiny_cell(), tmp_path, context(code=dirty))
    result = run_task(tiny_cell(allow_dirty=True), tmp_path, context(code=dirty))
    assert result["status"] == "fits"
    assert result["code_dirty"] is True


def test_an_unknown_task_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown probe task"):
        run_task({"kind": "holiday", "key": "x"}, tmp_path, context())


# Part A: the first contact and the reload


@pytest.fixture(scope="module")
def part_a(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """Part A on the tiny config: trained and saved by one trainer, reloaded by another."""
    scratch = tmp_path_factory.mktemp("part-a")
    saved = run_task(first_contact_task(TINY), scratch, context())
    loaded = run_task(reload_task(TINY, saved), scratch, context())
    return scratch, saved, loaded


def test_the_first_contact_trains_on_one_batch_and_the_loss_falls(
    part_a: tuple[Path, dict[str, Any], dict[str, Any]],
) -> None:
    _, saved, _ = part_a
    assert saved["status"] == "ok"
    assert saved["steps_trained"] == 50
    assert len(saved["losses"]) == 50
    assert saved["loss_finite"] is True
    assert saved["loss_falls"] is True
    # One fixed batch: a working model and optimizer drive the loss far down.
    assert saved["last_loss"] < 0.1 * saved["first_loss"]
    sizes = saved["checkpoint_bytes"]
    assert sizes["total"] == sizes["weights"] + sizes["optimizer"] + sizes["state.json"] > 0
    assert saved["save_seconds"] == saved["snapshot_seconds"] + saved["publish_seconds"]
    assert len(saved["losses_after_hex"]) == 2
    assert float.fromhex(saved["fixed_batch_loss_hex"]) == saved["fixed_batch_loss"]
    assert saved["process_id"] == os.getpid()
    json.dumps(saved, allow_nan=False)


def test_a_reloaded_checkpoint_gives_the_identical_loss(
    part_a: tuple[Path, dict[str, Any], dict[str, Any]],
) -> None:
    _, saved, loaded = part_a
    assert loaded["status"] == "ok"
    assert loaded["fixed_batch_loss_identical"] is True
    assert loaded["fixed_batch_loss_hex"] == saved["fixed_batch_loss_hex"]
    assert loaded["fixed_batch_loss_difference"] == 0.0
    # On a CPU in fp32 the steps trained after the load are identical as well:
    # the optimizer state, the step and the data position all came back.
    assert loaded["losses_after_identical"] is True
    assert loaded["losses_after"] == saved["losses_after"]
    assert loaded["step_restored"] == 50
    assert loaded["checkpoint_is_the_one_saved"] is True
    assert loaded["fell_back"] is False
    json.dumps(loaded, allow_nan=False)


def test_the_reload_status_follows_the_loss_on_the_same_batch_only(
    part_a: tuple[Path, dict[str, Any], dict[str, Any]],
) -> None:
    scratch, saved, _ = part_a
    # A saved loss that the checkpoint does not give: the reload differs.
    other = {**saved, "fixed_batch_loss_hex": (saved["fixed_batch_loss"] * 2).hex()}
    result = run_task(reload_task(TINY, other), scratch, context())
    assert result["status"] == "differs"
    assert result["fixed_batch_loss_identical"] is False
    assert result["fixed_batch_loss_difference"] > 0
    # A difference only in the steps trained afterwards is reported and does
    # not decide the status: on a GPU it can have two causes.
    drifted = {**saved, "losses_after_hex": [(2.0).hex(), (3.0).hex()]}
    result = run_task(reload_task(TINY, drifted), scratch, context())
    assert result["status"] == "ok"
    assert result["losses_after_identical"] is False
    assert result["losses_after_largest_difference"] > 0


def test_a_reload_without_a_checkpoint_is_an_error(tmp_path: Path) -> None:
    saved = {"fixed_batch_loss_hex": "0x0p+0", "losses_after_hex": [], "checkpoint_checksum": ""}
    with pytest.raises(RuntimeError, match="checkpoint is not in the scratch folder"):
        run_task(reload_task(TINY, saved), tmp_path, context())


def test_a_first_contact_whose_loss_does_not_fall_fails(tmp_path: Path) -> None:
    # One step cannot show a falling loss.
    task = {**first_contact_task(TINY), "steps": 1}
    result = run_task(task, tmp_path, context())
    assert result["status"] == "failed"
    assert result["loss_finite"] is True
    assert result["loss_falls"] is False
    # The loss was finite, so the checkpoint was still written and can be reloaded.
    assert "fixed_batch_loss_hex" in result


@pytest.mark.parametrize(("device", "precision"), [(L4, "bf16"), (T4, "fp16")], ids=["L4", "T4"])
def test_the_real_first_contact_is_set_up_from_the_bench_config(
    tmp_path: Path, device: DeviceInfo, precision: str
) -> None:
    """The real part A is prepared for each card without building the model.

    It is the G1-shaped model on the corpus in the repository, and its fixed
    batch is eight sequences of the full context.
    """
    task = first_contact_task(build_plan("full"))
    setup, stream_factory = first_contact_setup(task, context(device=device), tmp_path / "cache")
    assert setup.precision == precision
    assert setup.parameters.total == 277_921_542
    assert setup.config.train.batch_size == 8
    assert setup.config.train.micro_batch == 4
    stream = stream_factory(None)
    inputs, targets = stream.next_batch(8)
    assert inputs.shape == targets.shape == (8, 1024)
    # The same batch again, whatever the micro-batch split.
    again, _ = stream.next_batch(8)
    assert (again == inputs).all()
    assert int(inputs.max()) < 50_257


# The checkpoint's size and save time


def test_the_checkpoint_task_writes_one_through_the_real_code_and_sizes_it(
    tmp_path: Path,
) -> None:
    result = run_task(checkpoint_task(TINY), tmp_path, context(clock=TickingClock(0.5)))
    assert result["status"] == "ok"
    sizes = result["checkpoint_bytes"]
    assert sizes["total"] == sizes["weights"] + sizes["optimizer"] + sizes["state.json"]
    # Four bytes a parameter, and a little for the file's own header.
    assert 4 * result["parameters"] <= sizes["weights"] < 4 * result["parameters"] + 100_000
    assert result["save_seconds"] == result["snapshot_seconds"] + result["publish_seconds"] > 0
    # Nothing is left on the disk for the next task to run out of.
    assert not (tmp_path / "checkpoint-store").exists()
    json.dumps(result, allow_nan=False)


# The process


def test_the_worker_process_writes_its_result_file(tmp_path: Path) -> None:
    task_path, result_path = tmp_path / "task.json", tmp_path / "result.json"
    task_path.write_text(json.dumps(environment_task()), encoding="utf-8")
    code = worker.main(
        ["--task", str(task_path), "--result", str(result_path), "--scratch", str(tmp_path / "s")]
    )
    assert code == 0
    assert json.loads(result_path.read_text(encoding="utf-8"))["status"] == "ok"
    assert not result_path.with_suffix(".partial").exists()
