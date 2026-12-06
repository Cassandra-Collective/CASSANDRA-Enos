"""One task of the shape probe, done in this process (FR-BEN, gate G0).

The harness starts a new process for every task:

    python -m cassandra_enos.probe.worker --task task.json --result result.json

so each configuration meets an empty GPU and nothing one leaves behind can
reach the next. A task is a JSON object made by ``plan``; the result is a
JSON object with a ``status``:

    ok            the task ran and its checks held
    fits          a cell trained its timed steps
    does_not_fit  PyTorch raised its out-of-memory error. This is a result
    differs       a reloaded checkpoint did not give the loss it was saved at,
                  on the same batch, forward only
    failed        the first contact's loss was not finite or did not fall

Anything else that goes wrong is not caught here: the process ends with an
error, and the harness records that as an error, never as "does not fit".

Every cell drives the one trainer, with the two hooks it has for this: a
stream of random tokens and a step timer.

Everything here has run only on a CPU with a tiny model. The GPU memory
readings and the out-of-memory path are written from PyTorch's documentation
and are unverified until the probe runs on Colab.
"""

import argparse
import gc
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from cassandra_enos.clock import Clock, SystemClock
from cassandra_enos.config import Config
from cassandra_enos.data import (
    Batch,
    Cursor,
    FixedBatchStream,
    RandomTokenStream,
    SequenceStream,
    TokenStream,
)
from cassandra_enos.device import DeviceInfo, autocast, detect_device
from cassandra_enos.metrics import ListSink
from cassandra_enos.probe import repeat
from cassandra_enos.probe.plan import JsonDict, Shape, cell_config
from cassandra_enos.provenance import CodeState
from cassandra_enos.pyguard import python_refusal
from cassandra_enos.relay.checkpoint import (
    MANIFEST_FILE,
    checkpoint_key,
    load_checkpoint,
    publish_checkpoint,
)
from cassandra_enos.relay.local import LocalFolderStorage
from cassandra_enos.run import RunSetup, prepare_run, prepare_synthetic
from cassandra_enos.trainer import SegmentBudget, Trainer

SEED = 0
FIRST_CONTACT_RUN = "g0-first-contact"
CHECKPOINT_RUN = "g0-checkpoint-size"


class MemoryReader(Protocol):
    """Reads the GPU's memory counters. Injected so a CPU test can supply numbers."""

    def __call__(self, device: DeviceInfo) -> dict[str, int | None]: ...


def read_gpu_memory(device: DeviceInfo) -> dict[str, int | None]:
    """PyTorch's counters for this process. All None on a CPU."""
    if device.kind != "cuda":
        return {"allocated": None, "reserved": None, "peak_allocated": None, "peak_reserved": None}
    return {
        "allocated": int(torch.cuda.memory_allocated()),
        "reserved": int(torch.cuda.memory_reserved()),
        "peak_allocated": int(torch.cuda.max_memory_allocated()),
        "peak_reserved": int(torch.cuda.max_memory_reserved()),
    }


class ListTimer:
    """Keeps the two durations of every step the trainer reports."""

    def __init__(self) -> None:
        self.forward_backward: list[float] = []
        self.optimizer: list[float] = []

    def record(self, *, forward_backward: float, optimizer: float) -> None:
        self.forward_backward.append(forward_backward)
        self.optimizer.append(optimizer)

    def __len__(self) -> int:
        return len(self.optimizer)


class Context:
    """What a task needs from outside: the device, time, the code state, memory."""

    def __init__(
        self,
        *,
        device: DeviceInfo | None = None,
        clock: Clock | None = None,
        code: CodeState | None = None,
        memory: MemoryReader | None = None,
    ) -> None:
        self.device = device or detect_device()
        self.clock: Clock = clock or SystemClock()
        self.code = code
        self.memory: MemoryReader = memory or read_gpu_memory

    def synchronised(self) -> float:
        """The clock, read after the GPU has finished what it was given."""
        if self.device.kind == "cuda":
            torch.cuda.synchronize()
        return self.clock.monotonic()


def _release(device: DeviceInfo) -> None:
    gc.collect()
    if device.kind == "cuda":
        torch.cuda.empty_cache()


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


# The environment (part A, step 1)


def _host_memory_bytes() -> int | None:
    # Linux has os.sysconf and Windows does not.
    sysconf = getattr(os, "sysconf", None)
    if sysconf is None:
        return None
    try:
        return int(sysconf("SC_PHYS_PAGES")) * int(sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError):
        return None


def _uptime_seconds() -> float | None:
    """How long this machine has been up, where Linux says. Information only."""
    try:
        return float(Path("/proc/uptime").read_text(encoding="ascii").split()[0])
    except (OSError, ValueError, IndexError):
        return None


def _cudnn_version() -> int | None:
    version: Any = getattr(torch.backends.cudnn, "version")()  # noqa: B009 - untyped in PyTorch
    return None if version is None else int(version)


def _nvidia_smi(query: str = "name,driver_version,memory.total") -> str | None:
    """What the driver says about the card, or None where there is no driver."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def environment(context: Context, scratch: Path) -> JsonDict:
    """What this runtime is: the card, its memory, the versions, bf16 support."""
    device = context.device
    on_gpu = device.kind == "cuda"
    free = total = None
    if on_gpu:
        free, total = (int(value) for value in torch.cuda.mem_get_info())
    scratch.mkdir(parents=True, exist_ok=True)
    return {
        "status": "ok",
        "device_kind": device.kind,
        "gpu_type": device.gpu_type,
        "gpu_name": device.name,
        "gpu_total_memory_bytes": device.total_memory_bytes,
        "gpu_free_memory_bytes": free,
        "gpu_total_memory_bytes_by_driver": total,
        "supported_precisions": list(device.supported_precisions),
        # Whether the card computes bf16 itself. An emulated bf16 does not count.
        "native_bf16": on_gpu and "bf16" in device.supported_precisions,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": _cudnn_version() if on_gpu else None,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "host_memory_bytes": _host_memory_bytes(),
        "uptime_seconds": _uptime_seconds(),
        "scratch_free_bytes": shutil.disk_usage(scratch).free,
        "nvidia_smi": _nvidia_smi(),
        # Which machine this is: two sessions on one card type may or may
        # not have been given the same card.
        "gpu_uuid": _nvidia_smi("uuid"),
    }


# A grid cell (part B)


def _shape(task: JsonDict) -> Shape:
    return Shape(**task["shape"])


def _estimate(setup: Any) -> JsonDict:
    memory = setup.memory
    return {
        "weights": memory.weights,
        "gradients": memory.gradients,
        "optimizer_state": memory.optimizer_state,
        "activations": memory.activations,
        "total": memory.total,
    }


class _FailingStream:
    """A stream whose ``fail_at``-th batch raises PyTorch's out-of-memory error.

    For trying the harness on a CPU, which cannot run out of GPU memory. The
    error is raised where a real one would be: inside the trainer's step.
    """

    def __init__(self, inner: TokenStream, fail_at: int) -> None:
        self._inner = inner
        self._left = fail_at

    @property
    def cursor(self) -> Cursor:
        return self._inner.cursor

    def next_batch(self, n_sequences: int) -> Batch:
        self._left -= 1
        if self._left <= 0:
            raise torch.OutOfMemoryError("simulated: this cell was told not to fit")
        return self._inner.next_batch(n_sequences)


def _random_stream(
    shape: Shape, *, fail_at: int | None = None
) -> Callable[[Cursor | None], TokenStream]:
    def factory(cursor: Cursor | None) -> TokenStream:
        stream = RandomTokenStream(shape.vocab, shape.context, seed=SEED, cursor=cursor)
        return stream if fail_at is None else _FailingStream(stream, fail_at)

    return factory


def cell(task: JsonDict, context: Context) -> JsonDict:
    """Build one shape, warm it up, time optimizer steps, read the memory."""
    shape = _shape(task)
    timing = task["timing"]
    config = cell_config(
        shape,
        batch=task["batch"],
        micro_batch=task["micro_batch"],
        precision=task["precision"],
        allow_mixed_precision=task["allow_mixed_precision"],
    )
    setup = prepare_synthetic(
        config,
        seed=SEED,
        device=context.device,
        code=context.code,
        allow_dirty=bool(task.get("allow_dirty")),
    )
    device = setup.device
    tokens_per_step = task["batch"] * shape.context
    result: JsonDict = {
        "parameters": setup.parameters.total,
        "matrix_parameters": setup.parameters.matrix,
        "segment_precision": setup.precision,
        "accumulation_steps": config.train.accumulation_steps,
        "tokens_per_step": tokens_per_step,
        "estimate_bytes": _estimate(setup),
        # The probe exists to test the estimate, so the estimate never stops a
        # cell. This says whether it was over the card's memory.
        "estimate_exceeded_card": setup.memory_override,
        "code_dirty": setup.dirty_override,
    }

    # A CPU cannot run out of GPU memory, so a trial of the harness may ask
    # for the error instead: at the nth micro-batch the trainer reads.
    simulate = task.get("simulate_out_of_memory_at_batch")
    timer = ListTimer()
    trainer: Trainer | None = None
    phase = "build"
    try:
        if device.kind == "cuda":
            torch.cuda.reset_peak_memory_stats()
        started = context.synchronised()
        trainer = Trainer(
            setup,
            clock=context.clock,
            metrics=ListSink(),
            compile_model=bool(task["compiled"]),
            stream_factory=_random_stream(shape, fail_at=simulate),
            step_timer=timer,
        )
        built = context.synchronised()
        result["build_seconds"] = built - started
        result["memory_after_build_bytes"] = context.memory(device)["allocated"]

        phase = "warmup"
        warm = trainer.train(SegmentBudget(max_steps=timing["warmup_steps"]))
        warmed = context.synchronised()
        warm_steps = len(timer)
        result["warmup_steps"] = warm_steps
        result["warmup_seconds"] = warmed - built
        # The first step allocates the optimizers' state, and compiles the
        # model when torch.compile is on.
        result["warmup_step_seconds"] = [
            passes + update
            for passes, update in zip(timer.forward_backward, timer.optimizer, strict=True)
        ]

        phase = "timed"
        report = warm
        if warm.stop_reason == "step_budget":
            report = trainer.train(SegmentBudget(max_steps=timing["min_steps"]))
            left = timing["target_seconds"] - (context.synchronised() - warmed)
            more = timing["max_steps"] - timing["min_steps"]
            if report.stop_reason == "step_budget" and left > 0 and more > 0:
                report = trainer.train(SegmentBudget(max_steps=more, time_seconds=left))
        finished = context.synchronised()
    except torch.OutOfMemoryError as error:
        # A result, not a crash: this shape does not fit at this micro-batch.
        memory = context.memory(device)
        del trainer
        _release(device)
        result.update(
            {
                "status": "does_not_fit",
                "failed_in": phase,
                "peak_allocated_bytes": memory["peak_allocated"],
                "peak_reserved_bytes": memory["peak_reserved"],
                "message": str(error).splitlines()[0][:300] if str(error) else "",
                "simulated": simulate is not None,
            }
        )
        return result

    memory = context.memory(device)
    passes = timer.forward_backward[warm_steps:]
    updates = timer.optimizer[warm_steps:]
    timed_steps = len(updates)
    result.update(
        {
            "stop_reason": report.stop_reason,
            "last_loss": report.last_train_loss,
            "timed_steps": timed_steps,
            "timed_seconds": finished - warmed,
            "memory_at_rest_bytes": memory["allocated"],
            "peak_allocated_bytes": memory["peak_allocated"],
            "peak_reserved_bytes": memory["peak_reserved"],
        }
    )
    del trainer
    _release(device)
    if report.stop_reason == "non_finite_loss" or timed_steps == 0 or finished <= warmed:
        # Not a memory result. The harness records it as an error.
        raise RuntimeError(
            f"{task['key']}: no step could be timed (stopped: {report.stop_reason}, "
            f"last loss {report.last_train_loss})"
        )
    forward_backward, optimizer = _mean(passes), _mean(updates)
    result.update(
        {
            "status": "fits",
            # Steady state: the timed steps only, each a whole optimizer step
            # at the effective batch size.
            "tokens_per_second": timed_steps * tokens_per_step / (finished - warmed),
            "forward_backward_seconds_per_step": forward_backward,
            "optimizer_seconds_per_step": optimizer,
            "optimizer_share_of_step": optimizer / (forward_backward + optimizer),
            "forward_backward_seconds_per_micro_batch": (
                forward_backward / config.train.accumulation_steps
            ),
        }
    )
    return result


# The first contact (part A, steps 2 and 3)


def _first_contact_config(task: JsonDict) -> Config:
    return Config.named(task["config"]).with_overrides(
        {
            "train.batch_size": task["batch"],
            "train.micro_batch_size": task["micro_batch"],
            # More than is trained, so the run never reaches its end.
            "train.total_steps": 20 * (task["steps"] + task["steps_after"]),
            "eval.val_interval": 0,
            "log.log_interval": 1,
        }
    )


def first_contact_setup(
    task: JsonDict, context: Context, cache_dir: Path
) -> tuple[RunSetup, Callable[[Cursor | None], TokenStream]]:
    """The checked setup of part A, and its stream: the dataset's first batch, repeated."""
    config = _first_contact_config(task)
    setup: RunSetup = prepare_run(
        config,
        seed=SEED,
        cache_dir=cache_dir,
        device=context.device,
        code=context.code,
        allow_dirty=bool(task.get("allow_dirty")),
        # Recorded in the result. The estimate has never been checked on a GPU.
        allow_memory_overrun=True,
        keep_shards=True,
    )
    length = config.model.context_length

    def dataset(cursor: Cursor | None) -> TokenStream:
        return SequenceStream(setup.store, length, cursor)

    def fixed(cursor: Cursor | None) -> TokenStream:
        return FixedBatchStream(dataset, config.train.batch_size, cursor)

    return setup, fixed


def _first_contact_trainer(
    task: JsonDict, context: Context, cache_dir: Path
) -> tuple[Trainer, ListSink]:
    """The real model on the real dataset's first batch, served again and again."""
    setup, fixed = first_contact_setup(task, context, cache_dir)
    sink = ListSink()
    return Trainer(setup, clock=context.clock, metrics=sink, stream_factory=fixed), sink


def fixed_batch_loss(trainer: Trainer) -> float:
    """The loss on the whole fixed batch, forward only, with nothing updated."""
    stream = trainer.stream
    if not isinstance(stream, FixedBatchStream):
        raise TypeError("the trainer does not read a fixed batch")
    inputs, targets = stream.batch
    size = trainer.config.train.micro_batch
    losses: list[float] = []
    trainer.model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(inputs), size):
                x = torch.from_numpy(inputs[start : start + size]).to(trainer.device.torch_device)
                y = torch.from_numpy(targets[start : start + size]).to(trainer.device.torch_device)
                with autocast(trainer.device, trainer.precision):
                    loss = trainer.model(x, y)
                losses.append(float(loss.detach().double().item()))
    finally:
        trainer.model.train()
    return float(np.mean(np.asarray(losses, dtype=np.float64)))


def _losses(sink: ListSink) -> list[float]:
    return [float(record["loss"]) for record in sink.of_kind("train")]


def _train_after(trainer: Trainer, sink: ListSink, steps: int) -> list[float]:
    """Train ``steps`` more steps and return their losses."""
    before = len(_losses(sink))
    trainer.train(SegmentBudget(max_steps=steps))
    return _losses(sink)[before:]


def first_contact(task: JsonDict, context: Context, scratch: Path) -> JsonDict:
    """Train on one fixed batch, check the loss, and save a checkpoint."""
    trainer, sink = _first_contact_trainer(task, context, scratch / "cache")
    started = context.synchronised()
    report = trainer.train(SegmentBudget(max_steps=task["steps"]))
    trained = context.synchronised()
    losses = _losses(sink)
    finite = report.stop_reason == "step_budget" and all(math.isfinite(loss) for loss in losses)
    window = max(1, min(5, len(losses) // 2))
    falls = finite and _mean(losses[-window:]) < _mean(losses[:window])
    result: JsonDict = {
        "status": "ok" if finite and falls else "failed",
        "process_id": os.getpid(),
        "parameters": trainer.setup.parameters.total,
        "segment_precision": trainer.precision,
        "estimate_exceeded_card": trainer.setup.memory_override,
        "code_dirty": trainer.setup.dirty_override,
        "steps_trained": report.end_step,
        "stop_reason": report.stop_reason,
        "losses": losses,
        "first_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
        "loss_finite": finite,
        "loss_falls": falls,
        "train_seconds": trained - started,
        "tokens_per_second": report.tokens_trained / (trained - started)
        if trained > started
        else None,
        "peak_allocated_bytes": context.memory(trainer.device)["peak_allocated"],
        "peak_reserved_bytes": context.memory(trainer.device)["peak_reserved"],
    }
    if not finite:
        # After a non-finite loss there is nothing worth saving.
        return result

    loss = fixed_batch_loss(trainer)
    storage = LocalFolderStorage(scratch / "first-contact-store")
    before = context.synchronised()
    snapshot = trainer.snapshot()
    captured = context.synchronised()
    published = publish_checkpoint(
        storage,
        FIRST_CONTACT_RUN,
        snapshot,
        epoch=1,
        scratch=scratch / "first-contact-scratch",
        now=context.clock.now(),
    )
    saved = context.synchronised()
    del snapshot
    result.update(
        {
            "fixed_batch_loss": loss,
            # The exact value, bit for bit: a decimal would round it.
            "fixed_batch_loss_hex": loss.hex(),
            "checkpoint_checksum": published.ref.checksum,
            "checkpoint_bytes": _checkpoint_sizes(
                storage, FIRST_CONTACT_RUN, published.ref.directory
            ),
            "snapshot_seconds": captured - before,
            "publish_seconds": saved - captured,
            "save_seconds": saved - before,
        }
    )
    after = _train_after(trainer, sink, task["steps_after"])
    result["losses_after"] = after
    result["losses_after_hex"] = [value.hex() for value in after]
    return result


def _checkpoint_sizes(storage: LocalFolderStorage, run: str, directory: str) -> JsonDict:
    manifest = json.loads(storage.get(checkpoint_key(run, directory, MANIFEST_FILE)))
    sizes: JsonDict = {name: int(entry["size"]) for name, entry in manifest["files"].items()}
    sizes["total"] = sum(sizes.values())
    return sizes


def reload(task: JsonDict, context: Context, scratch: Path) -> JsonDict:
    """In a fresh process: load the checkpoint and compare with what was saved.

    The status follows one comparison: the forward-only loss on the fixed
    batch, which must be the saved one bit for bit. It shows the weights came
    back.

    The losses of the steps trained afterwards are reported beside it and do
    not decide the status. They agree only if the optimizer state, the step
    and the data position came back as well; but a trained step on a GPU is
    not known to repeat bit for bit, so a difference there has two possible
    causes and is for a person to judge. On a CPU in fp32 the tests require
    them identical.
    """
    trainer, sink = _first_contact_trainer(task, context, scratch / "cache")
    storage = LocalFolderStorage(scratch / "first-contact-store")
    started = context.synchronised()
    loaded = load_checkpoint(storage, FIRST_CONTACT_RUN, scratch=scratch / "first-contact-scratch")
    if loaded is None:
        raise RuntimeError("the first contact's checkpoint is not in the scratch folder")
    trainer.restore(loaded.snapshot)
    restored = context.synchronised()

    expected = task["expected"]
    loss = fixed_batch_loss(trainer)
    after = _train_after(trainer, sink, task["steps_after"])
    saved_loss = float.fromhex(expected["fixed_batch_loss_hex"])
    saved_after = [float.fromhex(value) for value in expected["losses_after_hex"]]
    same_loss = loss.hex() == expected["fixed_batch_loss_hex"]
    same_after = [value.hex() for value in after] == expected["losses_after_hex"]
    return {
        "status": "ok" if same_loss else "differs",
        "segment_precision": trainer.precision,
        "process_id": os.getpid(),
        "checkpoint_checksum": loaded.ref.checksum,
        "checkpoint_is_the_one_saved": loaded.ref.checksum == expected["checkpoint_checksum"],
        "fell_back": loaded.fallback,
        "load_seconds": restored - started,
        "step_restored": trainer.step - len(after),
        "fixed_batch_loss": loss,
        "fixed_batch_loss_hex": loss.hex(),
        "fixed_batch_loss_saved": saved_loss,
        "fixed_batch_loss_identical": same_loss,
        "fixed_batch_loss_difference": abs(loss - saved_loss),
        "losses_after": after,
        "losses_after_saved": saved_after,
        "losses_after_identical": same_after,
        "losses_after_largest_difference": max(
            (abs(mine - theirs) for mine, theirs in zip(after, saved_after, strict=False)),
            default=None,
        ),
    }


# The size and save time of a checkpoint (part B)


def checkpoint(task: JsonDict, context: Context, scratch: Path) -> JsonDict:
    """Write one checkpoint of a shape through the real checkpoint code, and size it.

    The store is a folder on local disk, so the time covers the copy of the
    state out of the GPU, writing the files, hashing them and storing them.
    It does not cover an upload.
    """
    shape = _shape(task)
    config = cell_config(
        shape,
        # One sequence a step: the checkpoint's size does not depend on it.
        batch=1,
        micro_batch=1,
        precision=task["precision"],
        allow_mixed_precision=task["allow_mixed_precision"],
    )
    setup = prepare_synthetic(
        config,
        seed=SEED,
        device=context.device,
        code=context.code,
        allow_dirty=bool(task.get("allow_dirty")),
    )
    result: JsonDict = {
        "parameters": setup.parameters.total,
        "segment_precision": setup.precision,
        "estimate_exceeded_card": setup.memory_override,
    }
    store_dir = scratch / "checkpoint-store"
    shutil.rmtree(store_dir, ignore_errors=True)
    try:
        trainer = Trainer(
            setup, clock=context.clock, metrics=ListSink(), stream_factory=_random_stream(shape)
        )
        # One step, so the optimizers' state exists and is saved.
        trainer.train(SegmentBudget(max_steps=1))
        storage = LocalFolderStorage(store_dir)
        before = context.synchronised()
        snapshot = trainer.snapshot()
        captured = context.synchronised()
        published = publish_checkpoint(
            storage,
            CHECKPOINT_RUN,
            snapshot,
            epoch=1,
            scratch=scratch / "checkpoint-scratch",
            now=context.clock.now(),
        )
        saved = context.synchronised()
        result.update(
            {
                "status": "ok",
                "checkpoint_bytes": _checkpoint_sizes(
                    storage, CHECKPOINT_RUN, published.ref.directory
                ),
                "snapshot_seconds": captured - before,
                "publish_seconds": saved - captured,
                "save_seconds": saved - before,
                "store": "a folder on local disk; no upload",
            }
        )
    except torch.OutOfMemoryError as error:
        result.update(
            {
                "status": "does_not_fit",
                "message": str(error).splitlines()[0][:300] if str(error) else "",
            }
        )
    finally:
        shutil.rmtree(store_dir, ignore_errors=True)
    return result


# Running one task


def run_task(task: JsonDict, scratch: Path, context: Context | None = None) -> JsonDict:
    """Do ``task`` in this process and return its result."""
    context = context or Context()
    kind = task["kind"]
    if kind == "environment":
        return environment(context, scratch)
    if kind == "cell":
        return cell(task, context)
    if kind == "first_contact":
        return first_contact(task, context, scratch)
    if kind == "reload":
        return reload(task, context, scratch)
    if kind == "checkpoint":
        return checkpoint(task, context, scratch)
    if kind == "repeat_list":
        return repeat.repeat_list(task, context, scratch)
    if kind == "repeat_run":
        return repeat.repeat_run(task, context, scratch)
    if kind == "repeat_forward":
        return repeat.repeat_forward(task, context, scratch)
    if kind == "repeat_store":
        return repeat.repeat_store(task, context, scratch)
    raise ValueError(f"unknown probe task {kind!r}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Do one task of the shape probe.")
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args(argv)
    refusal = python_refusal()
    if refusal is not None:
        print(f"enos: error: {refusal}", file=sys.stderr)
        return 2
    task = json.loads(args.task.read_text(encoding="utf-8"))
    result = run_task(task, args.scratch)
    # Written under another name first, so the harness never reads half a file.
    partial = args.result.with_suffix(".partial")
    partial.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    partial.replace(args.result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
