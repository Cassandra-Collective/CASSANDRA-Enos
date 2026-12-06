"""The one trainer (FR-TRN-01 to FR-TRN-08).

The benchmark, pretraining, ablations and fine-tuning all drive this class
through configs. It trains on one device, stops cleanly on a step budget, a
time budget or a stop request, and can capture and restore everything needed
to continue exactly where it stopped.

Where checkpoints are stored is not the trainer's concern. It hands a
``Snapshot`` to a callback; the relay layer supplies one that writes through
the storage interface.
"""

import hashlib
import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
import torch
from torch import Tensor
from torch.amp.grad_scaler import GradScaler

from cassandra_enos.clock import Clock, SystemClock
from cassandra_enos.data.stream import (
    Cursor,
    SequenceStream,
    StreamFactory,
    TokenStream,
    ValidationSet,
)
from cassandra_enos.device import autocast, compute_dtype, needs_grad_scaler
from cassandra_enos.eval.val_loss import ValidationResult, validation_loss
from cassandra_enos.metrics import ConsoleSink, MetricsSink
from cassandra_enos.model.gpt import GPT
from cassandra_enos.optim.build import apply_schedule, build_optimizers
from cassandra_enos.run import RunSetup, TrainerSetup
from cassandra_enos.state import (
    JsonDict,
    StateError,
    bytes_to_json,
    bytes_to_tensors,
    capture_rng,
    json_to_bytes,
    pack_optimizer,
    restore_rng,
    tensor_digest,
    tensors_to_bytes,
    unpack_optimizer,
)

SNAPSHOT_FORMAT = 1

StopReason = Literal["completed", "step_budget", "time_budget", "stop_requested", "non_finite_loss"]


@dataclass(frozen=True)
class SegmentBudget:
    # Stop after this many steps in this segment. None means no step budget.
    max_steps: int | None = None
    # Stop once this many seconds have passed in this segment. None means no time budget.
    time_seconds: float | None = None


@dataclass(frozen=True)
class SegmentReport:
    start_step: int
    end_step: int
    stop_reason: StopReason
    tokens_trained: int
    elapsed_seconds: float
    tokens_per_second: float
    last_train_loss: float | None
    last_val_loss: float | None
    peak_memory_bytes: int | None
    checkpoints: int


@dataclass
class Snapshot:
    """Everything needed to continue a run exactly (FR-RLY-01).

    ``weights`` and ``optimizer`` are named tensors. ``state`` is JSON: the
    step, the data cursor, the random-number state, the config hash, the seed
    and the code commit, plus the optimizers' non-tensor state.
    """

    weights: dict[str, Tensor]
    optimizer: dict[str, Tensor]
    state: JsonDict

    def to_files(self) -> dict[str, bytes]:
        """The three checkpoint files of the store layout, as bytes."""
        return {
            "weights": tensors_to_bytes(self.weights),
            "optimizer": tensors_to_bytes(self.optimizer),
            "state.json": json_to_bytes(self.state),
        }

    def digest(self) -> dict[str, str]:
        """SHA-256 of each part of the state, and of the three together.

        Two snapshots have the same digests only if a run continued from
        either would start from the same bits: the weights, the
        optimizers' state, and the step, data position, random-number
        state and the rest of ``state``.
        """
        parts = {
            "weights": tensor_digest(self.weights),
            "optimizer": tensor_digest(self.optimizer),
            "state": hashlib.sha256(json_to_bytes(self.state)).hexdigest(),
        }
        joined = "|".join(f"{name}={parts[name]}" for name in sorted(parts))
        return {**parts, "all": hashlib.sha256(joined.encode("ascii")).hexdigest()}

    @classmethod
    def from_files(cls, files: dict[str, bytes]) -> "Snapshot":
        return cls(
            weights=bytes_to_tensors(files["weights"]),
            optimizer=bytes_to_tensors(files["optimizer"]),
            state=bytes_to_json(files["state.json"]),
        )


CheckpointFn = Callable[["Trainer"], None]


class StepTimer(Protocol):
    """Receives how long each optimizer step took, split in two.

    ``forward_backward`` covers every forward and backward pass of the step,
    reading the tokens included. ``optimizer`` covers the Muon and AdamW
    updates and clearing the gradients. On a GPU the device is synchronised
    before each reading, so the work is finished when its time is read.
    """

    def record(self, *, forward_backward: float, optimizer: float) -> None: ...


def _own(tensor: Tensor) -> Tensor:
    """A CPU copy that later training steps cannot change."""
    return tensor.detach().to("cpu", copy=True)


class Trainer:
    def __init__(
        self,
        setup: TrainerSetup,
        *,
        clock: Clock | None = None,
        metrics: MetricsSink | None = None,
        compile_model: bool = False,
        stream_factory: StreamFactory | None = None,
        step_timer: StepTimer | None = None,
        deterministic: bool = False,
    ) -> None:
        """``setup`` is a run's, from ``prepare_run``, for every run.

        ``deterministic`` turns on PyTorch's deterministic algorithms. It
        is off by default and no command sets it: it exists for the trial
        of 6 December 2026. The switch is PyTorch's and belongs to the
        whole process, so it stays on after this trainer is gone, and an
        operation with no deterministic form then raises an error that
        names it. On a GPU some operations also need the variable
        ``CUBLAS_WORKSPACE_CONFIG`` set before CUDA starts; PyTorch says
        so in its own error if it is missing.

        ``stream_factory`` and ``step_timer`` are for the shape probe and are
        off by default. A stream factory replaces the dataset as the source
        of training tokens; it is also used on restore, so a restored trainer
        continues on the same stream. A step timer is told how long each step
        took; without one the trainer never synchronises the device.
        """
        self.setup = setup
        self.config = setup.config
        self.clock: Clock = clock or SystemClock()
        self.metrics: MetricsSink = metrics or ConsoleSink()
        self.device = setup.device
        self.precision = setup.precision
        self.deterministic = deterministic
        if deterministic:
            torch.use_deterministic_algorithms(True)

        # The model is always initialised on the CPU from the seed, so the
        # starting weights do not depend on the GPU type.
        torch.manual_seed(setup.seed)
        random.seed(setup.seed)
        np.random.seed(setup.seed % (1 << 32))
        self.model = GPT(self.config.model, self.config.tokenizer.vocab_size)
        self.model.to(self.device.torch_device)
        # torch.compile is optional and changes speed only. Snapshots always
        # come from the plain model, so a run can move between compiled and
        # uncompiled segments. It is not part of the config hash.
        self.compiled = compile_model
        self._forward: Callable[..., Tensor] = (
            torch.compile(self.model) if compile_model else self.model
        )

        self.optimizers = build_optimizers(self.model, self.config, compute_dtype(self.precision))
        self.scaler: GradScaler | None = (
            GradScaler("cuda") if needs_grad_scaler(self.device, self.precision) else None
        )

        context = self.config.model.context_length
        store = setup.store if isinstance(setup, RunSetup) else None
        if stream_factory is None:
            if store is None:
                raise StateError("a setup without a dataset needs a token stream")
            dataset = store

            def stream_factory(cursor: Cursor | None) -> TokenStream:
                return SequenceStream(dataset, context, cursor)

        self._stream_factory: StreamFactory = stream_factory
        self.stream: TokenStream = stream_factory(None)
        self.validation: ValidationSet | None = (
            ValidationSet(store, context, self.config.eval.val_tokens)
            if store is not None and store.count("val")
            else None
        )
        self.step_timer = step_timer

        self.step = 0
        self.tokens_trained = 0
        self.last_train_loss: float | None = None
        self.last_val_loss: float | None = None

    # State

    def snapshot(self) -> Snapshot:
        optimizer_tensors: dict[str, Tensor] = {}
        optimizer_meta: JsonDict = {}
        for name, optimizer in self.optimizers.named().items():
            tensors, meta = pack_optimizer(optimizer)
            optimizer_tensors.update(
                {f"{name}.{key}": _own(value) for key, value in tensors.items()}
            )
            optimizer_meta[name] = meta
        state: JsonDict = {
            "format": SNAPSHOT_FORMAT,
            "step": self.step,
            "tokens_trained": self.tokens_trained,
            "cursor": self.stream.cursor.to_dict(),
            "rng": capture_rng(),
            "config_hash": self.config.canonical_hash(),
            "seed": self.setup.seed,
            "code_commit": self.setup.code.commit,
            "run_precision": self.config.train.precision,
            "segment_precision": self.precision,
            "optimizer": optimizer_meta,
            "grad_scaler": None if self.scaler is None else self.scaler.state_dict(),
            "last_train_loss": self.last_train_loss,
            "last_val_loss": self.last_val_loss,
            "torch_version": torch.__version__,
        }
        weights = {name: _own(value) for name, value in self.model.state_dict().items()}
        return Snapshot(weights=weights, optimizer=optimizer_tensors, state=state)

    def restore(self, snapshot: Snapshot) -> None:
        """Continue from a snapshot of the same run: same config hash and seed."""
        state = snapshot.state
        if state.get("format") != SNAPSHOT_FORMAT:
            raise StateError(f"unsupported snapshot format {state.get('format')!r}")
        if state["config_hash"] != self.config.canonical_hash():
            raise StateError(
                f"the snapshot was made with config hash {state['config_hash']}, "
                f"but this run's config hashes to {self.config.canonical_hash()}"
            )
        if state["seed"] != self.setup.seed:
            raise StateError(
                f"the snapshot belongs to seed {state['seed']}, not seed {self.setup.seed}"
            )

        self.model.load_state_dict(snapshot.weights)
        for name, optimizer in self.optimizers.named().items():
            prefix = f"{name}."
            tensors = {
                key[len(prefix) :]: value
                for key, value in snapshot.optimizer.items()
                if key.startswith(prefix)
            }
            unpack_optimizer(optimizer, tensors, state["optimizer"][name])
        if self.scaler is not None and state["grad_scaler"] is not None:
            self.scaler.load_state_dict(state["grad_scaler"])

        self.stream = self._stream_factory(Cursor.from_dict(state["cursor"]))
        restore_rng(state["rng"])
        self.step = int(state["step"])
        self.tokens_trained = int(state["tokens_trained"])
        self.last_train_loss = state["last_train_loss"]
        self.last_val_loss = state["last_val_loss"]

    # Training

    def _train_step(self) -> tuple[float, float] | None:
        """One optimizer step. Returns (loss, lr multiplier), or None on a non-finite loss."""
        train = self.config.train
        timer = self.step_timer
        started = self._synchronised_time() if timer is not None else 0.0
        multiplier = apply_schedule(self.optimizers, self.step, self.config)
        accumulation = train.accumulation_steps
        loss_sum = torch.zeros((), device=self.device.torch_device)
        for _ in range(accumulation):
            inputs, targets = self.stream.next_batch(train.micro_batch)
            x = torch.from_numpy(inputs).to(self.device.torch_device)
            y = torch.from_numpy(targets).to(self.device.torch_device)
            with autocast(self.device, self.precision):
                loss = self._forward(x, y)
            # Each micro-batch holds the same number of tokens, so the mean of
            # their losses is the loss of the whole batch (FR-TRN-03).
            scaled = loss / accumulation
            if self.scaler is not None:
                scaled = self.scaler.scale(scaled)
            scaled.backward()  # type: ignore[no-untyped-call]
            loss_sum += loss.detach().float()
        mean_loss = float(loss_sum.item()) / accumulation
        passes_done = self._synchronised_time() if timer is not None else 0.0

        if not math.isfinite(mean_loss):
            # Stop before the weights are touched (FR-TRN-08).
            self.optimizers.zero_grad()
            return None

        if self.scaler is not None:
            self.scaler.step(self.optimizers.muon)
            self.scaler.step(self.optimizers.adam)
            self.scaler.update()
        else:
            self.optimizers.muon.step()
            self.optimizers.adam.step()
        self.optimizers.zero_grad()
        if timer is not None:
            timer.record(
                forward_backward=passes_done - started,
                optimizer=self._synchronised_time() - passes_done,
            )

        self.step += 1
        self.tokens_trained += train.batch_size * self.config.model.context_length
        self.last_train_loss = mean_loss
        return mean_loss, multiplier

    def _synchronised_time(self) -> float:
        """The clock, read after the GPU has finished what it was given."""
        if self.device.kind == "cuda":
            torch.cuda.synchronize()
        return self.clock.monotonic()

    def validate(self) -> ValidationResult:
        if self.validation is None:
            raise StateError("the dataset has no validation split")
        batch = self.config.eval.val_batch_size or self.config.train.micro_batch
        return validation_loss(
            self.model,
            self.validation,
            device=self.device,
            precision=self.precision,
            batch_size=batch,
        )

    def _peak_memory(self) -> int | None:
        if self.device.kind != "cuda":
            return None
        return int(torch.cuda.max_memory_allocated())

    def train(
        self,
        budget: SegmentBudget | None = None,
        *,
        checkpoint: CheckpointFn | None = None,
        checkpoint_interval_seconds: float | None = None,
        stop_requested: Callable[[], bool] | None = None,
    ) -> SegmentReport:
        """Train one segment and report why it stopped (FR-TRN-04).

        ``checkpoint`` is called every ``checkpoint_interval_seconds`` and once
        more before returning, except after a non-finite loss, where the last
        good checkpoint is the one to keep (FR-TRN-08).
        """
        budget = budget or SegmentBudget()
        config = self.config
        total_steps = config.train.total_steps
        tokens_per_step = config.train.batch_size * config.model.context_length
        self.model.train()

        start_step = self.step
        started = self.clock.monotonic()
        last_checkpoint_time = started
        last_checkpoint_step: int | None = None
        checkpoints = 0
        log_time, log_step = started, self.step

        def save() -> None:
            nonlocal last_checkpoint_time, last_checkpoint_step, checkpoints
            if checkpoint is not None and last_checkpoint_step != self.step:
                checkpoint(self)
                checkpoints += 1
            last_checkpoint_time = self.clock.monotonic()
            last_checkpoint_step = self.step

        reason: StopReason
        while True:
            now = self.clock.monotonic()
            if self.step >= total_steps:
                reason = "completed"
                break
            if budget.max_steps is not None and self.step - start_step >= budget.max_steps:
                reason = "step_budget"
                break
            if stop_requested is not None and stop_requested():
                reason = "stop_requested"
                break
            if budget.time_seconds is not None and now - started >= budget.time_seconds:
                reason = "time_budget"
                break

            result = self._train_step()
            if result is None:
                reason = "non_finite_loss"
                break
            loss, multiplier = result
            now = self.clock.monotonic()

            if self.step % config.log.log_interval == 0 or self.step == total_steps:
                elapsed = now - log_time
                rate = (self.step - log_step) * tokens_per_step / elapsed if elapsed > 0 else 0.0
                self.metrics.log(
                    {
                        "kind": "train",
                        "step": self.step,
                        "loss": loss,
                        "lr_multiplier": multiplier,
                        "tokens_per_second": rate,
                        "gpu_memory_bytes": self._peak_memory(),
                        "seconds_to_next_checkpoint": (
                            None
                            if checkpoint_interval_seconds is None
                            else checkpoint_interval_seconds - (now - last_checkpoint_time)
                        ),
                        "seconds_left_in_budget": (
                            None
                            if budget.time_seconds is None
                            else budget.time_seconds - (now - started)
                        ),
                    }
                )
                log_time, log_step = now, self.step

            interval = config.eval.val_interval
            due = (interval and self.step % interval == 0) or self.step == total_steps
            if self.validation is not None and due:
                validation = self.validate()
                self.last_val_loss = validation.loss
                self.metrics.log(
                    {
                        "kind": "val",
                        "step": self.step,
                        "val_loss": validation.loss,
                        "val_tokens": validation.tokens,
                    }
                )

            if (
                checkpoint_interval_seconds is not None
                and self.clock.monotonic() - last_checkpoint_time >= checkpoint_interval_seconds
            ):
                save()

        if reason != "non_finite_loss":
            save()

        elapsed = self.clock.monotonic() - started
        tokens = (self.step - start_step) * tokens_per_step
        return SegmentReport(
            start_step=start_step,
            end_step=self.step,
            stop_reason=reason,
            tokens_trained=tokens,
            elapsed_seconds=elapsed,
            tokens_per_second=tokens / elapsed if elapsed > 0 else 0.0,
            last_train_loss=self.last_train_loss,
            last_val_loss=self.last_val_loss,
            peak_memory_bytes=self._peak_memory(),
            checkpoints=checkpoints,
        )
