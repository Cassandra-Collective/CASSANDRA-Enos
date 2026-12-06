"""The trial of deterministic mode: what one child process does.

The owner decided on 6 December 2026 to try PyTorch's deterministic mode
before the relay acceptance test is rebuilt on exact checks. The question is
whether a run on a GPU can repeat bit for bit: twice on one machine, after a
resume in a new process, and on another machine in another session.

``plan.repeat_tasks`` says what a session runs; ``harness`` runs it and
compares the results. This module does one task. Like every probe task it
runs in a process of its own, so PyTorch's switch, which belongs to the whole
process, is set once and for nothing else.

Each run is the named config's own: its model, its optimizers, its dataset,
read through the data path every run uses. What a task returns for a point of
a run is exact: the losses as hexadecimal floats, and ``Snapshot.digest``,
which is the same only if the whole training state is the same bit for bit.

An operation that has no deterministic form is a finding, not a failure of
the task: PyTorch raises an error that names it, and the task returns the
status ``not_deterministic`` with that message.
"""

import contextlib
import hashlib
import json
import os
import shutil
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from cassandra_enos.config import Config
from cassandra_enos.metrics import ListSink
from cassandra_enos.probe.plan import REPEAT_LOCAL_STORE, JsonDict
from cassandra_enos.relay.checkpoint import load_checkpoint, publish_checkpoint, run_prefix
from cassandra_enos.relay.local import LocalFolderStorage
from cassandra_enos.relay.storage import Batched, Reclaimable, Storage
from cassandra_enos.relay.stores import open_named_store
from cassandra_enos.run import RunSetup, prepare_run
from cassandra_enos.trainer import SegmentBudget, Trainer

if TYPE_CHECKING:
    from cassandra_enos.probe.worker import Context

# The acceptance test's base seed.
SEED = 0
# The run under which the trial keeps its checkpoint in the scratch folder.
LOCAL_RUN = "repeat-trial"
_LOCAL_STORE = REPEAT_LOCAL_STORE


def _local_store(scratch: Path) -> LocalFolderStorage:
    return LocalFolderStorage(scratch / _LOCAL_STORE)


@contextlib.contextmanager
def _mode(deterministic: bool, *, warn_only: bool = False) -> Iterator[None]:
    """PyTorch's switch as this task wants it, and as it was again afterwards.

    A child process ends with its task, so putting the switch back matters
    only where a task is run in a process that goes on: the tests.
    """
    before = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(before[0], warn_only=before[1])


def _refusal(error: RuntimeError) -> JsonDict | None:
    """PyTorch's refusal of an operation in deterministic mode, as a result."""
    text = str(error)
    if "deterministic" not in text.lower():
        return None
    if "CUBLAS_WORKSPACE_CONFIG" in text:
        # The variable the harness sets is missing or wrong: a fault of the
        # setup, to be put right and tried again, and no finding about the model.
        return None
    return {"status": "not_deterministic", "message": text[:2000]}


def _config(task: JsonDict) -> Config:
    # Every step's loss is recorded. The interval is not part of the config's
    # hash, so the run is still the named config's.
    return Config.named(task["config"]).with_overrides(
        {"log.log_interval": 1, **task.get("overrides", {})}
    )


def _trainer(
    task: JsonDict, context: "Context", scratch: Path, *, deterministic: bool
) -> tuple[Trainer, ListSink]:
    setup: RunSetup = prepare_run(
        _config(task),
        seed=SEED,
        cache_dir=scratch / "cache",
        device=context.device,
        code=context.code,
        allow_dirty=bool(task.get("allow_dirty")),
        # Recorded in the result. A smoke run's card may hold less than the estimate asks.
        allow_memory_overrun=True,
        keep_shards=True,
    )
    sink = ListSink()
    trainer = Trainer(setup, clock=context.clock, metrics=sink, deterministic=deterministic)
    return trainer, sink


def _losses_hex(sink: ListSink) -> list[str]:
    return [float(record["loss"]).hex() for record in sink.of_kind("train")]


def _forward_loss(trainer: Trainer) -> float:
    """The loss on the config's validation tokens: forward only, nothing updated."""
    return float(trainer.validate().loss)


def _field_digest(value: object) -> str:
    text = json.dumps(value, sort_keys=True, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def state_fields(state: JsonDict) -> dict[str, str]:
    """A short digest of each field of a snapshot's ``state``.

    The digest of the whole says only that two states differ. These say
    where: the step, the data cursor, one of the random-number
    generators, an optimizer's values, the commit. A field that holds
    fields is taken apart one level.
    """
    fields: dict[str, str] = {}
    for name, value in state.items():
        if isinstance(value, dict) and value:
            for inner, part in value.items():
                fields[f"{name}.{inner}"] = _field_digest(part)
        else:
            fields[name] = _field_digest(value)
    return fields


def _point(trainer: Trainer) -> JsonDict:
    """The whole training state at this step, as digests, and its forward loss."""
    loss = _forward_loss(trainer)
    snapshot = trainer.snapshot()
    return {
        "step": trainer.step,
        "digest": snapshot.digest(),
        "state_fields": state_fields(snapshot.state),
        "forward_loss": loss,
        "forward_loss_hex": loss.hex(),
    }


def _base(task: JsonDict, trainer: Trainer) -> JsonDict:
    return {
        "process_id": os.getpid(),
        "segment_precision": trainer.precision,
        "estimate_exceeded_card": trainer.setup.memory_override,
        "code_dirty": trainer.setup.dirty_override,
        "config_hash": trainer.config.canonical_hash(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def repeat_list(task: JsonDict, context: "Context", scratch: Path) -> JsonDict:
    """A few steps with warnings in place of errors: what has no deterministic form.

    One run lists every such operation, where the strict mode would stop at
    the first. It says which operations PyTorch cannot make deterministic on
    this card, and nothing about whether the others repeat.
    """
    with _mode(True, warn_only=True), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # The switch is on already, as warnings; the trainer leaves it alone.
        trainer, _ = _trainer(task, context, scratch, deterministic=False)
        report = trainer.train(SegmentBudget(max_steps=task["steps"]))
        _forward_loss(trainer)
    messages = sorted(
        {str(item.message) for item in caught if "deterministic" in str(item.message).lower()}
    )
    return {
        "status": "ok",
        **_base(task, trainer),
        "steps_trained": report.end_step,
        "not_deterministic": [message[:1000] for message in messages],
        "other_warnings": len(caught)
        - sum("deterministic" in str(i.message).lower() for i in caught),
    }


def repeat_run(task: JsonDict, context: "Context", scratch: Path) -> JsonDict:
    """One run from the seed, or its second half from the saved checkpoint.

    From the seed: ``save_at`` steps, the state there, then the rest and the
    state at the end. With ``save`` the state at ``save_at`` also goes to the
    scratch folder as a checkpoint, through the real checkpoint code.

    Resumed: the checkpoint is loaded in this new process, the state the
    trainer rebuilt from it is hashed, and the rest of the steps are trained.
    """
    deterministic = bool(task["deterministic"])
    steps, save_at = int(task["steps"]), int(task["save_at"])
    result: JsonDict = {"deterministic": deterministic, "resumed": bool(task["resume"])}
    with _mode(deterministic):
        try:
            trainer, sink = _trainer(task, context, scratch, deterministic=deterministic)
            result.update(_base(task, trainer))
            trained_seconds = 0.0
            tokens = 0

            def train(count: int) -> None:
                nonlocal trained_seconds, tokens
                before = context.synchronised()
                report = trainer.train(SegmentBudget(max_steps=count))
                trained_seconds += context.synchronised() - before
                tokens += report.tokens_trained

            if task["resume"]:
                loaded = load_checkpoint(
                    _local_store(scratch), LOCAL_RUN, scratch=scratch / "repeat-scratch"
                )
                if loaded is None:
                    raise RuntimeError("the trial's checkpoint is not in the scratch folder")
                result["loaded_digest"] = loaded.snapshot.digest()
                result["fell_back"] = loaded.fallback
                trainer.restore(loaded.snapshot)
                del loaded
            else:
                train(save_at)
            # At the save point: after ``save_at`` steps, or straight after the load.
            result["middle"] = _point(trainer)
            missing = not (scratch / _LOCAL_STORE).is_dir()
            if task["save"] or (task.get("save_if_missing") and missing):
                shutil.rmtree(scratch / _LOCAL_STORE, ignore_errors=True)
                before = context.synchronised()
                published = publish_checkpoint(
                    _local_store(scratch),
                    LOCAL_RUN,
                    trainer.snapshot(),
                    epoch=1,
                    scratch=scratch / "repeat-scratch",
                    now=context.clock.now(),
                )
                result["save_seconds"] = context.synchronised() - before
                result["checkpoint_checksum"] = published.ref.checksum
            train(steps - save_at)
            result["end"] = _point(trainer)
        except RuntimeError as error:
            refusal = _refusal(error)
            if refusal is None:
                raise
            result.update(refusal)
            return result
    result.update(
        {
            "status": "ok",
            # The first step these losses belong to, counted from 1.
            "first_step": (save_at if task["resume"] else 0) + 1,
            "losses_hex": _losses_hex(sink),
            "train_seconds": trained_seconds,
            "tokens_per_second": tokens / trained_seconds if trained_seconds > 0 else None,
            "peak_allocated_bytes": context.memory(trainer.device)["peak_allocated"],
        }
    )
    return result


def repeat_forward(task: JsonDict, context: "Context", scratch: Path) -> JsonDict:
    """The saved checkpoint, loaded, and its forward loss, computed twice."""
    deterministic = bool(task["deterministic"])
    result: JsonDict = {"deterministic": deterministic}
    with _mode(deterministic):
        try:
            trainer, _ = _trainer(task, context, scratch, deterministic=deterministic)
            result.update(_base(task, trainer))
            loaded = load_checkpoint(
                _local_store(scratch), LOCAL_RUN, scratch=scratch / "repeat-scratch"
            )
            if loaded is None:
                raise RuntimeError("the trial's checkpoint is not in the scratch folder")
            trainer.restore(loaded.snapshot)
            del loaded
            first = _forward_loss(trainer)
            second = _forward_loss(trainer)
            digest = trainer.snapshot().digest()
        except RuntimeError as error:
            refusal = _refusal(error)
            if refusal is None:
                raise
            result.update(refusal)
            return result
    result.update(
        {
            "status": "ok",
            "step": trainer.step,
            "digest": digest,
            "forward_loss": first,
            "forward_loss_hex": first.hex(),
            "forward_loss_again_hex": second.hex(),
            "repeats_in_this_process": first.hex() == second.hex(),
        }
    )
    return result


def _clear(storage: Storage, run: str) -> int:
    """Remove every object of ``run``. The run is the trial's own."""
    keys = storage.list_keys(run_prefix(run))
    if not keys:
        return 0
    if isinstance(storage, Batched):
        storage.delete_many(keys)
    else:
        for key in keys:
            storage.delete(key)
    return len(keys)


def repeat_store(task: JsonDict, context: "Context", scratch: Path) -> JsonDict:
    """The trial's checkpoint to the store, back from it, or out of it.

    It travels through the real checkpoint code, as a relay's would. What
    must agree across the two sessions is the state's digest, not a file's
    checksum: a manifest holds the time it was written.
    """
    action, run = task["action"], task["run"]
    store = open_named_store(task["store"])
    before = context.clock.monotonic()
    result: JsonDict = {"action": action, "run": run}
    if action == "upload":
        loaded = load_checkpoint(
            _local_store(scratch), LOCAL_RUN, scratch=scratch / "repeat-scratch"
        )
        if loaded is None:
            raise RuntimeError("the trial's checkpoint is not in the scratch folder")
        # Whatever an earlier try left under the trial's run goes first.
        result["removed_first"] = _clear(store, run)
        published = publish_checkpoint(
            store,
            run,
            loaded.snapshot,
            epoch=1,
            scratch=scratch / "repeat-transfer",
            now=context.clock.now(),
        )
        result.update(
            {
                "digest": loaded.snapshot.digest(),
                "step": int(loaded.snapshot.state["step"]),
                "checkpoint_checksum": published.ref.checksum,
                "objects": len(store.list_keys(run_prefix(run))),
            }
        )
    elif action == "download":
        loaded = load_checkpoint(store, run, scratch=scratch / "repeat-transfer")
        if loaded is None:
            raise RuntimeError(
                f"the store holds no checkpoint under {run_prefix(run)}: part 1 puts it there"
            )
        shutil.rmtree(scratch / _LOCAL_STORE, ignore_errors=True)
        publish_checkpoint(
            _local_store(scratch),
            LOCAL_RUN,
            loaded.snapshot,
            epoch=1,
            scratch=scratch / "repeat-scratch",
            now=context.clock.now(),
        )
        result.update(
            {
                "digest": loaded.snapshot.digest(),
                "step": int(loaded.snapshot.state["step"]),
                "checkpoint_checksum": loaded.ref.checksum,
                "fell_back": loaded.fallback,
            }
        )
    elif action == "remove":
        result["removed"] = _clear(store, run)
        result["compacted"] = False
        if isinstance(store, Reclaimable):
            result["stored_bytes_before"] = store.stored_bytes()
            store.compact()
            result["compacted"] = True
            result["stored_bytes_after"] = store.stored_bytes()
    else:
        raise ValueError(f"unknown store action {action!r}")
    result["status"] = "ok"
    result["seconds"] = context.clock.monotonic() - before
    return result
