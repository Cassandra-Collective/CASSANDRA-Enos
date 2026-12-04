"""Evaluating a run in the store: validation loss as a result record (FR-EVL-01).

Evaluation reads a run and writes only result records (FR-EVL-07). It is
handed a read-only view of the store, so it cannot touch the baton, the run
log, LATEST or a checkpoint even by mistake. It never claims the baton: a run
can be evaluated while someone else trains it.

The record's hours, compute units and GPU types come from the run log
(FR-EVL-06), not from anything typed in.
"""

from collections.abc import Callable
from pathlib import Path

from cassandra_enos.clock import Clock, SystemClock
from cassandra_enos.config import Config
from cassandra_enos.device import DeviceInfo
from cassandra_enos.eval.passline import PassLine
from cassandra_enos.eval.record import ResultRecord, build_result_record
from cassandra_enos.metrics import ListSink
from cassandra_enos.provenance import CodeState, ProvenanceError, result_code_differs
from cassandra_enos.relay.acceptance import VAL_LOSS, result_key
from cassandra_enos.relay.accounting import run_usage
from cassandra_enos.relay.checkpoint import load_checkpoint, results_prefix
from cassandra_enos.relay.storage import ReadOnlyStorage, Storage
from cassandra_enos.relay.turn import read_run_info, run_gate
from cassandra_enos.run import prepare_run
from cassandra_enos.trainer import Trainer


class EvalError(RuntimeError):
    """A run could not be evaluated."""


def evaluate_val_loss(
    storage: Storage,
    run: str,
    config: Config,
    *,
    cache_dir: Path,
    scratch: Path,
    clock: Clock | None = None,
    device: DeviceInfo | None = None,
    code: CodeState | None = None,
    allow_dirty: bool = False,
    allow_code_change: bool = False,
    code_differs: Callable[[str, str], bool] | None = None,
    pass_line: PassLine | None = None,
    pass_line_commit: str = "",
    not_tested: tuple[str, ...] = (),
) -> ResultRecord:
    """Validation loss of the run's newest verified checkpoint, as a result record.

    The record is written to ``runs/<run>/results/`` in the store and
    returned. ``config`` must be the run's config: its hash is compared with
    the checkpoint's. With a ``pass_line`` the record says pass or fail, and
    retention then keeps the checkpoint it was measured on (FR-RLY-04).

    The code that evaluates must be the code that trained: the same commit,
    or one that does not differ in the code that affects results
    (``provenance.result_code_differs``). Other code is refused unless ``allow_code_change`` is set,
    and the record then says so in what it did not test.

    Nothing but that one record is written. The model is built from the
    checkpoint and discarded.
    """
    clock = clock or SystemClock()
    view = ReadOnlyStorage(storage, writable_prefix=results_prefix(run))
    if pass_line is not None:
        # A gate's pass line judges only a run that was started for that gate,
        # which is a run that had to pass the gate-run guard (FR-RLY-18).
        info = read_run_info(view, run)
        started_for = "" if info is None else run_gate(info)
        if started_for != pass_line.gate:
            raise EvalError(
                f"the pass line is for gate {pass_line.gate}, and run {run!r} was started for "
                f"gate {started_for or '(none)'}. A gate result comes only from that gate's run."
            )
    loaded = load_checkpoint(view, run, scratch=scratch / run)
    if loaded is None:
        raise EvalError(f"run {run!r} has no checkpoint to evaluate")
    state = loaded.snapshot.state
    if state["config_hash"] != config.canonical_hash():
        raise EvalError(
            f"run {run!r} was trained with config hash {str(state['config_hash'])[:12]}, and "
            f"the config given hashes to {config.canonical_hash()[:12]}"
        )

    setup = prepare_run(
        config,
        seed=int(state["seed"]),
        cache_dir=cache_dir,
        device=device,
        code=code,
        allow_dirty=allow_dirty,
    )
    trained_on = str(state["code_commit"])
    code_changed = False
    if trained_on != setup.code.commit:
        try:
            code_changed = (code_differs or result_code_differs)(trained_on, setup.code.commit)
            why = "the code that affects results differs between them"
        except ProvenanceError as error:
            code_changed = True
            why = f"they could not be compared ({error})"
        if code_changed and not allow_code_change:
            raise EvalError(
                f"the checkpoint was trained on commit {trained_on[:12]}, this checkout is at "
                f"{setup.code.commit[:12]}, and {why}. Refusing to evaluate. Check out "
                f"{trained_on[:12]}, or pass the explicit override, which the record states."
            )

    trainer = Trainer(setup, clock=clock, metrics=ListSink())
    trainer.restore(loaded.snapshot)
    result = trainer.validate()

    usage = run_usage(view, run)
    notes = list(not_tested)
    if loaded.fallback:
        notes.append("The run's newest checkpoint failed verification; this is the one before it")
    if usage.is_lower_bound:
        notes.append(
            f"{usage.lost_segments} segment(s) were lost sessions, so hours and compute units "
            "are lower bounds"
        )
    if setup.dirty_override:
        notes.append("Evaluated with uncommitted code changes")
    if code_changed:
        notes.append(
            f"Evaluated with code that differs from the code it was trained on "
            f"({trained_on[:12]} against {setup.code.commit[:12]})"
        )
    record = build_result_record(
        run=run,
        checkpoint_checksum=loaded.ref.checksum,
        checkpoint_step=loaded.ref.step,
        metric=VAL_LOSS,
        value=result.loss,
        gpu_hours_by_type=usage.gpu_hours_by_type,
        compute_units=usage.compute_units,
        tokens_trained=int(state["tokens_trained"]),
        seeds=(int(state["seed"]),),
        # The commit the checkpoint was trained on, not the one evaluating it.
        code_commit=str(state["code_commit"]),
        config_hash=config.canonical_hash(),
        tokenizer_hash=config.tokenizer.vocab_hash,
        not_tested=tuple(notes),
        created_at=clock.now(),
        val_split_checksum=result.split_checksum,
        val_tokens=result.tokens,
        pass_line=pass_line,
        pass_line_commit=pass_line_commit,
        eval_gpu_type=setup.device.gpu_type,
        eval_precision=setup.precision,
        eval_code_commit=setup.code.commit,
    )
    view.put(result_key(run, VAL_LOSS, loaded.ref.step), record.to_json().encode("utf-8"))
    return record
