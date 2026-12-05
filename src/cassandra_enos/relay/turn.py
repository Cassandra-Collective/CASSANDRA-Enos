"""One relay turn: claim, resume, train, save, release (NFR-12).

``run_turn`` is what ``enos train`` calls. It joins the trainer to the baton,
the checkpoints and the run log, in an order that keeps the run safe whatever
goes wrong:

1. Everything that can refuse without touching the store: the config, the
   data, the device's precision, the memory estimate, uncommitted code
   (``prepare_run``), the gate-run guard (FR-RLY-18), and the resume checks
   against the newest checkpoint (FR-RLY-09).
2. Claim the baton, or take it over when asked to.
3. Load the newest checkpoint that verifies, and check again what was loaded.
4. Train. At each checkpoint: confirm the baton is still held, publish, then
   send the heartbeat (FR-RLY-02, FR-RLY-07).
5. Release. The baton decides where the segment ended and whether the run is
   complete.

After the claim, every way out ends in a release, with one exception: a
session that finds it was taken over stops at once and touches nothing more.
"""

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from cassandra_enos.accounts import validate_account_label
from cassandra_enos.clock import Clock, SystemClock
from cassandra_enos.config import DEFAULT_MEMORY_FACTOR, Config, RelayConfig
from cassandra_enos.device import DeviceInfo
from cassandra_enos.metrics import ConsoleSink, JsonlSink, MetricsSink, TeeSink
from cassandra_enos.provenance import CodeState, repo_root, result_code_differs
from cassandra_enos.relay.acceptance import require_acceptance_for_gate
from cassandra_enos.relay.baton import (
    BatonError,
    BatonLostError,
    Holding,
    Released,
    RunIdentity,
    SegmentEnd,
    SegmentStart,
    TakeoverRefusedError,
    amend_segment,
    claim,
    heartbeat,
    read_baton,
    release,
    require_holder,
    takeover,
)
from cassandra_enos.relay.checkpoint import (
    MANIFEST_FILE,
    CheckpointError,
    PublishConflictError,
    PublishResult,
    checkpoint_key,
    load_checkpoint,
    publish_checkpoint,
    read_latest,
    run_prefix,
    validate_run,
)
from cassandra_enos.relay.resume import (
    CodeComparison,
    ResumeRefusedError,
    check_checkpoint,
    check_non_finite,
    check_torch_version,
)
from cassandra_enos.relay.runlog import (
    ERROR,
    NO_DEVICE,
    NON_FINITE_LOSS,
    PUBLISH_FAILED,
    REFUSED,
    RunLogError,
    SegmentRecord,
    iso_time,
    read_run_log,
)
from cassandra_enos.relay.storage import (
    ObjectNotFoundError,
    Reclaimable,
    Storage,
    StorageChecksumError,
    StorageError,
    VersionConflictError,
    sha256_file,
)
from cassandra_enos.run import RunSetup, prepare_run
from cassandra_enos.state import JsonDict, StateError, bytes_to_json, json_to_bytes
from cassandra_enos.trainer import SegmentBudget, SegmentReport, Snapshot, Trainer

RUN_INFO_FORMAT = 1
# Two saves in a row that the store would not take end the segment.
_FAILED_SAVES_THAT_STOP = 2
_FIRST_RETRY_WAIT_SECONDS = 5.0
_LONGEST_RETRY_WAIT_SECONDS = 60.0

Say = Callable[[str], None]


class TurnError(RuntimeError):
    """A relay turn was asked for in a way that makes no sense."""


@dataclass(frozen=True)
class TurnRequest:
    """What a member asks for when they take a turn."""

    config: Config
    seed: int
    # A label, never an email address.
    account: str
    # Compute units per hour, as Colab shows it. 0 on a CPU.
    burn_rate: float
    # The session time the member expects to have. Training stops
    # ``relay.final_save_minutes`` before it (FR-RLY-14). None: no time budget.
    hours: float | None
    # The run's name. Empty: ``<config>-seed<seed>``.
    run: str = ""
    max_steps: int | None = None
    # Take a held baton over instead of claiming a free one (FR-RLY-08).
    takeover: bool = False
    # The explicit overrides. Each one used is written to the run log.
    allow_dirty: bool = False
    allow_memory_overrun: bool = False
    allow_code_change: bool = False
    allow_torch_change: bool = False
    resume_after_non_finite: bool = False
    compile_model: bool = False


@dataclass(frozen=True)
class TurnResult:
    run: str
    holding: Holding
    # The segment's run-log line.
    record: SegmentRecord
    # False if the line is still waiting in the baton for the run log.
    logged: bool
    # Whether the run reached its last step and is closed.
    complete: bool
    report: SegmentReport
    # Whether the segment resumed from an older checkpoint than the newest.
    fallback: bool
    # Why saves failed during the segment, if any did.
    failed_saves: tuple[str, ...]


def default_run_name(config: Config, seed: int) -> str:
    return f"{config.meta.name or 'run'}-seed{seed}"


def run_info_key(run: str) -> str:
    return f"{run_prefix(run)}/config.json"


def read_run_info(storage: Storage, run: str) -> JsonDict | None:
    """What was recorded when the run started, or None for a run not yet started."""
    try:
        return bytes_to_json(storage.get(run_info_key(run)))
    except ObjectNotFoundError:
        return None


def run_gate(info: JsonDict) -> str:
    """The gate a run was started for. Empty for none."""
    return str(info["config"]["meta"]["gate"])


def _write_run_info(
    storage: Storage, run: str, setup: RunSetup, torch_version: str, now: float
) -> None:
    """Record the run's resolved config and what it started on. Written once."""
    info: JsonDict = {
        "format": RUN_INFO_FORMAT,
        "run": run,
        "config": setup.config.to_dict(),
        "config_hash": setup.config.canonical_hash(),
        "seed": setup.seed,
        "torch_version": torch_version,
        "code_commit": setup.code.commit,
        "created_at": iso_time(now),
    }
    try:
        storage.conditional_put(run_info_key(run), json_to_bytes(info), expected_version=None)
    except VersionConflictError:
        # It is there already: this is not the run's first segment.
        return


def _newest_manifest(storage: Storage, run: str) -> tuple[JsonDict | None, int | None]:
    """The manifest of the newest checkpoint, if it verifies, and that checkpoint's step.

    Read without claiming anything. A manifest that is missing or damaged is
    not an error here: loading falls back, and what is loaded is checked again.
    """
    found = read_latest(storage, run)
    if found is None or not found[0].checkpoints:
        return None, None
    newest = found[0].checkpoints[0]
    try:
        data = storage.get(
            checkpoint_key(run, newest.directory, MANIFEST_FILE), sha256=newest.manifest_sha256
        )
        return bytes_to_json(data), newest.step
    except (ObjectNotFoundError, StorageChecksumError, StateError, ValueError):
        return None, newest.step


def _with_retries[T](action: Callable[[], T], *, relay: RelayConfig, clock: Clock, say: Say) -> T:
    """Run ``action``, trying again while the store fails, for a limited time.

    Only a ``StorageError`` is retried: the store did not do what was asked.
    A session that finds it was taken over is told at once.
    """
    deadline = clock.monotonic() + relay.save_retry_minutes * 60.0
    wait = _FIRST_RETRY_WAIT_SECONDS
    while True:
        try:
            return action()
        except StorageError as error:
            if clock.monotonic() + wait > deadline:
                raise
            say(f"the store failed ({error}); trying again in {wait:.0f} seconds")
            clock.sleep(wait)
            wait = min(wait * 2, _LONGEST_RETRY_WAIT_SECONDS)


class _Saver:
    """The checkpoint hook of one segment, and what it has learned so far."""

    def __init__(
        self,
        storage: Storage,
        holding: Holding,
        relay: RelayConfig,
        *,
        scratch: Path,
        clock: Clock,
        say: Say,
        drop: tuple[str, ...],
        metrics_file: Path,
        stop_requested: Callable[[], bool] | None,
    ) -> None:
        self._storage = storage
        self._holding = holding
        self._relay = relay
        self._scratch = scratch
        self._clock = clock
        self._say = say
        self._drop = drop
        self._metrics_file = metrics_file
        self._stop_requested = stop_requested
        # The step of the newest checkpoint this segment published.
        self.published_step: int | None = None
        # The step of the last save that was tried, whether it worked or not.
        self.attempted_step: int | None = None
        self.failures: list[str] = []
        self._failed_in_a_row = 0

    def should_stop(self) -> bool:
        if self._failed_in_a_row >= _FAILED_SAVES_THAT_STOP:
            return True
        return self._stop_requested is not None and self._stop_requested()

    def _with_retries[T](self, action: Callable[[], T]) -> T:
        return _with_retries(action, relay=self._relay, clock=self._clock, say=self._say)

    def save(self, trainer: Trainer) -> None:
        """Publish the trainer's state as a checkpoint, then send the heartbeat.

        Raises ``BatonLostError`` or ``PublishConflictError`` if the session
        was taken over. A store that fails is not raised: every step here is
        retried, and a failure that outlasts the retries is counted. The
        segment then goes on or stops by ``should_stop``.
        """
        step = trainer.step
        self.attempted_step = step
        try:
            # A session that was taken over must not publish. This is checked
            # first, and the epoch in LATEST guards the publish itself.
            self._with_retries(
                lambda: require_holder(self._storage, self._holding, clock=self._clock)
            )
            snapshot = trainer.snapshot()
            result = self._with_retries(lambda: self._publish(snapshot))
        except StorageError as error:
            self._failed(f"step {step}: {error}")
            self._say(f"the checkpoint at step {step} could not be stored: {error}")
            return
        # The checkpoint is in the store, whatever happens to the heartbeat.
        self.published_step = step
        # A checkpoint found damaged on resume has left LATEST with this save.
        self._drop = ()
        if result.retention_error is not None:
            self._say(f"old checkpoints were not deleted: {result.retention_error}")
        self._say(f"checkpoint at step {step} is in the store")
        try:
            self._with_retries(
                lambda: heartbeat(self._storage, self._holding, step=step, clock=self._clock)
            )
        except StorageError as error:
            # The others cannot see that this session is alive. That counts
            # against it like a failed save, though nothing was lost.
            self._failed(f"heartbeat after step {step}: {error}")
            self._say(f"the heartbeat after step {step} could not be sent: {error}")
            return
        self._failed_in_a_row = 0
        self._upload_metrics()

    def _failed(self, what: str) -> None:
        self._failed_in_a_row += 1
        self.failures.append(what)

    def _publish(self, snapshot: Snapshot) -> PublishResult:
        return publish_checkpoint(
            self._storage,
            self._holding.run,
            snapshot,
            epoch=self._holding.epoch,
            scratch=self._scratch / "out",
            now=self._clock.now(),
            retain=self._relay.retain_checkpoints,
            drop=self._drop,
        )

    def _upload_metrics(self) -> None:
        """Copy the segment's metrics to the store. Losing them loses no training."""
        if not self._metrics_file.is_file():
            return
        key = f"{run_prefix(self._holding.run)}/metrics/segment-e{self._holding.epoch:04d}.jsonl"
        try:
            self._storage.put_file(key, self._metrics_file, sha256=sha256_file(self._metrics_file))
        except StorageError as error:
            self._say(f"the metrics were not stored: {error}")


def _release(
    storage: Storage,
    holding: Holding,
    *,
    tokens_per_second: float,
    reason: str,
    clock: Clock,
    say: Say,
) -> Released | None:
    """Release the baton, and say so plainly if that fails too."""
    try:
        return release(
            storage,
            holding,
            end=SegmentEnd(tokens_per_second=tokens_per_second, stop_reason=reason),
            clock=clock,
        )
    except BatonLostError:
        raise
    except (BatonError, CheckpointError, StorageError, RunLogError) as error:
        say(
            f"the baton of run {holding.run!r} could not be released ({error}). It is still "
            f"held by {holding.account}. Free it with `enos relay release`."
        )
        return None


def run_turn(
    storage: Storage,
    request: TurnRequest,
    *,
    cache_dir: Path,
    scratch: Path,
    clock: Clock | None = None,
    device: DeviceInfo | None = None,
    code: CodeState | None = None,
    metrics: MetricsSink | None = None,
    session: str | None = None,
    stop_requested: Callable[[], bool] | None = None,
    torch_version: str | None = None,
    code_differs: CodeComparison | None = None,
    repository: Path | None = None,
    say: Say = print,
) -> TurnResult:
    """Train one segment of a run and hand the baton back.

    ``cache_dir`` holds tokenised shards and ``scratch`` holds checkpoint
    files while they are written, fetched or uploaded; both are local disk.
    ``clock``, ``device``, ``code``, ``torch_version`` and ``code_differs``
    are read from the machine unless given, which is how the tests run a
    whole relay on a CPU without waiting.

    Raises whatever refused the turn. A refusal before the claim leaves the
    store as it was. ``BatonLostError`` means the session was taken over.
    An error while training is raised again after the baton was released.
    """
    clock = clock or SystemClock()
    config = request.config
    run = validate_run(request.run or default_run_name(config, request.seed))
    validate_account_label(request.account)
    if request.burn_rate < 0:
        raise TurnError("the burn rate must not be negative")
    if request.hours is not None and request.hours <= 0:
        raise TurnError("the time budget must be a positive number of hours")
    repository = repository or repo_root()
    differs: CodeComparison = code_differs or (
        lambda old, new: result_code_differs(old, new, root=repository)
    )
    torch_now = torch_version or torch.__version__
    started = clock.monotonic()
    # Two runs in one runtime must never share a file, such as the metrics
    # of two first segments.
    scratch = scratch / run

    # 1. Everything that can refuse without touching the store.
    setup = prepare_run(
        config,
        seed=request.seed,
        cache_dir=cache_dir,
        device=device,
        code=code,
        allow_dirty=request.allow_dirty,
        allow_memory_overrun=request.allow_memory_overrun,
    )
    if setup.device.kind == "cuda" and request.burn_rate <= 0:
        raise TurnError(
            "a segment on a GPU needs its burn rate: the compute units per hour Colab shows "
            "for this runtime. Only a CPU segment may give 0."
        )
    identity = RunIdentity(
        config_hash=config.canonical_hash(),
        seed=request.seed,
        total_steps=config.train.total_steps,
    )
    info = read_run_info(storage, run)
    first_segment = read_baton(storage, run) is None
    if first_segment or request.compile_model:
        # The run's first segment is where a gate run starts, and it needs the
        # acceptance record. So does every later segment that is to train with
        # torch.compile: a run may mix compiled and plain segments, so the
        # first segment's check says nothing about this one (FR-RLY-18). Both
        # come before the claim, so a refusal changes nothing in the store.
        require_acceptance_for_gate(
            config,
            setup.code,
            root=repository,
            code_differs=differs,
            compiled=request.compile_model,
        )
    if not first_segment and info is not None and run_gate(info) != config.meta.gate:
        # The gate is not in the config hash. Without this, a run could start
        # with no gate, pass no guard, and be given a gate afterwards.
        raise ResumeRefusedError(
            f"run {run!r} was started for gate {run_gate(info) or '(none)'}, and this "
            f"session's config names gate {config.meta.gate or '(none)'}. A run keeps the "
            "gate it started with. Refusing to train."
        )

    overrides: list[str] = []
    if setup.dirty_override:
        overrides.append("uncommitted_code")
    if setup.memory_override:
        overrides.append("memory")
    if config.train.memory_factor != DEFAULT_MEMORY_FACTOR:
        # A smaller margin lets through what the default would refuse, so it
        # is recorded as an override is (FR-MOD-09).
        overrides.append(f"memory_factor={config.train.memory_factor:g}")
    overrides += check_torch_version(
        None if info is None else str(info.get("torch_version")),
        torch_now,
        allow=request.allow_torch_change,
    )
    manifest, newest_step = _newest_manifest(storage, run)
    code_overrides: tuple[str, ...] = ()
    if manifest is not None:
        code_overrides = check_checkpoint(
            manifest,
            identity=identity,
            code=setup.code,
            code_differs=differs,
            allow_code_change=request.allow_code_change,
        )
    overrides += check_non_finite(
        read_run_log(storage, run), newest_step, allow=request.resume_after_non_finite
    )

    # 2. The baton.
    take = takeover if request.takeover else claim
    holding = take(
        storage,
        run,
        start=SegmentStart(
            account=request.account,
            gpu_type=setup.device.gpu_type,
            precision=setup.precision,
            burn_rate=request.burn_rate,
            tokens_per_step=config.train.batch_size * config.model.context_length,
            gate=config.meta.gate,
            code_commit=setup.code.commit,
            torch_version=torch_now,
            overrides=(*overrides, *code_overrides),
            compiled=request.compile_model,
        ),
        session=session or uuid.uuid4().hex,
        identity=identity,
        stale_after_seconds=config.relay.stale_after_seconds,
        confirm_seconds=config.relay.claim_confirm_seconds,
        clock=clock,
    )
    say(f"{request.account} holds the baton of run {run!r}, epoch {holding.epoch}")

    # 3. Resume. From here on, every way out releases the baton.
    metrics_file = scratch / "metrics" / f"segment-e{holding.epoch:04d}.jsonl"
    try:
        _write_run_info(storage, run, setup, torch_now, clock.now())
        loaded = load_checkpoint(storage, run, scratch=scratch / "in")
        drop: tuple[str, ...] = ()
        if loaded is not None:
            checked = check_checkpoint(
                loaded.manifest,
                identity=identity,
                code=setup.code,
                code_differs=differs,
                allow_code_change=request.allow_code_change,
            )
            if loaded.fallback or checked != code_overrides:
                for rejected in loaded.rejected:
                    say(f"checkpoint {rejected.ref.directory} failed: {rejected.reason}")
                amend_segment(
                    storage,
                    holding,
                    clock=clock,
                    start_step=loaded.ref.step,
                    fallback=loaded.fallback,
                    overrides=(*overrides, *checked),
                )
                drop = tuple(rejected.ref.checksum for rejected in loaded.rejected)
        trainer = Trainer(
            setup,
            clock=clock,
            metrics=TeeSink(metrics or ConsoleSink(), JsonlSink(metrics_file)),
            compile_model=request.compile_model,
        )
        if loaded is not None:
            trainer.restore(loaded.snapshot)
            say(f"resumed from the checkpoint at step {loaded.ref.step}")
        # Training starts only for the session that holds the baton (FR-RLY-05).
        _with_retries(
            lambda: require_holder(storage, holding, clock=clock),
            relay=config.relay,
            clock=clock,
            say=say,
        )
    except BatonLostError:
        raise
    except (ResumeRefusedError, CheckpointError, StateError):
        _release(storage, holding, tokens_per_second=0.0, reason=REFUSED, clock=clock, say=say)
        raise
    except Exception:
        _release(storage, holding, tokens_per_second=0.0, reason=ERROR, clock=clock, say=say)
        raise

    # 4. Train.
    saver = _Saver(
        storage,
        holding,
        config.relay,
        scratch=scratch,
        clock=clock,
        say=say,
        drop=drop,
        metrics_file=metrics_file,
        stop_requested=stop_requested,
    )
    time_budget = None
    if request.hours is not None:
        spent = clock.monotonic() - started
        time_budget = max(
            0.0, request.hours * 3600.0 - config.relay.final_save_minutes * 60.0 - spent
        )
    try:
        report = trainer.train(
            SegmentBudget(max_steps=request.max_steps, time_seconds=time_budget),
            checkpoint=saver.save,
            checkpoint_interval_seconds=config.relay.checkpoint_interval_seconds,
            stop_requested=saver.should_stop,
        )
        if (
            report.stop_reason != NON_FINITE_LOSS
            and saver.published_step != trainer.step
            and saver.attempted_step != trainer.step
        ):
            # The trainer counts a step as saved once the hook returns, even
            # if the store refused it. The last state gets its own attempt.
            saver.save(trainer)
    except (BatonLostError, PublishConflictError) as lost:
        say(f"this session was taken over and has stopped: {lost}")
        if isinstance(lost, BatonLostError):
            raise
        raise BatonLostError(str(lost)) from lost
    except Exception:
        _release(storage, holding, tokens_per_second=0.0, reason=ERROR, clock=clock, say=say)
        raise

    # 5. Release.
    reason: str = report.stop_reason
    if reason != NON_FINITE_LOSS and saver.published_step != trainer.step:
        reason = PUBLISH_FAILED
    released = _release(
        storage,
        holding,
        tokens_per_second=report.tokens_per_second,
        reason=reason,
        clock=clock,
        say=say,
    )
    if released is None:
        raise TurnError(
            f"the segment ended ({reason}) but the baton of run {run!r} is still held by "
            f"{request.account}"
        )
    if config.relay.compact_after_turn:
        compact_store(storage, say=say)
    return TurnResult(
        run=run,
        holding=holding,
        record=released.record,
        logged=released.logged,
        complete=released.complete,
        report=report,
        fallback=loaded is not None and loaded.fallback,
        failed_saves=tuple(saver.failures),
    )


def compact_store(storage: Storage, *, say: Say) -> bool:
    """Reclaim the space deleted checkpoints still hold, where the store needs it.

    Returns whether the space was reclaimed. A store that frees space on
    delete, as a local folder does, is left alone. A failure is reported and
    not raised: the turn is over and the baton is free, and the next turn
    tries again. Measuring the store is only for the message, so a
    measurement that fails does not stop the reclaiming.
    """
    if not isinstance(storage, Reclaimable):
        return False
    try:
        held = f"{storage.stored_bytes() / 2**30:.1f} GiB"
    except StorageError as error:
        held = f"an unknown amount ({error})"
    try:
        storage.compact()
    except StorageError as error:
        say(f"the store's old checkpoints were not reclaimed: {error}")
        return False
    say(
        f"the store held {held} before its history was squashed; "
        "the Hub can take up to 36 hours to show the space as free"
    )
    return True


def free_baton(
    storage: Storage,
    run: str,
    *,
    account: str,
    own_only: bool,
    clock: Clock,
    code_commit: str,
    torch_version: str,
    session: str | None = None,
    confirm_seconds: float | None = None,
) -> Released:
    """Take a held baton over and release it at once, without training.

    This is ``enos relay release`` (``own_only``: only the caller's own
    baton, at any time) and ``enos relay takeover`` (also another member's,
    once it is stale). The dead session's run-log line is written, the epoch
    rises, and the baton is left free for whoever trains next. The takeover
    itself is recorded as an empty line of the member who did it (FR-RLY-08).
    """
    found = read_baton(storage, run)
    if found is None:
        raise TakeoverRefusedError(f"run {run!r} has no baton")
    baton = found[0]
    if baton.segment is None:
        raise TakeoverRefusedError(
            f"the baton of run {run!r} is not held; there is nothing to free"
        )
    if own_only and baton.segment.account != account:
        raise TakeoverRefusedError(
            f"the baton of run {run!r} is held by {baton.segment.account}, not by {account}. "
            "Another member's baton can only be taken over, once it is stale."
        )
    holding = takeover(
        storage,
        run,
        start=SegmentStart(
            account=account,
            gpu_type=NO_DEVICE,
            precision=NO_DEVICE,
            burn_rate=0.0,
            tokens_per_step=baton.segment.tokens_per_step,
            gate=baton.segment.gate,
            code_commit=code_commit,
            torch_version=torch_version,
        ),
        session=session or uuid.uuid4().hex,
        identity=baton.identity,
        stale_after_seconds=baton.segment.stale_after_seconds,
        confirm_seconds=(
            RelayConfig().claim_confirm_seconds if confirm_seconds is None else confirm_seconds
        ),
        clock=clock,
    )
    return release(
        storage,
        holding,
        end=SegmentEnd(tokens_per_second=0.0, stop_reason="stop_requested"),
        clock=clock,
    )
