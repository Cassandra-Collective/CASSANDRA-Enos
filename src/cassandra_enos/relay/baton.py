"""The baton: which one session may train a run right now (FR-RLY-05 to 08, FR-RLY-15).

``runs/<run>/baton.json`` is free, held or complete. Only its holder trains.
It changes only through the functions here, each of which is a conditional
put on the version it read, so two sessions can never both believe a change
of theirs went through on a store whose conditional put is atomic.

    free -- claim --> held -- release --> free
                       |                   (or complete, at the run's last step)
                       +-- takeover --> held by the taker

A session that dies leaves the baton held. Nothing here hands it over by
itself. It changes hands only when a member calls ``takeover``, which is
allowed once the heartbeat has aged out, or at once for the holder's own
label from a new session (FR-RLY-08).

The epoch rises with every claim and takeover. Each of them then raises the
epoch in LATEST (``checkpoint.fence``), after which no earlier session can
publish a checkpoint.

Run-log lines travel through the baton. A release puts the finished line into
``closed`` in the same conditional put that frees the baton, so only a
session that still holds the baton can close its segment. A takeover moves
the dead session's open segment into ``lost``. ``settle`` writes both kinds
to the run log and then clears them. Adding a line twice is harmless, so a
member can die between any two of these steps and the next one finishes the
job.
"""

import dataclasses
import json
from dataclasses import dataclass
from typing import Any

from cassandra_enos.accounts import validate_account_label
from cassandra_enos.clock import Clock
from cassandra_enos.relay.checkpoint import (
    CheckpointError,
    Latest,
    fence,
    read_latest,
    run_prefix,
)
from cassandra_enos.relay.runlog import (
    SESSION_LOST,
    RunLogError,
    SegmentRecord,
    append_segments,
    build_segment_record,
    iso_time,
)
from cassandra_enos.relay.storage import Storage, StorageError, VersionConflictError
from cassandra_enos.state import JsonDict, json_to_bytes

BATON_FORMAT = 1
FREE, HELD, COMPLETE = "free", "held", "complete"
_TRIES = 5


class BatonError(RuntimeError):
    """The baton could not be read or changed."""


class BatonHeldError(BatonError):
    """The baton is held by another session, so it cannot be claimed."""


class ClaimLostError(BatonError):
    """A claim was written, but reading it back showed another session holds the baton."""


class BatonLostError(BatonError):
    """This session no longer holds the baton and must stop."""


class TakeoverRefusedError(BatonError):
    """The baton may not be taken over now."""


class RunCompleteError(BatonError):
    """The run reached its last step. Its baton is closed (FR-RLY-15)."""


class RunMismatchError(BatonError):
    """The run was started with another config, seed or schedule length."""


@dataclass(frozen=True)
class RunIdentity:
    """What makes a run this run. Fixed by its first claim."""

    config_hash: str
    seed: int
    total_steps: int


@dataclass(frozen=True)
class SegmentStart:
    """What a session states about itself when it asks for the baton."""

    account: str
    gpu_type: str
    precision: str
    # Compute units per hour, as the member read it from Colab.
    burn_rate: float
    tokens_per_step: int
    gate: str
    code_commit: str
    torch_version: str
    # The explicit overrides the segment starts with (FR-TRN-06, FR-MOD-09).
    overrides: tuple[str, ...] = ()
    # Whether the session was asked to train with torch.compile.
    compiled: bool = False


@dataclass(frozen=True)
class SegmentEnd:
    """What the trainer reports when a segment ends.

    Not the step it ended at. A segment ends, for the run log and for the
    run, at its last published checkpoint, which the store knows.
    """

    tokens_per_second: float
    stop_reason: str


@dataclass(frozen=True)
class OpenSegment:
    """A segment that is running: all a run-log line needs if its session dies."""

    epoch: int
    session: str
    account: str
    gpu_type: str
    precision: str
    burn_rate: float
    tokens_per_step: int
    gate: str
    code_commit: str
    torch_version: str
    overrides: tuple[str, ...]
    takeover: bool
    fallback: bool
    # When the baton was claimed.
    started_at: float
    # The step training resumes from. None until the claim has read LATEST.
    start_step: int | None
    # Refreshed with every checkpoint (FR-RLY-07).
    heartbeat_at: float
    last_checkpoint_step: int | None
    # How old the heartbeat may get before the baton is stale.
    stale_after_seconds: float
    # Whether the session was asked to train with torch.compile. It is
    # kept here so that the line of a session that died still says so.
    compiled: bool = False

    def to_dict(self) -> JsonDict:
        data = dataclasses.asdict(self)
        data["overrides"] = list(self.overrides)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OpenSegment":
        return cls(**{**data, "overrides": tuple(data["overrides"])})


@dataclass(frozen=True)
class Baton:
    run: str
    state: str
    # Rises with every claim and takeover.
    epoch: int
    identity: RunIdentity
    # The holder's segment while the baton is held.
    segment: OpenSegment | None = None
    # Segments whose session died, waiting for their run-log line.
    lost: tuple[OpenSegment, ...] = ()
    # Finished run-log lines not yet confirmed in the run log.
    closed: tuple[JsonDict, ...] = ()
    completed_at: float | None = None

    @property
    def holder(self) -> str | None:
        return None if self.segment is None else self.segment.account

    @property
    def session(self) -> str | None:
        return None if self.segment is None else self.segment.session

    @property
    def claimed_at(self) -> float | None:
        return None if self.segment is None else self.segment.started_at

    @property
    def heartbeat_at(self) -> float | None:
        return None if self.segment is None else self.segment.heartbeat_at

    @property
    def last_checkpoint_step(self) -> int | None:
        return None if self.segment is None else self.segment.last_checkpoint_step

    def is_stale(self, now: float) -> bool:
        """Whether the holder's heartbeat has aged out (FR-RLY-07)."""
        return (
            self.segment is not None
            and now - self.segment.heartbeat_at > self.segment.stale_after_seconds
        )

    def to_bytes(self) -> bytes:
        return json_to_bytes(
            {
                "format": BATON_FORMAT,
                "run": self.run,
                "state": self.state,
                "epoch": self.epoch,
                "config_hash": self.identity.config_hash,
                "seed": self.identity.seed,
                "total_steps": self.identity.total_steps,
                "segment": None if self.segment is None else self.segment.to_dict(),
                "lost": [segment.to_dict() for segment in self.lost],
                "closed": list(self.closed),
                "completed_at": self.completed_at,
            }
        )

    @classmethod
    def from_bytes(cls, data: bytes, run: str) -> "Baton":
        try:
            value = json.loads(data.decode("utf-8"))
            if value["format"] != BATON_FORMAT:
                raise BatonError(f"the baton of {run!r} has unsupported format {value['format']!r}")
            if value["run"] != run:
                raise BatonError(f"the baton of {run!r} belongs to run {value['run']!r}")
            if value["state"] not in (FREE, HELD, COMPLETE):
                raise BatonError(f"the baton of {run!r} has unknown state {value['state']!r}")
            segment = value["segment"]
            if (value["state"] == HELD) != (segment is not None):
                raise BatonError(f"the baton of {run!r} is held exactly when it has a segment")
            return cls(
                run=run,
                state=value["state"],
                epoch=int(value["epoch"]),
                identity=RunIdentity(
                    config_hash=str(value["config_hash"]),
                    seed=int(value["seed"]),
                    total_steps=int(value["total_steps"]),
                ),
                segment=None if segment is None else OpenSegment.from_dict(segment),
                lost=tuple(OpenSegment.from_dict(item) for item in value["lost"]),
                closed=tuple(value["closed"]),
                completed_at=value["completed_at"],
            )
        except (ValueError, KeyError, TypeError) as error:
            raise BatonError(f"the baton of {run!r} cannot be read: {error}") from error


@dataclass(frozen=True)
class Holding:
    """Proof that a session claimed the baton. Needed for everything a holder does."""

    run: str
    account: str
    session: str
    epoch: int
    # The step of the newest checkpoint when the baton was taken: where
    # training resumes, unless that checkpoint fails verification.
    start_step: int
    takeover: bool


@dataclass(frozen=True)
class Released:
    record: SegmentRecord
    # False if the line is still waiting in the baton: the run log could not
    # be written. The next claim, or ``settle``, writes it.
    logged: bool
    complete: bool


def baton_key(run: str) -> str:
    return f"{run_prefix(run)}/baton.json"


def read_baton(storage: Storage, run: str) -> tuple[Baton, str] | None:
    """The baton and the version it was read at, or None for a run nobody has claimed."""
    found = storage.get_versioned(baton_key(run))
    if found is None:
        return None
    return Baton.from_bytes(found.data, run), found.version


def describe(baton: Baton, now: float) -> str:
    """The baton's state in one sentence, for refusals and for status."""
    if baton.state == COMPLETE:
        return f"run {baton.run!r} is complete"
    if baton.segment is None:
        return f"the baton of run {baton.run!r} is free"
    segment = baton.segment
    age = (now - segment.heartbeat_at) / 60.0
    if baton.is_stale(now):
        tail = "It is stale: a member may take it over."
    else:
        left = (segment.stale_after_seconds - (now - segment.heartbeat_at)) / 60.0
        tail = f"It turns stale in {left:.0f} minutes if no heartbeat arrives."
    return (
        f"the baton of run {baton.run!r} is held by {segment.account} since "
        f"{iso_time(segment.started_at)}, epoch {baton.epoch}, last heartbeat "
        f"{age:.0f} minutes ago. {tail}"
    )


def _require_identity(baton: Baton, identity: RunIdentity) -> None:
    if baton.identity != identity:
        raise RunMismatchError(
            f"run {baton.run!r} was started with config hash {baton.identity.config_hash[:12]}, "
            f"seed {baton.identity.seed} and {baton.identity.total_steps} steps. This session "
            f"brings config hash {identity.config_hash[:12]}, seed {identity.seed} and "
            f"{identity.total_steps} steps. It is another run and needs another name."
        )


def _take(
    storage: Storage,
    run: str,
    *,
    as_takeover: bool,
    start: SegmentStart,
    session: str,
    identity: RunIdentity,
    stale_after_seconds: float,
    confirm_seconds: float,
    clock: Clock,
) -> Holding:
    validate_account_label(start.account)
    if not session:
        raise BatonError("a session needs an id")

    for _ in range(_TRIES):
        found = read_baton(storage, run)
        now = clock.now()
        epoch = 1 if found is None else found[0].epoch + 1
        segment = OpenSegment(
            epoch=epoch,
            session=session,
            account=start.account,
            gpu_type=start.gpu_type,
            precision=start.precision,
            burn_rate=start.burn_rate,
            tokens_per_step=start.tokens_per_step,
            gate=start.gate,
            code_commit=start.code_commit,
            torch_version=start.torch_version,
            overrides=tuple(start.overrides),
            compiled=start.compiled,
            takeover=as_takeover,
            fallback=False,
            started_at=now,
            start_step=None,
            heartbeat_at=now,
            last_checkpoint_step=None,
            stale_after_seconds=stale_after_seconds,
        )
        if found is None:
            if as_takeover:
                raise TakeoverRefusedError(f"run {run!r} has no baton to take over; claim it")
            wanted = Baton(run=run, state=HELD, epoch=epoch, identity=identity, segment=segment)
        else:
            baton = found[0]
            _require_identity(baton, identity)
            if baton.state == COMPLETE:
                raise RunCompleteError(f"run {run!r} is complete and cannot be trained further")
            if not as_takeover:
                if baton.segment is not None:
                    raise BatonHeldError(
                        f"{describe(baton, now)} Training is refused for {start.account}."
                    )
                wanted = dataclasses.replace(baton, state=HELD, epoch=epoch, segment=segment)
            else:
                if baton.segment is None:
                    raise TakeoverRefusedError(f"{describe(baton, now)}; claim it")
                if baton.segment.session == session:
                    raise TakeoverRefusedError("this session already holds the baton")
                own = baton.segment.account == start.account
                if not own and not baton.is_stale(now):
                    raise TakeoverRefusedError(
                        f"{describe(baton, now)} Until then only {baton.segment.account} "
                        "may take it over, from a new session."
                    )
                wanted = dataclasses.replace(
                    baton, epoch=epoch, segment=segment, lost=(*baton.lost, baton.segment)
                )
        try:
            storage.conditional_put(
                baton_key(run),
                wanted.to_bytes(),
                expected_version=None if found is None else found[1],
            )
        except VersionConflictError:
            # Another session moved first, or the refusal was spurious. The
            # next reading of the baton says which, and what follows from it.
            continue
        break
    else:
        raise BatonError(f"the baton of run {run!r} kept changing; it was not taken")

    if not storage.atomic_conditional_put:
        # Two sessions may both have been told their write went through. The
        # one whose write stayed is the holder; reading back tells which.
        clock.sleep(confirm_seconds)
        back = read_baton(storage, run)
        if back is None or back[0].session != session or back[0].epoch != epoch:
            raise ClaimLostError(
                f"another session took the baton of run {run!r} at the same moment; "
                f"{start.account} does not hold it"
            )

    # From here on no session of an earlier epoch can publish a checkpoint.
    latest = fence(storage, run, epoch=epoch)
    start_step = latest.checkpoints[0].step if latest.checkpoints else 0
    holding = Holding(
        run=run,
        account=start.account,
        session=session,
        epoch=epoch,
        start_step=start_step,
        takeover=as_takeover,
    )
    amend_segment(storage, holding, clock=clock, start_step=start_step)
    # Before this session publishes anything, every earlier segment gets its
    # line, while LATEST still shows where those segments ended.
    settle(storage, run)
    return holding


def claim(
    storage: Storage,
    run: str,
    *,
    start: SegmentStart,
    session: str,
    identity: RunIdentity,
    stale_after_seconds: float,
    confirm_seconds: float,
    clock: Clock,
) -> Holding:
    """Take a free baton (FR-RLY-05, FR-RLY-06).

    Raises ``BatonHeldError`` if any session holds it, stale or not;
    ``RunCompleteError`` for a finished run; ``RunMismatchError`` if the run
    was started with another config, seed or length; ``ClaimLostError`` if,
    on a store without an atomic conditional write, another session's claim
    is the one that stayed.
    """
    return _take(
        storage,
        run,
        as_takeover=False,
        start=start,
        session=session,
        identity=identity,
        stale_after_seconds=stale_after_seconds,
        confirm_seconds=confirm_seconds,
        clock=clock,
    )


def takeover(
    storage: Storage,
    run: str,
    *,
    start: SegmentStart,
    session: str,
    identity: RunIdentity,
    stale_after_seconds: float,
    confirm_seconds: float,
    clock: Clock,
) -> Holding:
    """Take a held baton from the session that holds it (FR-RLY-08).

    Allowed when the baton is stale, or at once when it is held under the
    caller's own label by another session. Raises ``TakeoverRefusedError``
    otherwise. The previous holder's segment gets a run-log line marked
    ``session_lost``, and this segment's own line is marked as a takeover.
    """
    return _take(
        storage,
        run,
        as_takeover=True,
        start=start,
        session=session,
        identity=identity,
        stale_after_seconds=stale_after_seconds,
        confirm_seconds=confirm_seconds,
        clock=clock,
    )


def _held_by(found: tuple[Baton, str] | None, holding: Holding, now: float) -> Baton:
    if found is None:
        raise BatonLostError(f"the baton of run {holding.run!r} is gone")
    baton = found[0]
    if baton.session != holding.session or baton.epoch != holding.epoch:
        raise BatonLostError(
            f"{holding.account} no longer holds the baton of run {holding.run!r}: "
            f"{describe(baton, now)} This session must stop."
        )
    return baton


def require_holder(storage: Storage, holding: Holding, *, clock: Clock) -> Baton:
    """Return the baton if this session still holds it, else raise ``BatonLostError``.

    Training starts, and each checkpoint is published, only after this passed.
    """
    return _held_by(read_baton(storage, holding.run), holding, clock.now())


def _change_segment(storage: Storage, holding: Holding, clock: Clock, **changes: Any) -> None:
    for _ in range(_TRIES):
        found = read_baton(storage, holding.run)
        baton = _held_by(found, holding, clock.now())
        assert found is not None
        assert baton.segment is not None
        wanted = dataclasses.replace(baton, segment=dataclasses.replace(baton.segment, **changes))
        try:
            storage.conditional_put(
                baton_key(holding.run), wanted.to_bytes(), expected_version=found[1]
            )
        except VersionConflictError:
            continue
        return
    raise BatonError(f"the baton of run {holding.run!r} kept changing; it was not updated")


def heartbeat(storage: Storage, holding: Holding, *, step: int, clock: Clock) -> None:
    """Record that the holder is alive and has published ``step`` (FR-RLY-07).

    Called after every checkpoint. Raises ``BatonLostError`` if the session
    was taken over.
    """
    _change_segment(storage, holding, clock, heartbeat_at=clock.now(), last_checkpoint_step=step)


def amend_segment(
    storage: Storage,
    holding: Holding,
    *,
    clock: Clock,
    start_step: int | None = None,
    fallback: bool | None = None,
    overrides: tuple[str, ...] | None = None,
) -> None:
    """Record what a segment learned about itself after it claimed the baton.

    The step it really resumed from, that it fell back to an older checkpoint
    (FR-RLY-10), or an override it used on resume. Kept in the baton, so the
    run-log line is right even if this session dies.
    """
    changes: dict[str, Any] = {}
    if start_step is not None:
        changes["start_step"] = start_step
    if fallback is not None:
        changes["fallback"] = fallback
    if overrides is not None:
        changes["overrides"] = tuple(overrides)
    if changes:
        _change_segment(storage, holding, clock, **changes)


def release(storage: Storage, holding: Holding, *, end: SegmentEnd, clock: Clock) -> Released:
    """Close this session's segment and give the baton up.

    The segment ends at its last published checkpoint, read from LATEST,
    whatever step the trainer reached: steps that were never published are
    not in the store, so the next segment cannot continue from them. The
    baton becomes free, or complete if that checkpoint is at the run's last
    step (FR-RLY-15).

    The segment's run-log line is written into the baton in the same
    conditional put, so a session that was taken over cannot close a
    segment: it gets ``BatonLostError`` and writes nothing.

    Raises ``BatonError`` if the trainer reports the run completed but the
    checkpoint at the last step is not in the store. The baton then stays
    held. A LATEST that cannot be read raises too, and also leaves it held.
    """
    for _ in range(_TRIES):
        found = read_baton(storage, holding.run)
        now = clock.now()
        baton = _held_by(found, holding, now)
        assert found is not None
        segment = baton.segment
        assert segment is not None
        start_step = holding.start_step if segment.start_step is None else segment.start_step
        current = read_latest(storage, holding.run)
        published = _published_step(None if current is None else current[0], segment.epoch)
        end_step = start_step if published is None else published
        complete = end_step == baton.identity.total_steps
        if end.stop_reason == "completed" and not complete:
            raise BatonError(
                f"the segment's last published checkpoint is at step {end_step}, not at the "
                f"run's last step {baton.identity.total_steps}: the run is not complete and "
                "the baton is not released"
            )
        record = _record(
            baton,
            segment,
            start_step=min(start_step, end_step),
            end_step=end_step,
            ended_at=now,
            tokens_per_second=end.tokens_per_second,
            stop_reason=end.stop_reason,
        )
        wanted = dataclasses.replace(
            baton,
            state=COMPLETE if complete else FREE,
            segment=None,
            closed=(*baton.closed, record.to_dict()),
            completed_at=now if complete else None,
        )
        try:
            storage.conditional_put(
                baton_key(holding.run), wanted.to_bytes(), expected_version=found[1]
            )
        except VersionConflictError:
            continue
        break
    else:
        raise BatonError(f"the baton of run {holding.run!r} kept changing; it was not released")

    try:
        settle(storage, holding.run)
        logged = True
    except (StorageError, RunLogError, BatonError, CheckpointError):
        # The baton is released and still carries the line.
        logged = False
    return Released(record=record, logged=logged, complete=complete)


def _record(
    baton: Baton,
    segment: OpenSegment,
    *,
    start_step: int,
    end_step: int,
    ended_at: float,
    tokens_per_second: float,
    stop_reason: str,
) -> SegmentRecord:
    return build_segment_record(
        started_at=segment.started_at,
        ended_at=ended_at,
        burn_rate=segment.burn_rate,
        run=baton.run,
        epoch=segment.epoch,
        session=segment.session,
        account=segment.account,
        gpu_type=segment.gpu_type,
        precision=segment.precision,
        start_step=start_step,
        end_step=end_step,
        tokens_trained=(end_step - start_step) * segment.tokens_per_step,
        tokens_per_second=tokens_per_second,
        stop_reason=stop_reason,
        takeover=segment.takeover,
        fallback=segment.fallback,
        gate=segment.gate,
        config_hash=baton.identity.config_hash,
        seed=baton.identity.seed,
        code_commit=segment.code_commit,
        torch_version=segment.torch_version,
        overrides=segment.overrides,
        compiled=segment.compiled,
    )


def _published_step(latest: Latest | None, epoch: int) -> int | None:
    """The step of the newest checkpoint a session of ``epoch`` published, if any."""
    checkpoints = () if latest is None else latest.checkpoints
    return max((ref.step for ref in checkpoints if ref.epoch == epoch), default=None)


def _lost_record(baton: Baton, segment: OpenSegment, latest: Latest | None) -> SegmentRecord:
    """The run-log line of a session that died, from the baton and LATEST alone.

    It ends at the newest checkpoint the session published. LATEST knows
    that better than the baton does: a session can die after publishing and
    before its heartbeat. Its time ends at its last heartbeat, the last
    moment the store has proof of, so its cost is a lower bound.
    """
    checkpoints = () if latest is None else latest.checkpoints
    published = _published_step(latest, segment.epoch)
    earlier = [ref.step for ref in checkpoints if ref.epoch < segment.epoch]
    base = max(earlier, default=0)
    if published is not None:
        end_step = published
    elif segment.last_checkpoint_step is not None:
        end_step = segment.last_checkpoint_step
    else:
        end_step = base if segment.start_step is None else segment.start_step
    start_step = min(end_step, base if segment.start_step is None else segment.start_step)
    seconds = max(0.0, segment.heartbeat_at - segment.started_at)
    tokens = (end_step - start_step) * segment.tokens_per_step
    return _record(
        baton,
        segment,
        start_step=start_step,
        end_step=end_step,
        ended_at=segment.heartbeat_at,
        tokens_per_second=tokens / seconds if seconds > 0 else 0.0,
        stop_reason=SESSION_LOST,
    )


def settle(storage: Storage, run: str) -> int:
    """Write every waiting run-log line, then clear it from the baton.

    Returns how many lines were added to the run log. Safe to call at any
    time, by anyone, any number of times: a line that is already in the log
    is not added again.
    """
    found = read_baton(storage, run)
    if found is None or not (found[0].lost or found[0].closed):
        return 0
    baton = found[0]
    current = read_latest(storage, run)
    latest = None if current is None else current[0]
    lost = [_lost_record(baton, segment, latest) for segment in baton.lost]
    closed = [SegmentRecord.from_dict(dict(item)) for item in baton.closed]
    added = append_segments(storage, run, [*lost, *closed])

    done_lost = set(baton.lost)
    done_closed = [json.dumps(item, sort_keys=True) for item in baton.closed]
    for _ in range(_TRIES):
        found = read_baton(storage, run)
        if found is None:
            return added
        baton = found[0]
        wanted = dataclasses.replace(
            baton,
            lost=tuple(segment for segment in baton.lost if segment not in done_lost),
            closed=tuple(
                item for item in baton.closed if json.dumps(item, sort_keys=True) not in done_closed
            ),
        )
        if wanted == baton:
            return added
        try:
            storage.conditional_put(baton_key(run), wanted.to_bytes(), expected_version=found[1])
        except VersionConflictError:
            continue
        return added
    raise BatonError(f"the baton of run {run!r} kept changing; its written lines were not cleared")
