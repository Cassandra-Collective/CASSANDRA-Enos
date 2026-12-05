"""The baton (FR-RLY-05 to 08, FR-RLY-12, FR-RLY-15). No model is involved.

Time is a fake clock, so heartbeat ages and the read-back delay are tested
without waiting. The store is the local-folder backend.
"""

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from cassandra_enos.accounts import AccountLabelError
from cassandra_enos.clock import FakeClock
from cassandra_enos.relay.baton import (
    BatonError,
    BatonHeldError,
    BatonLostError,
    ClaimLostError,
    Holding,
    RunCompleteError,
    RunIdentity,
    RunMismatchError,
    SegmentEnd,
    SegmentStart,
    TakeoverRefusedError,
    amend_segment,
    baton_key,
    claim,
    describe,
    heartbeat,
    read_baton,
    release,
    require_holder,
    settle,
    takeover,
)
from cassandra_enos.relay.checkpoint import (
    CheckpointError,
    PublishConflictError,
    publish_checkpoint,
    read_latest,
)
from cassandra_enos.relay.local import LocalFolderStorage
from cassandra_enos.relay.runlog import SegmentRecord, read_run_log
from cassandra_enos.relay.storage import Storage, StorageError
from cassandra_enos.trainer import Snapshot

RUN = "g1-seed0"
IDENTITY = RunIdentity(config_hash="c" * 64, seed=0, total_steps=100)
INTERVAL = 25 * 60.0
STALE = 3 * INTERVAL


def start(account: str = "member-a", **changes: Any) -> SegmentStart:
    fields: dict[str, Any] = {
        "account": account,
        "gpu_type": "L4",
        "precision": "bf16",
        # 3.6 units an hour: a segment's compute units are its seconds / 1000.
        "burn_rate": 3.6,
        "tokens_per_step": 1000,
        "gate": "G1",
        "code_commit": "a" * 40,
        "torch_version": "2.10.0",
    }
    fields.update(changes)
    return SegmentStart(**fields)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def storage(tmp_path: Path) -> LocalFolderStorage:
    return LocalFolderStorage(tmp_path / "store")


Taker = Callable[..., Holding]


@pytest.fixture
def take(clock: FakeClock) -> Taker:
    """Claim, or take over, as an account in a session named after it."""

    def taker(
        store: Storage,
        account: str = "member-a",
        *,
        session: str | None = None,
        how: Callable[..., Holding] = claim,
        identity: RunIdentity = IDENTITY,
        **changes: Any,
    ) -> Holding:
        return how(
            store,
            RUN,
            start=start(account, **changes),
            session=session or f"session-of-{account}",
            identity=identity,
            stale_after_seconds=STALE,
            confirm_seconds=15.0,
            clock=clock,
        )

    return taker


Saver = Callable[[Storage, Holding, int], None]


@pytest.fixture
def save(tmp_path: Path, clock: FakeClock) -> Saver:
    """Publish a checkpoint at ``step`` as the holder, without a heartbeat."""

    def saver(store: Storage, holding: Holding, step: int) -> None:
        publish_checkpoint(
            store,
            RUN,
            Snapshot(weights={"w": torch.zeros(2)}, optimizer={}, state={"step": step}),
            epoch=holding.epoch,
            scratch=tmp_path / "scratch",
            now=clock.now(),
        )

    return saver


def the_baton(storage: Storage) -> Any:
    found = read_baton(storage, RUN)
    assert found is not None
    return found[0]


def end(reason: str = "time_budget") -> SegmentEnd:
    return SegmentEnd(tokens_per_second=250.0, stop_reason=reason)


# Claiming (FR-RLY-05)


def test_the_first_claim_creates_the_baton_and_names_its_holder(
    storage: LocalFolderStorage, clock: FakeClock, take: Taker
) -> None:
    assert read_baton(storage, RUN) is None
    holding = take(storage, "member-a")

    assert holding == Holding(
        run=RUN,
        account="member-a",
        session="session-of-member-a",
        epoch=1,
        start_step=0,
        takeover=False,
    )
    baton = the_baton(storage)
    assert (baton.state, baton.epoch, baton.holder) == ("held", 1, "member-a")
    assert baton.claimed_at == baton.heartbeat_at == clock.now()
    assert baton.last_checkpoint_step is None
    assert baton.identity == IDENTITY
    assert not baton.is_stale(clock.now())
    assert "@" not in storage.get(baton_key(RUN)).decode()
    assert "held by member-a" in describe(baton, clock.now())


def test_training_is_refused_for_an_account_that_does_not_hold_the_baton(
    storage: LocalFolderStorage, clock: FakeClock, take: Taker
) -> None:
    holder = take(storage, "member-a")
    before = storage.get_versioned(baton_key(RUN))

    with pytest.raises(BatonHeldError, match=r"held by member-a.*refused for member-b"):
        take(storage, "member-b")
    # The same member from a second session is refused as well.
    with pytest.raises(BatonHeldError):
        take(storage, "member-a", session="a-second-tab")
    assert storage.get_versioned(baton_key(RUN)) == before

    assert require_holder(storage, holder, clock=clock).holder == "member-a"
    impostor = Holding(RUN, "member-b", "session-of-member-b", 1, 0, False)
    with pytest.raises(BatonLostError, match="member-b no longer holds"):
        require_holder(storage, impostor, clock=clock)
    with pytest.raises(BatonLostError):
        heartbeat(storage, impostor, step=5, clock=clock)


def test_an_account_is_a_label_and_a_session_has_an_id(
    storage: LocalFolderStorage, take: Taker
) -> None:
    with pytest.raises(AccountLabelError, match="never by an email address"):
        take(storage, "someone@example.com")
    with pytest.raises(BatonError, match="needs an id"):
        claim(
            storage,
            RUN,
            start=start(),
            session="",
            identity=IDENTITY,
            stale_after_seconds=STALE,
            confirm_seconds=15.0,
            clock=FakeClock(),
        )
    assert read_baton(storage, RUN) is None


def test_a_run_keeps_the_config_seed_and_length_of_its_first_claim(
    storage: LocalFolderStorage, clock: FakeClock, take: Taker
) -> None:
    first = take(storage, "member-a")
    release(storage, first, end=end(), clock=clock)
    before = storage.list_keys("")
    versions = [storage.get_versioned(key) for key in before]

    for other in (
        RunIdentity(config_hash="d" * 64, seed=0, total_steps=100),
        RunIdentity(config_hash="c" * 64, seed=1, total_steps=100),
        RunIdentity(config_hash="c" * 64, seed=0, total_steps=200),
    ):
        with pytest.raises(RunMismatchError, match="another run"):
            take(storage, "member-b", identity=other)
    assert [storage.get_versioned(key) for key in before] == versions, "nothing was touched"

    assert take(storage, "member-b").epoch == 2


def test_of_many_sessions_claiming_at_once_exactly_one_holds_the_baton(
    tmp_path: Path,
) -> None:
    """FR-RLY-06, on the backend whose conditional put is atomic."""
    root = tmp_path / "store"
    claimers = 12
    barrier = threading.Barrier(claimers)
    holders: list[Holding] = []
    refused: list[str] = []
    failures: list[BaseException] = []

    def try_to_claim(number: int) -> None:
        barrier.wait()
        try:
            holders.append(
                claim(
                    LocalFolderStorage(root),
                    RUN,
                    start=start(f"member-{number}"),
                    session=f"session-{number}",
                    identity=IDENTITY,
                    stale_after_seconds=STALE,
                    confirm_seconds=15.0,
                    clock=FakeClock(),
                )
            )
        except BatonHeldError:
            refused.append(f"member-{number}")
        except BaseException as error:
            failures.append(error)

    threads = [threading.Thread(target=try_to_claim, args=(n,)) for n in range(claimers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert failures == []
    assert len(holders) == 1
    assert len(refused) == claimers - 1
    assert the_baton(LocalFolderStorage(root)).holder == holders[0].account


# A store without an atomic conditional write (FR-RLY-06)


class WaitingClock(FakeClock):
    """A clock whose sleep waits until the test lets it go on."""

    def __init__(self) -> None:
        super().__init__()
        self.sleeping = threading.Event()
        self.wake = threading.Event()

    def sleep(self, seconds: float) -> None:
        self.sleeping.set()
        assert self.wake.wait(60), "the test never woke this clock"
        super().sleep(seconds)


def test_without_an_atomic_write_a_claim_is_confirmed_by_reading_it_back(
    tmp_path: Path, take: Taker
) -> None:
    """Two claims land together. Both writes go through. Reading back tells who holds."""
    root = tmp_path / "store"
    rival_clock = WaitingClock()
    rival: dict[str, Any] = {}

    def rival_claims() -> None:
        try:
            rival["holding"] = claim(
                LocalFolderStorage(root, atomic=False),
                RUN,
                start=start("member-b"),
                session="session-of-member-b",
                identity=IDENTITY,
                stale_after_seconds=STALE,
                confirm_seconds=15.0,
                clock=rival_clock,
            )
        except BatonError as error:
            rival["refusal"] = error

    thread = threading.Thread(target=rival_claims)

    def rival_writes_in_the_gap(key: str) -> None:
        # member-a has compared and not yet written. member-b writes its
        # claim now, and is still waiting to read it back.
        if key == baton_key(RUN) and "started" not in rival:
            rival["started"] = True
            thread.start()
            assert rival_clock.sleeping.wait(60)

    storage = LocalFolderStorage(
        root, atomic=False, before_conditional_write=rival_writes_in_the_gap
    )
    holding = take(storage, "member-a")
    rival_clock.wake.set()
    thread.join(timeout=60)

    assert holding.account == "member-a"
    assert isinstance(rival.get("refusal"), ClaimLostError), rival
    assert "member-b does not hold it" in str(rival["refusal"])
    assert the_baton(storage).holder == "member-a"
    found = read_latest(storage, RUN)
    assert found is not None
    assert found[0].epoch == 1, "the loser never touched LATEST"


def test_the_limit_of_reading_back_is_caught_before_the_first_checkpoint(
    tmp_path: Path, clock: FakeClock, take: Taker
) -> None:
    """The documented limit of FR-RLY-06, and what contains it.

    If a rival's whole claim, read-back included, fits between another
    session's comparison and its write, both are told they hold the baton.
    The store then names one of them. The other finds out the first time it
    checks, which is before it trains and before every checkpoint.
    """
    root = tmp_path / "store"
    rival: dict[str, Holding] = {}

    def rival_claims_completely(key: str) -> None:
        if key == baton_key(RUN) and not rival:
            rival["holding"] = take(LocalFolderStorage(root, atomic=False), "member-b")

    storage = LocalFolderStorage(
        root, atomic=False, before_conditional_write=rival_claims_completely
    )
    holding = take(storage, "member-a")

    assert rival["holding"].epoch == holding.epoch == 1, "both believe they hold it"
    assert require_holder(storage, holding, clock=clock).holder == "member-a"
    with pytest.raises(BatonLostError, match="member-b no longer holds"):
        require_holder(storage, rival["holding"], clock=clock)


# Heartbeat and staleness (FR-RLY-07)


def test_a_heartbeat_records_the_time_and_the_checkpoint_step(
    storage: LocalFolderStorage, clock: FakeClock, take: Taker
) -> None:
    holding = take(storage)
    claimed = clock.now()
    clock.advance(INTERVAL)
    heartbeat(storage, holding, step=40, clock=clock)

    baton = the_baton(storage)
    assert baton.claimed_at == claimed
    assert baton.heartbeat_at == claimed + INTERVAL
    assert baton.last_checkpoint_step == 40
    assert (baton.state, baton.epoch) == ("held", 1)


def test_a_baton_is_stale_after_three_checkpoint_intervals_without_a_heartbeat(
    storage: LocalFolderStorage, clock: FakeClock, take: Taker
) -> None:
    holding = take(storage)
    clock.advance(STALE)
    assert not the_baton(storage).is_stale(clock.now()), "exactly three intervals is not stale"
    clock.advance(1)
    assert the_baton(storage).is_stale(clock.now())
    assert "It is stale" in describe(the_baton(storage), clock.now())

    # A heartbeat makes it fresh again: a slow session is not a dead one.
    heartbeat(storage, holding, step=10, clock=clock)
    clock.advance(STALE)
    assert not the_baton(storage).is_stale(clock.now())
    assert "turns stale in 0 minutes" in describe(the_baton(storage), clock.now())


def test_a_stale_baton_changes_nothing_by_itself(
    storage: LocalFolderStorage, clock: FakeClock, take: Taker
) -> None:
    """FR-RLY-08: no automatic handover. A claim is still refused."""
    holding = take(storage, "member-a")
    clock.advance(10 * STALE)
    before = storage.get_versioned(baton_key(RUN))

    with pytest.raises(BatonHeldError, match="It is stale: a member may take it over"):
        take(storage, "member-b")
    assert storage.get_versioned(baton_key(RUN)) == before
    # The session was only slow. It still holds the baton and may go on.
    heartbeat(storage, holding, step=10, clock=clock)
    assert the_baton(storage).holder == "member-a"


# Takeover (FR-RLY-08)


def test_another_member_may_take_over_only_a_stale_baton(
    storage: LocalFolderStorage, clock: FakeClock, take: Taker
) -> None:
    take(storage, "member-a")
    clock.advance(STALE)
    before = storage.get_versioned(baton_key(RUN))
    with pytest.raises(TakeoverRefusedError, match="only member-a may take it over"):
        take(storage, "member-b", how=takeover)
    assert storage.get_versioned(baton_key(RUN)) == before

    clock.advance(1)
    taken = take(storage, "member-b", how=takeover)
    assert (taken.epoch, taken.takeover, taken.account) == (2, True, "member-b")
    baton = the_baton(storage)
    assert (baton.holder, baton.epoch, baton.state) == ("member-b", 2, "held")
    assert baton.claimed_at == clock.now()


def test_a_member_may_take_back_their_own_baton_at_once_from_a_new_session(
    storage: LocalFolderStorage, clock: FakeClock, take: Taker
) -> None:
    take(storage, "member-a", session="the-session-that-died")
    clock.advance(60)
    assert not the_baton(storage).is_stale(clock.now())

    again = take(storage, "member-a", session="a-new-session", how=takeover)
    assert (again.epoch, again.takeover) == (2, True)
    assert the_baton(storage).session == "a-new-session"

    with pytest.raises(TakeoverRefusedError, match="already holds"):
        take(storage, "member-a", session="a-new-session", how=takeover)


def test_only_a_held_baton_can_be_taken_over(
    storage: LocalFolderStorage, clock: FakeClock, take: Taker
) -> None:
    with pytest.raises(TakeoverRefusedError, match="no baton to take over"):
        take(storage, "member-b", how=takeover)
    holding = take(storage, "member-a")
    release(storage, holding, end=end(), clock=clock)
    with pytest.raises(TakeoverRefusedError, match="is free; claim it"):
        take(storage, "member-b", how=takeover)


def test_after_a_takeover_the_old_session_can_do_nothing(
    storage: LocalFolderStorage, clock: FakeClock, take: Taker, save: Saver
) -> None:
    old = take(storage, "member-a")
    save(storage, old, 10)
    heartbeat(storage, old, step=10, clock=clock)
    clock.advance(STALE + 1)
    new = take(storage, "member-b", how=takeover)
    assert new.start_step == 10

    # The old session was only slow. It wakes up.
    with pytest.raises(BatonLostError, match="must stop"):
        require_holder(storage, old, clock=clock)
    with pytest.raises(BatonLostError):
        heartbeat(storage, old, step=20, clock=clock)
    with pytest.raises(PublishConflictError, match="taken over"):
        save(storage, old, 20)
    with pytest.raises(BatonLostError):
        release(storage, old, end=end(), clock=clock)

    assert the_baton(storage).holder == "member-b"
    assert [line.epoch for line in read_run_log(storage, RUN)] == [1]
    assert read_run_log(storage, RUN)[0].end_step == 10, "its unpublished steps are not logged"
    save(storage, new, 20)


def test_every_claim_raises_the_epoch_in_latest(
    storage: LocalFolderStorage, clock: FakeClock, take: Taker, save: Saver
) -> None:
    """A session that released the baton cannot publish afterwards either."""
    first = take(storage, "member-a")
    save(storage, first, 10)
    release(storage, first, end=end(), clock=clock)

    second = take(storage, "member-b")
    found = read_latest(storage, RUN)
    assert found is not None
    assert (found[0].epoch, second.epoch, second.start_step) == (2, 2, 10)
    with pytest.raises(PublishConflictError):
        save(storage, first, 20)


# The run log of a session that died (FR-RLY-12)


def test_the_next_holder_writes_the_line_of_a_session_that_died(
    storage: LocalFolderStorage, clock: FakeClock, take: Taker, save: Saver
) -> None:
    claimed = clock.now()
    dead = take(
        storage, "member-a", gpu_type="A100", overrides=("uncommitted_code",), compiled=True
    )
    clock.advance(INTERVAL)
    save(storage, dead, 10)
    heartbeat(storage, dead, step=10, clock=clock)
    # It published step 20 and died before its heartbeat.
    clock.advance(INTERVAL)
    save(storage, dead, 20)
    assert the_baton(storage).last_checkpoint_step == 10
    assert read_run_log(storage, RUN) == []

    clock.advance(STALE + 1)
    taker = take(storage, "member-b", how=takeover)

    (lost,) = read_run_log(storage, RUN)
    assert (lost.account, lost.gpu_type, lost.epoch) == ("member-a", "A100", 1)
    assert lost.stop_reason == "session_lost"
    assert lost.lost
    assert (lost.start_step, lost.end_step) == (0, 20), "it ends where LATEST says it got to"
    assert lost.tokens_trained == 20_000
    # Its time ends at its last heartbeat, the last moment there is proof of.
    assert lost.seconds == INTERVAL
    assert lost.compute_units == pytest.approx(INTERVAL / 1000)
    assert lost.tokens_per_second == pytest.approx(20_000 / INTERVAL)
    assert lost.start_time < lost.end_time
    assert (lost.gate, lost.overrides, lost.takeover) == ("G1", ("uncommitted_code",), False)
    assert lost.compiled, "what the dead session asked for is in the baton, so its line has it"
    assert claimed < clock.now()

    # The taker resumes at step 20, and its own line says it was a takeover.
    assert taker.start_step == 20
    clock.advance(INTERVAL)
    save(storage, taker, 30)
    heartbeat(storage, taker, step=30, clock=clock)
    released = release(storage, taker, end=end(), clock=clock)
    assert released.logged
    assert not released.complete

    lines = read_run_log(storage, RUN)
    assert [(line.account, line.takeover, line.stop_reason) for line in lines] == [
        ("member-a", False, "session_lost"),
        ("member-b", True, "time_budget"),
    ]
    assert [line.compiled for line in lines] == [True, False]
    assert lines[1].seconds == INTERVAL, "from claim to release"
    assert lines[1].tokens_per_second == 250.0, "the trainer's own figure"
    # The lines join up: nothing is counted twice and nothing is missing.
    assert [line.start_step for line in lines[1:]] == [line.end_step for line in lines[:-1]]
    baton = the_baton(storage)
    assert (baton.state, baton.lost, baton.closed) == ("free", (), ())


def test_a_session_that_died_before_its_first_checkpoint_gets_an_empty_line(
    storage: LocalFolderStorage, clock: FakeClock, take: Taker, save: Saver
) -> None:
    first = take(storage, "member-a")
    save(storage, first, 10)
    heartbeat(storage, first, step=10, clock=clock)
    release(storage, first, end=end(), clock=clock)

    take(storage, "member-b")
    clock.advance(STALE + 1)
    take(storage, "member-c", how=takeover)

    lost = read_run_log(storage, RUN)[1]
    assert (lost.account, lost.stop_reason) == ("member-b", "session_lost")
    assert (lost.start_step, lost.end_step, lost.tokens_trained) == (10, 10, 0)
    assert (lost.seconds, lost.compute_units, lost.tokens_per_second) == (0.0, 0.0, 0.0)


class LogFails(LocalFolderStorage):
    """A store on which the run log cannot be written while ``broken`` is set."""

    broken = False

    def conditional_put(self, key: str, data: bytes, *, expected_version: str | None) -> str:
        if self.broken and key.endswith("runlog.jsonl"):
            raise StorageError("the store did not take the run log")
        return super().conditional_put(key, data, expected_version=expected_version)


def test_a_taker_that_dies_before_writing_the_log_leaves_nothing_lost(
    tmp_path: Path, clock: FakeClock, take: Taker, save: Saver
) -> None:
    """Every missing line is written by the next holder, once."""
    storage = LogFails(tmp_path / "store")
    first = take(storage, "member-a")
    clock.advance(INTERVAL)
    save(storage, first, 10)
    heartbeat(storage, first, step=10, clock=clock)

    # member-b takes over, and its session ends before the log is written.
    clock.advance(STALE + 1)
    storage.broken = True
    with pytest.raises(StorageError, match="did not take the run log"):
        take(storage, "member-b", how=takeover)
    baton = the_baton(storage)
    assert baton.holder == "member-b", "the baton did change hands"
    assert [segment.account for segment in baton.lost] == ["member-a"]
    assert read_run_log(storage, RUN) == []

    # member-b comes back in a new session and takes its own baton back.
    storage.broken = False
    again = take(storage, "member-b", session="second-session-of-b", how=takeover)
    assert again.epoch == 3
    lines = read_run_log(storage, RUN)
    assert [(line.epoch, line.account, line.stop_reason) for line in lines] == [
        (1, "member-a", "session_lost"),
        (2, "member-b", "session_lost"),
    ]
    assert [(line.start_step, line.end_step) for line in lines] == [(0, 10), (10, 10)]
    assert the_baton(storage).lost == ()

    assert settle(storage, RUN) == 0, "settling again adds nothing"
    assert len(read_run_log(storage, RUN)) == 2


def test_what_a_segment_learns_after_claiming_reaches_its_line(
    storage: LocalFolderStorage, clock: FakeClock, take: Taker, save: Saver
) -> None:
    first = take(storage, "member-a")
    save(storage, first, 10)
    heartbeat(storage, first, step=10, clock=clock)
    save(storage, first, 20)
    release(storage, first, end=end(), clock=clock)

    # The newest checkpoint failed verification, so this segment fell back.
    second = take(storage, "member-b", overrides=("memory",))
    assert second.start_step == 20
    amend_segment(
        storage,
        second,
        clock=clock,
        start_step=10,
        fallback=True,
        overrides=("memory", "code_change aaaa..bbbb"),
    )
    amend_segment(storage, second, clock=clock)
    clock.advance(STALE + 1)
    take(storage, "member-c", how=takeover)

    lost = read_run_log(storage, RUN)[1]
    assert (lost.account, lost.fallback, lost.start_step) == ("member-b", True, 10)
    assert lost.overrides == ("memory", "code_change aaaa..bbbb")


# Release and completion (FR-RLY-15)


def test_a_release_frees_the_baton_and_writes_the_line(
    storage: LocalFolderStorage, clock: FakeClock, take: Taker, save: Saver
) -> None:
    holding = take(storage, "member-a")
    clock.advance(1800)
    save(storage, holding, 40)
    released = release(storage, holding, end=end("stop_requested"), clock=clock)

    assert released.logged
    assert read_run_log(storage, RUN) == [released.record]
    record = released.record
    assert isinstance(record, SegmentRecord)
    assert (record.start_step, record.end_step, record.stop_reason) == (0, 40, "stop_requested")
    assert record.seconds == 1800.0
    assert record.compute_units == pytest.approx(1.8)
    assert (record.config_hash, record.seed) == (IDENTITY.config_hash, IDENTITY.seed)

    baton = the_baton(storage)
    assert (baton.state, baton.holder, baton.session, baton.heartbeat_at) == (
        "free",
        None,
        None,
        None,
    )
    assert "is free" in describe(baton, clock.now())
    with pytest.raises(BatonLostError):
        release(storage, holding, end=end(), clock=clock)

    assert take(storage, "member-b").epoch == 2


def test_a_segment_ends_at_its_last_published_checkpoint_not_where_training_got_to(
    storage: LocalFolderStorage, clock: FakeClock, take: Taker, save: Saver
) -> None:
    """Steps that were never published are not in the store, so not in the line.

    The trainer can be ahead of the store: after a non-finite loss it keeps
    the last good checkpoint, and a last upload can fail.
    """
    first = take(storage, "member-a")
    save(storage, first, 30)
    save(storage, first, 40)
    # Training went on to step 55 and stopped without publishing it.
    released = release(storage, first, end=end("non_finite_loss"), clock=clock)
    assert (released.record.start_step, released.record.end_step) == (0, 40)
    assert released.record.tokens_trained == 40_000

    # The next segment starts exactly where that line ends.
    second = take(storage, "member-b")
    assert second.start_step == 40
    released = release(storage, second, end=end("stop_requested"), clock=clock)
    assert (released.record.start_step, released.record.end_step) == (40, 40)
    assert released.record.tokens_trained == 0, "it published nothing"
    lines = read_run_log(storage, RUN)
    assert [line.start_step for line in lines[1:]] == [line.end_step for line in lines[:-1]]


def test_a_latest_that_cannot_be_read_leaves_the_baton_held(
    storage: LocalFolderStorage, clock: FakeClock, take: Taker, save: Saver
) -> None:
    holding = take(storage, "member-a")
    save(storage, holding, 10)
    storage.put(f"runs/{RUN}/LATEST", b"not json")

    with pytest.raises(CheckpointError, match="cannot be read"):
        release(storage, holding, end=end(), clock=clock)
    assert the_baton(storage).holder == "member-a"
    assert read_run_log(storage, RUN) == []


def test_a_line_the_log_would_not_take_waits_in_the_baton(
    tmp_path: Path, clock: FakeClock, take: Taker
) -> None:
    storage = LogFails(tmp_path / "store")
    holding = take(storage, "member-a")
    storage.broken = True
    released = release(storage, holding, end=end(), clock=clock)

    assert not released.logged
    baton = the_baton(storage)
    assert baton.state == "free", "the baton is released all the same"
    assert baton.closed == (released.record.to_dict(),)
    assert read_run_log(storage, RUN) == []

    storage.broken = False
    take(storage, "member-b")
    assert read_run_log(storage, RUN) == [released.record], "with its real stop reason"
    assert the_baton(storage).closed == ()


def test_a_run_that_reached_its_last_step_is_closed_for_good(
    storage: LocalFolderStorage, clock: FakeClock, take: Taker, save: Saver
) -> None:
    holding = take(storage, "member-a")
    # The trainer reached the last step, but its last checkpoint is not in
    # the store: nothing published, then only step 60.
    for published in (None, 60):
        if published is not None:
            save(storage, holding, published)
        with pytest.raises(BatonError, match="not at the run's last step 100"):
            release(storage, holding, end=end("completed"), clock=clock)
        assert the_baton(storage).holder == "member-a", "a refused release changes nothing"
    assert read_run_log(storage, RUN) == []

    clock.advance(600)
    save(storage, holding, 100)
    released = release(storage, holding, end=end("completed"), clock=clock)
    assert released.complete
    baton = the_baton(storage)
    assert (baton.state, baton.holder, baton.completed_at) == ("complete", None, clock.now())
    assert describe(baton, clock.now()) == f"run {RUN!r} is complete"
    assert read_run_log(storage, RUN)[0].stop_reason == "completed"

    before = storage.get_versioned(baton_key(RUN))
    clock.advance(10 * STALE)
    for how in (claim, takeover):
        with pytest.raises(RunCompleteError, match="cannot be trained further"):
            take(storage, "member-b", how=how)
    assert storage.get_versioned(baton_key(RUN)) == before


def test_a_segment_that_stops_short_of_the_last_step_does_not_complete_the_run(
    storage: LocalFolderStorage, clock: FakeClock, take: Taker, save: Saver
) -> None:
    holding = take(storage, "member-a")
    save(storage, holding, 99)
    assert not release(storage, holding, end=end(), clock=clock).complete
    assert the_baton(storage).state == "free"

    # Whatever reason the last segment stops for, the last step completes the run.
    last = take(storage, "member-b")
    save(storage, last, 100)
    assert release(storage, last, end=end("time_budget"), clock=clock).complete
    assert the_baton(storage).state == "complete"


# A baton that cannot be read


@pytest.mark.parametrize(
    "content",
    [
        b"not json",
        b"{}",
        b'{"format": 99}',
        b'{"format": 1, "run": "another", "state": "free"}',
    ],
    ids=["not-json", "empty", "format", "run"],
)
def test_a_baton_that_cannot_be_read_stops_everything(
    storage: LocalFolderStorage, take: Taker, content: bytes
) -> None:
    storage.put(baton_key(RUN), content)
    with pytest.raises(BatonError):
        take(storage, "member-a")
    with pytest.raises(BatonError):
        take(storage, "member-a", how=takeover)
    assert storage.get(baton_key(RUN)) == content
