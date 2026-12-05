"""One relay turn, start to finish (FR-RLY-02, 05, 07, 09, 10, 12, 14, NFR-05, NFR-12).

Every test runs the same ``run_turn`` that ``enos train`` calls, on a CPU in
fp32 with the tiny model, a fake clock and the local-folder store.
"""

import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from cassandra_enos.accounts import AccountLabelError
from cassandra_enos.clock import FakeClock
from cassandra_enos.config import Config
from cassandra_enos.device import DeviceInfo
from cassandra_enos.metrics import ListSink
from cassandra_enos.provenance import CodeState, ProvenanceError
from cassandra_enos.relay.acceptance import (
    ACCEPTANCE_DIR,
    GateRunRefusedError,
    RunResult,
    build_acceptance_record,
)
from cassandra_enos.relay.accounting import run_usage
from cassandra_enos.relay.baton import (
    BatonHeldError,
    BatonLostError,
    RunCompleteError,
    RunIdentity,
    RunMismatchError,
    SegmentStart,
    TakeoverRefusedError,
    claim,
    read_baton,
    takeover,
)
from cassandra_enos.relay.checkpoint import (
    CheckpointError,
    NoUsableCheckpointError,
    checkpoint_key,
    latest_key,
    load_checkpoint,
    read_latest,
)
from cassandra_enos.relay.local import LocalFolderStorage
from cassandra_enos.relay.resume import ResumeRefusedError
from cassandra_enos.relay.runlog import read_run_log
from cassandra_enos.relay.storage import StorageError
from cassandra_enos.relay.turn import (
    TurnError,
    TurnRequest,
    TurnResult,
    free_baton,
    read_run_info,
    run_turn,
)
from cassandra_enos.trainer import Trainer

from .conftest import CLEAN_CODE, TickingClock, git

RUN = "tiny-seed0"
OTHER_CODE = CodeState(commit="d" * 40, dirty=False)
TORCH = "2.10.0"
REQUEST_FIELDS = set(TurnRequest.__dataclass_fields__)


@pytest.fixture(scope="module")
def quick(tiny_config: Config) -> Config:
    """The tiny model on a 24-step schedule."""
    return tiny_config.with_overrides(
        {
            "train.total_steps": 24,
            "log.log_interval": 4,
            "eval.val_interval": 8,
            "eval.val_tokens": 2048,
        }
    )


@pytest.fixture
def storage(tmp_path: Path) -> LocalFolderStorage:
    return LocalFolderStorage(tmp_path / "store")


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


Turn = Callable[..., TurnResult]


@pytest.fixture
def said() -> list[str]:
    """What the turn told the member."""
    return []


@pytest.fixture
def turn(tmp_path: Path, quick: Config, clock: FakeClock, said: list[str]) -> Turn:
    """Take a turn as member-a for six steps, unless told otherwise."""

    def take_turn(store: Any, **changes: Any) -> TurnResult:
        fields: dict[str, Any] = {
            "config": quick,
            "seed": 0,
            "account": "member-a",
            "burn_rate": 3.6,
            "hours": None,
            "max_steps": 6,
        }
        fields.update({name: changes.pop(name) for name in list(changes) if name in REQUEST_FIELDS})
        options: dict[str, Any] = {
            "clock": clock,
            "code": CLEAN_CODE,
            "metrics": ListSink(),
            "torch_version": TORCH,
            "code_differs": lambda old, new: False,
            "repository": tmp_path,
            "say": said.append,
        }
        options.update(changes)
        return run_turn(
            store,
            TurnRequest(**fields),
            cache_dir=tmp_path / "cache",
            scratch=tmp_path / "scratch",
            **options,
        )

    return take_turn


def the_baton(storage: Any) -> Any:
    found = read_baton(storage, RUN)
    assert found is not None
    return found[0]


def newest(storage: Any) -> Any:
    found = read_latest(storage, RUN)
    assert found is not None
    return found[0].checkpoints[0]


def snapshot_of(storage: LocalFolderStorage) -> dict[str, bytes]:
    """Every object in the store, to show that nothing changed."""
    return {key: storage.get(key) for key in storage.list_keys("")}


def damage(storage: LocalFolderStorage, directory: str, name: str) -> None:
    path = storage.root.joinpath(*checkpoint_key(RUN, directory, name).split("/"))
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    path.write_bytes(bytes(data))


class Faulty(LocalFolderStorage):
    """A store whose writes fail while ``fails(operation, key)`` says so."""

    fails: Callable[[str, str], bool] = staticmethod(lambda operation, key: False)

    def put_file(self, key: str, source: Path, *, sha256: str) -> None:
        if self.fails("put_file", key):
            raise StorageError("the store did not answer")
        super().put_file(key, source, sha256=sha256)

    def conditional_put(self, key: str, data: bytes, *, expected_version: str | None) -> str:
        if self.fails("conditional_put", key):
            raise StorageError("the store did not answer")
        return super().conditional_put(key, data, expected_version=expected_version)

    def get_versioned(self, key: str) -> Any:
        if self.fails("get_versioned", key):
            raise StorageError("the store did not answer")
        return super().get_versioned(key)


def checkpoint_upload(operation: str, key: str) -> bool:
    return operation == "put_file" and "/checkpoints/" in key


# The ordinary turn (NFR-12)


def test_a_turn_claims_trains_saves_and_releases(
    storage: LocalFolderStorage, turn: Turn, quick: Config, said: list[str]
) -> None:
    result = turn(storage)

    assert result.run == RUN
    assert not result.complete
    assert result.logged
    assert not result.fallback
    assert result.failed_saves == ()
    assert result.report.stop_reason == "step_budget"

    line = result.record
    assert read_run_log(storage, RUN) == [line]
    assert (line.account, line.gpu_type, line.precision) == ("member-a", "cpu", "fp32")
    assert (line.start_step, line.end_step, line.stop_reason) == (0, 6, "step_budget")
    assert line.tokens_trained == 6 * 8 * 64
    assert line.tokens_per_second == result.report.tokens_per_second
    assert (line.burn_rate, line.gate, line.overrides) == (3.6, "", ())
    assert (line.config_hash, line.seed) == (quick.canonical_hash(), 0)
    assert (line.code_commit, line.torch_version) == (CLEAN_CODE.commit, TORCH)

    baton = the_baton(storage)
    assert (baton.state, baton.epoch, baton.holder) == ("free", 1, None)
    assert (newest(storage).step, newest(storage).epoch) == (6, 1)
    assert f"runs/{RUN}/metrics/segment-e0001.jsonl" in storage.list_keys("")
    assert any("holds the baton" in text for text in said)

    # What the run started on is recorded once, for the checks of later turns.
    info = read_run_info(storage, RUN)
    assert info is not None
    assert (info["config_hash"], info["seed"]) == (quick.canonical_hash(), 0)
    assert (info["torch_version"], info["code_commit"]) == (TORCH, CLEAN_CODE.commit)
    assert Config.from_dict(info["config"]) == quick


def test_four_members_take_turns_until_the_run_is_complete(
    storage: LocalFolderStorage, turn: Turn
) -> None:
    for number, member in enumerate("abcd", start=1):
        result = turn(storage, account=f"member-{member}")
        assert result.holding.epoch == number
        assert result.complete is (number == 4)

    lines = read_run_log(storage, RUN)
    assert [line.account for line in lines] == [f"member-{m}" for m in "abcd"]
    assert [(line.start_step, line.end_step) for line in lines] == [
        (0, 6),
        (6, 12),
        (12, 18),
        (18, 24),
    ]
    assert lines[-1].stop_reason == "completed"
    assert the_baton(storage).state == "complete"
    assert run_usage(storage, RUN).tokens_trained == 24 * 8 * 64

    with pytest.raises(RunCompleteError):
        turn(storage, account="member-a")


class WatchesTheBaton(LocalFolderStorage):
    """A store that notes every heartbeat written to the baton."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.heartbeats: list[tuple[int, float]] = []

    def conditional_put(self, key: str, data: bytes, *, expected_version: str | None) -> str:
        if key.endswith("/baton.json"):
            segment = json.loads(data)["segment"]
            if segment is not None and segment["last_checkpoint_step"] is not None:
                beat = (segment["last_checkpoint_step"], segment["heartbeat_at"])
                if beat not in self.heartbeats:
                    self.heartbeats.append(beat)
        return super().conditional_put(key, data, expected_version=expected_version)


def test_a_checkpoint_is_written_at_the_interval_and_at_the_end(
    tmp_path: Path, turn: Turn, quick: Config, said: list[str]
) -> None:
    """FR-RLY-02, with a clock that moves a second every time it is read."""
    frequent = quick.with_overrides({"relay.checkpoint_interval_minutes": 0.25})
    ticking = TickingClock(1.0)
    published: dict[int, float] = {}

    def note_the_time(text: str) -> None:
        said.append(text)
        if "is in the store" in text:
            published[int(text.split()[3])] = ticking.now()

    watched = WatchesTheBaton(tmp_path / "store")
    result = turn(watched, config=frequent, max_steps=None, clock=ticking, say=note_the_time)

    assert result.complete
    assert result.report.checkpoints >= 3, "several during the segment, and one at its end"
    saved = [text for text in said if "is in the store" in text]
    assert len(saved) == result.report.checkpoints
    assert saved[-1] == "checkpoint at step 24 is in the store"
    # A heartbeat went with each of them (FR-RLY-07): the baton was told the
    # step just published, seconds after it was published.
    assert [step for step, _ in watched.heartbeats] == list(published)
    assert list(published)[-1] == 24
    assert all(0 <= at - published[step] < 15 for step, at in watched.heartbeats)
    assert read_run_log(watched, RUN)[0].end_step == 24


def test_saving_during_a_run_does_not_change_the_run(
    storage: LocalFolderStorage, turn: Turn, quick: Config, tmp_path: Path
) -> None:
    """A run with checkpoints every few steps ends exactly where one without ends.

    The acceptance test compares uninterrupted runs, which save during
    training, with relay segments, which may only save at their end.
    """
    quiet = turn(storage, run="saves-at-the-end", max_steps=None)
    assert quiet.report.checkpoints == 1

    frequent = quick.with_overrides({"relay.checkpoint_interval_minutes": 0.1})
    busy = turn(
        storage, run="saves-often", config=frequent, max_steps=None, clock=TickingClock(1.0)
    )
    assert busy.report.checkpoints >= 4
    assert frequent.canonical_hash() == quick.canonical_hash(), "the interval is not hashed"

    finals = []
    for run in ("saves-at-the-end", "saves-often"):
        loaded = load_checkpoint(storage, run, scratch=tmp_path / "read")
        assert loaded is not None
        finals.append(loaded.snapshot)
    first, second = finals
    assert first.state == second.state
    for mine, theirs in ((first.weights, second.weights), (first.optimizer, second.optimizer)):
        assert mine.keys() == theirs.keys()
        for name, value in mine.items():
            assert torch.equal(value, theirs[name]), name


# Who may train (FR-RLY-05, FR-RLY-08)


def test_a_turn_is_refused_while_another_session_holds_the_baton(
    storage: LocalFolderStorage, turn: Turn
) -> None:
    turn(storage, account="member-a")
    claim(
        storage,
        RUN,
        start=SegmentStart("member-b", "L4", "bf16", 4.0, 512, "", "c" * 40, TORCH),
        session="a-session-of-b",
        identity=the_baton(storage).identity,
        stale_after_seconds=4500.0,
        confirm_seconds=15.0,
        clock=FakeClock(),
    )
    before = snapshot_of(storage)
    with pytest.raises(BatonHeldError, match="held by member-b"):
        turn(storage, account="member-c")
    assert snapshot_of(storage) == before


def test_an_account_is_a_label_and_the_figures_must_make_sense(
    storage: LocalFolderStorage, turn: Turn
) -> None:
    with pytest.raises(AccountLabelError):
        turn(storage, account="someone@example.com")
    with pytest.raises(TurnError, match="burn rate"):
        turn(storage, burn_rate=-1.0)
    with pytest.raises(TurnError, match="positive number of hours"):
        turn(storage, hours=0.0)
    assert storage.list_keys("") == []


def test_a_member_takes_their_own_baton_back_and_trains_in_one_command(
    storage: LocalFolderStorage, turn: Turn, clock: FakeClock
) -> None:
    turn(storage, account="member-a")
    # member-b's session dies holding the baton, having published nothing.
    claim(
        storage,
        RUN,
        start=SegmentStart("member-b", "cpu", "fp32", 3.6, 512, "", "c" * 40, TORCH),
        session="the-session-that-died",
        identity=the_baton(storage).identity,
        stale_after_seconds=4500.0,
        confirm_seconds=15.0,
        clock=clock,
    )
    with pytest.raises(BatonHeldError):
        turn(storage, account="member-b")

    result = turn(storage, account="member-b", takeover=True)
    assert (result.record.takeover, result.record.start_step, result.record.end_step) == (
        True,
        6,
        12,
    )
    lines = read_run_log(storage, RUN)
    assert [(line.epoch, line.stop_reason) for line in lines] == [
        (1, "step_budget"),
        (2, "session_lost"),
        (3, "step_budget"),
    ]


def test_a_session_that_is_taken_over_stops_and_touches_nothing_more(
    storage: LocalFolderStorage, turn: Turn, clock: FakeClock, said: list[str]
) -> None:
    turn(storage, account="member-a")
    asked = 0

    def another_member_takes_over() -> bool:
        # Called before every step. Before the fourth, the session has been
        # silent for so long that member-b takes the baton over.
        nonlocal asked
        asked += 1
        if asked == 4:
            clock.advance(4501)
            takeover(
                storage,
                RUN,
                start=SegmentStart("member-b", "L4", "bf16", 4.0, 512, "", "c" * 40, TORCH),
                session="a-session-of-b",
                identity=the_baton(storage).identity,
                stale_after_seconds=4500.0,
                confirm_seconds=15.0,
                clock=clock,
            )
        return False

    with pytest.raises(BatonLostError, match="member-a no longer holds"):
        turn(storage, account="member-a", stop_requested=another_member_takes_over)

    assert any("taken over and has stopped" in text for text in said)
    baton = the_baton(storage)
    assert (baton.holder, baton.epoch) == ("member-b", 3)
    assert newest(storage).step == 6, "the old session published nothing after the takeover"
    lines = read_run_log(storage, RUN)
    assert [(line.epoch, line.account, line.stop_reason) for line in lines] == [
        (1, "member-a", "step_budget"),
        (2, "member-a", "session_lost"),
    ]
    assert (lines[1].start_step, lines[1].end_step) == (6, 6), "its unsaved steps are in no line"


# The resume checks (FR-RLY-09)


def test_a_refusal_before_the_claim_leaves_the_store_untouched(
    storage: LocalFolderStorage, turn: Turn, quick: Config
) -> None:
    turn(storage)
    before = snapshot_of(storage)

    with pytest.raises(ResumeRefusedError, match="the code that affects results differs"):
        turn(storage, account="member-b", code=OTHER_CODE, code_differs=lambda old, new: True)
    with pytest.raises(ResumeRefusedError, match=r"started on PyTorch 2\.10\.0"):
        turn(storage, account="member-b", torch_version="2.11.0")
    with pytest.raises(ResumeRefusedError, match="belongs to seed 0, not seed 1"):
        turn(storage, account="member-b", seed=1, run=RUN)
    other = quick.with_overrides({"optim.matrix_lr": 0.03})
    with pytest.raises(ResumeRefusedError, match="trained with config hash"):
        turn(storage, account="member-b", config=other)

    assert snapshot_of(storage) == before


def test_another_config_or_seed_is_refused_before_the_first_checkpoint_too(
    storage: LocalFolderStorage, turn: Turn, quick: Config, clock: FakeClock
) -> None:
    """No checkpoint exists yet, so the baton's record of the run is what refuses."""
    claim(
        storage,
        RUN,
        start=SegmentStart("member-a", "cpu", "fp32", 0.0, 512, "", "c" * 40, TORCH),
        session="a-session-that-died-at-once",
        identity=RunIdentity(quick.canonical_hash(), 0, 24),
        stale_after_seconds=4500.0,
        confirm_seconds=15.0,
        clock=clock,
    )
    before = snapshot_of(storage)
    with pytest.raises(RunMismatchError, match="another run"):
        turn(storage, account="member-a", takeover=True, seed=1, run=RUN)
    other = quick.with_overrides({"optim.matrix_lr": 0.03})
    with pytest.raises(RunMismatchError, match="another run"):
        turn(storage, account="member-a", takeover=True, config=other)
    assert snapshot_of(storage) == before


def test_a_commit_that_changed_no_code_does_not_block_a_run(
    storage: LocalFolderStorage, turn: Turn
) -> None:
    """A benchmark-log line or a document was committed since the checkpoint."""
    turn(storage)
    result = turn(storage, account="member-b", code=OTHER_CODE)
    assert result.record.overrides == ()
    assert result.record.code_commit == OTHER_CODE.commit


def test_a_code_change_needs_the_override_and_the_run_log_records_both_commits(
    storage: LocalFolderStorage, turn: Turn
) -> None:
    turn(storage)
    result = turn(
        storage,
        account="member-b",
        code=OTHER_CODE,
        code_differs=lambda old, new: True,
        allow_code_change=True,
    )
    assert result.record.overrides == ("code_change cccccccccccc..dddddddddddd",)
    assert read_run_log(storage, RUN)[1].overrides == result.record.overrides


def test_a_commit_this_checkout_does_not_have_is_treated_as_a_change(
    storage: LocalFolderStorage, turn: Turn
) -> None:
    def unknown(old: str, new: str) -> bool:
        raise ProvenanceError("bad object cccccccccccc")

    turn(storage)
    with pytest.raises(ResumeRefusedError, match="could not be compared"):
        turn(storage, account="member-b", code=OTHER_CODE, code_differs=unknown)


def test_the_pytorch_version_is_compared_with_the_one_the_run_started_on(
    storage: LocalFolderStorage, turn: Turn
) -> None:
    turn(storage)
    changed = turn(storage, account="member-b", torch_version="2.11.0", allow_torch_change=True)
    assert changed.record.overrides == ("torch_version 2.10.0->2.11.0",)
    assert changed.record.torch_version == "2.11.0"

    # One override does not move the reference: 2.11.0 still needs it, and
    # the version the run started on still passes without it.
    with pytest.raises(ResumeRefusedError, match=r"started on PyTorch 2\.10\.0"):
        turn(storage, account="member-c", torch_version="2.11.0")
    assert turn(storage, account="member-c").record.overrides == ()


def test_uncommitted_code_needs_the_override_and_the_run_log_records_it(
    storage: LocalFolderStorage, turn: Turn
) -> None:
    dirty = CodeState(commit="c" * 40, dirty=True, dirty_paths=("src/x.py",))
    with pytest.raises(ProvenanceError, match="uncommitted code changes"):
        turn(storage, code=dirty)
    assert storage.list_keys("") == []

    result = turn(storage, code=dirty, allow_dirty=True)
    assert result.record.overrides == ("uncommitted_code",)


def test_a_memory_factor_other_than_the_default_is_written_to_the_run_log(
    storage: LocalFolderStorage, turn: Turn, quick: Config
) -> None:
    """A smaller margin lets through what the default refuses (FR-MOD-09)."""
    assert turn(storage).record.overrides == ()
    loose = quick.with_overrides({"train.memory_factor": 1.05})
    assert loose.canonical_hash() == quick.canonical_hash()
    assert turn(storage, config=loose).record.overrides == ("memory_factor=1.05",)


def test_a_refusal_after_the_claim_releases_the_baton_and_leaves_a_line(
    storage: LocalFolderStorage, turn: Turn
) -> None:
    """The newest checkpoint is damaged, and the one before it is from other code.

    The check before the claim could not read the newest manifest, so it had
    nothing to refuse. The check on what was loaded does.
    """
    turn(storage)
    turn(
        storage,
        account="member-b",
        code=OTHER_CODE,
        code_differs=lambda old, new: True,
        allow_code_change=True,
    )
    damage(storage, newest(storage).directory, "manifest.json")

    with pytest.raises(ResumeRefusedError, match="trained on commit cccccccccccc"):
        turn(storage, account="member-c", code=OTHER_CODE, code_differs=lambda old, new: True)

    baton = the_baton(storage)
    assert (baton.state, baton.epoch) == ("free", 3), "the baton was released"
    refused = read_run_log(storage, RUN)[-1]
    assert (refused.account, refused.stop_reason, refused.epoch) == ("member-c", "refused", 3)
    assert refused.tokens_trained == 0


@pytest.mark.skipif(
    os.name == "nt" and shutil.which("cl") is None,
    reason="torch.compile on Windows needs the Microsoft C++ compiler (cl), which is not on PATH",
)
def test_a_compiled_segment_trains_and_the_next_resumes_from_its_checkpoint(
    storage: LocalFolderStorage, turn: Turn
) -> None:
    """A real compile, through the whole turn, twice: start, then resume.

    Checkpoints come from the plain model, so the second compiled segment
    loads what the first saved. A run that belongs to no gate needs no
    acceptance record to compile.
    """
    first = turn(storage, compile_model=True)
    second = turn(storage, compile_model=True, account="member-b")
    assert (first.record.compiled, second.record.compiled) == (True, True)
    assert (first.record.start_step, first.record.end_step) == (0, 6)
    assert (second.record.start_step, second.record.end_step) == (6, 12)
    assert [line.compiled for line in read_run_log(storage, RUN)] == [True, True]
    # A plain segment continues the same run.
    third = turn(storage, account="member-c")
    assert (third.record.compiled, third.record.start_step) == (False, 12)


# The gate-run guard (FR-RLY-18)


def test_a_gate_run_does_not_start_without_the_acceptance_record(
    storage: LocalFolderStorage, turn: Turn, quick: Config, scratch_repo: Path
) -> None:
    """The tiny config with a gate's name on it: only the guard is under test."""
    gate_run = quick.with_overrides({"meta.gate": "G1"})
    with pytest.raises(GateRunRefusedError, match="a G1 run may not start"):
        turn(storage, config=gate_run, repository=scratch_repo)
    assert storage.list_keys("") == [], "nothing was claimed"

    # A run that belongs to no gate needs no record.
    assert turn(storage, repository=scratch_repo, run="not-a-gate-run").record.gate == ""

    passed = build_acceptance_record(
        seeds=[accepted(f"s{seed}", seed, 3.30 + seed / 100) for seed in range(5)],
        relay=accepted("relay", 0, 3.31, training_segments=4),
        mixed=None,
        repeat=None,
        now=1_800_000_000.0,
    )
    assert passed.satisfies_gate_guard, "no mixed-GPU relay is needed (FR-RLY-17)"
    assert not passed.satisfies_compiled_guard, "and it has no compiled runs"
    folder = scratch_repo / ACCEPTANCE_DIR
    folder.mkdir(parents=True)
    (folder / "20270115.json").write_text(passed.to_json(), encoding="utf-8", newline="\n")
    git(scratch_repo, "add", ".")
    git(scratch_repo, "commit", "-q", "-m", "record the relay acceptance test")

    # The record has no compiled runs, so the run may not start compiled.
    untouched = snapshot_of(storage)
    with pytest.raises(GateRunRefusedError, match=r"a G1 run may not train with torch\.compile"):
        turn(storage, config=gate_run, repository=scratch_repo, compile_model=True)
    assert snapshot_of(storage) == untouched, "nothing was claimed"

    first = turn(storage, config=gate_run, repository=scratch_repo)
    assert (first.record.gate, first.record.end_step) == ("G1", 6)
    assert first.record.compiled is False

    # Nor may a later segment: a run can mix compiled and plain segments, so
    # every compiled gate segment is asked. The refusal comes before the
    # claim and changes nothing in the store.
    before = snapshot_of(storage)
    with pytest.raises(GateRunRefusedError, match="were not both run"):
        turn(
            storage,
            config=gate_run,
            repository=scratch_repo,
            account="member-b",
            compile_model=True,
        )
    assert snapshot_of(storage) == before

    # For a plain segment the guard is on the start of a gate run. Later plain
    # segments are not asked again.
    (folder / "20270115.json").unlink()
    git(scratch_repo, "commit", "-q", "-am", "remove the record")
    assert turn(storage, config=gate_run, repository=scratch_repo, account="member-b").record


def test_a_run_keeps_the_gate_it_started_with(
    storage: LocalFolderStorage, turn: Turn, quick: Config, scratch_repo: Path
) -> None:
    """The gate is not in the config hash, so the guard cannot be sidestepped by
    starting a run without a gate and naming one afterwards."""
    turn(storage, repository=scratch_repo)
    before = snapshot_of(storage)

    gate_run = quick.with_overrides({"meta.gate": "G1"})
    assert gate_run.canonical_hash() == quick.canonical_hash()
    with pytest.raises(ResumeRefusedError, match=r"started for gate \(none\).*names gate G1"):
        turn(storage, config=gate_run, repository=scratch_repo, account="member-b")
    assert snapshot_of(storage) == before


def accepted(run: str, seed: int, loss: float, **changes: Any) -> RunResult:
    fields: dict[str, Any] = {
        "run": run,
        "seed": seed,
        "val_loss": loss,
        "checkpoint_checksum": "f" * 64,
        "config_hash": "c" * 64,
        # The commit the turn fixture trains on.
        "code_commit": CLEAN_CODE.commit,
        "eval_precision": "bf16",
        "eval_gpu_type": "L4",
        "gpu_types": ("L4",),
        "accounts": ("member-a",),
        "training_segments": 1,
    }
    fields.update(changes)
    return RunResult(**fields)


# Fallback (FR-RLY-10)


@pytest.mark.parametrize("name", ["weights", "manifest.json"])
def test_a_turn_falls_back_and_the_damaged_checkpoint_leaves_the_store(
    storage: LocalFolderStorage, turn: Turn, said: list[str], name: str
) -> None:
    turn(storage)
    turn(storage, account="member-b")
    damaged = newest(storage).directory
    damage(storage, damaged, name)

    result = turn(storage, account="member-c")

    assert result.fallback
    assert (result.record.fallback, result.record.start_step, result.record.end_step) == (
        True,
        6,
        12,
    )
    assert any(damaged in text and "failed" in text for text in said)
    found = read_latest(storage, RUN)
    assert found is not None
    assert [ref.directory for ref in found[0].checkpoints] == [
        "step-000000012-e0003",
        "step-000000006-e0001",
    ], "the damaged checkpoint is no longer listed, and the good one behind it is kept"
    assert not any(damaged in key for key in storage.list_keys("")), "and it is deleted"


def test_when_no_checkpoint_verifies_the_turn_is_refused_and_the_baton_released(
    storage: LocalFolderStorage, turn: Turn
) -> None:
    turn(storage)
    damage(storage, newest(storage).directory, "weights")

    with pytest.raises(NoUsableCheckpointError, match="from nothing"):
        turn(storage, account="member-b")
    assert the_baton(storage).state == "free"
    assert read_run_log(storage, RUN)[-1].stop_reason == "refused"
    assert newest(storage).step == 6, "nothing was published over it"


# Saves that fail (NFR-05)


def test_a_save_that_fails_at_first_is_tried_again(
    tmp_path: Path, turn: Turn, said: list[str]
) -> None:
    storage = Faulty(tmp_path / "store")
    failures = 0

    def twice(operation: str, key: str) -> bool:
        nonlocal failures
        if checkpoint_upload(operation, key) and failures < 2:
            failures += 1
            return True
        return False

    storage.fails = twice
    result = turn(storage)

    assert failures == 2
    assert result.failed_saves == ()
    assert result.record.stop_reason == "step_budget"
    assert newest(storage).step == 6
    assert sum("trying again" in text for text in said) == 2


def test_a_last_save_that_keeps_failing_ends_the_segment_at_the_checkpoint_before(
    tmp_path: Path, turn: Turn, said: list[str]
) -> None:
    storage = Faulty(tmp_path / "store")
    turn(storage)
    storage.fails = checkpoint_upload

    # The trainer reaches the run's last step, but that state is never stored.
    result = turn(storage, account="member-b", max_steps=None)

    assert result.report.stop_reason == "completed"
    assert result.record.stop_reason == "publish_failed"
    assert (result.record.start_step, result.record.end_step) == (6, 6)
    assert not result.complete, "a run is not closed without its last checkpoint"
    assert len(result.failed_saves) == 1
    assert "step 24" in result.failed_saves[0]
    assert any("could not be stored" in text for text in said)
    assert the_baton(storage).state == "free"
    assert newest(storage).step == 6

    # Anyone can continue from the last checkpoint that was stored.
    storage.fails = Faulty.fails
    assert turn(storage, account="member-c", max_steps=None).complete


def test_two_failed_saves_in_a_row_stop_the_segment(
    tmp_path: Path, turn: Turn, quick: Config
) -> None:
    storage = Faulty(tmp_path / "store")
    storage.fails = checkpoint_upload
    frequent = quick.with_overrides(
        {"relay.checkpoint_interval_minutes": 0.1, "relay.save_retry_minutes": 0.0}
    )
    result = turn(storage, config=frequent, max_steps=None, clock=TickingClock(1.0))

    assert result.report.stop_reason == "stop_requested", "the segment stopped itself"
    assert result.report.end_step < 24
    assert len(result.failed_saves) >= 2
    assert result.record.stop_reason == "publish_failed"
    assert (result.record.start_step, result.record.end_step) == (0, 0)
    assert read_latest(storage, RUN) is not None
    assert the_baton(storage).state == "free"


def test_one_failed_save_does_not_stop_training(tmp_path: Path, turn: Turn, quick: Config) -> None:
    storage = Faulty(tmp_path / "store")
    attempts = 0

    def first_checkpoint_only(operation: str, key: str) -> bool:
        nonlocal attempts
        if checkpoint_upload(operation, key) and key.endswith("/weights"):
            attempts += 1
            return attempts == 1
        return False

    storage.fails = first_checkpoint_only
    frequent = quick.with_overrides(
        {"relay.checkpoint_interval_minutes": 0.1, "relay.save_retry_minutes": 0.0}
    )
    result = turn(storage, config=frequent, max_steps=None, clock=TickingClock(1.0))

    assert len(result.failed_saves) == 1
    assert result.complete, "training went on and the later saves went through"
    assert result.record.stop_reason == "completed"


def test_a_store_that_cannot_be_read_at_a_save_is_a_failed_save_not_an_error(
    tmp_path: Path, turn: Turn, quick: Config, said: list[str]
) -> None:
    """The hook reads the baton before it publishes. That read can fail too."""
    storage = Faulty(tmp_path / "store")
    training = False
    refused = 0

    def baton_unreadable_once_while_training(operation: str, key: str) -> bool:
        nonlocal refused
        if training and operation == "get_versioned" and key.endswith("/baton.json"):
            refused += 1
            return refused == 1
        return False

    def training_has_started() -> bool:
        # Asked before every step. It never asks the segment to stop.
        nonlocal training
        training = True
        return False

    storage.fails = baton_unreadable_once_while_training
    frequent = quick.with_overrides(
        {"relay.checkpoint_interval_minutes": 0.1, "relay.save_retry_minutes": 0.0}
    )
    result = turn(
        storage,
        config=frequent,
        max_steps=None,
        clock=TickingClock(1.0),
        stop_requested=training_has_started,
    )

    assert len(result.failed_saves) == 1
    assert result.complete, "training went on, and the run was finished and released"
    assert result.record.stop_reason == "completed"


def test_a_read_that_fails_before_training_is_tried_again(
    tmp_path: Path, turn: Turn, said: list[str]
) -> None:
    """The last look at the baton before training starts."""
    storage = Faulty(tmp_path / "store")
    claimed = False
    refused = 0

    def baton_unreadable_twice_after_the_claim(operation: str, key: str) -> bool:
        nonlocal refused
        if claimed and operation == "get_versioned" and key.endswith("/baton.json"):
            refused += 1
            return refused <= 2
        return False

    def note(text: str) -> None:
        nonlocal claimed
        said.append(text)
        claimed = claimed or "holds the baton" in text

    storage.fails = baton_unreadable_twice_after_the_claim
    result = turn(storage, say=note)

    assert refused >= 3
    assert sum("trying again" in text for text in said) == 2
    assert result.record.stop_reason == "step_budget"
    assert result.failed_saves == ()


def test_a_heartbeat_that_fails_does_not_unsay_a_stored_checkpoint(
    tmp_path: Path, turn: Turn, quick: Config, said: list[str]
) -> None:
    storage = Faulty(tmp_path / "store")
    armed = False
    refused = 0

    def first_heartbeat_fails(operation: str, key: str) -> bool:
        nonlocal refused
        if armed and operation == "conditional_put" and key.endswith("/baton.json"):
            refused += 1
            return refused == 1
        return False

    def note(text: str) -> None:
        nonlocal armed
        said.append(text)
        armed = armed or "is in the store" in text

    storage.fails = first_heartbeat_fails
    no_retries = quick.with_overrides({"relay.save_retry_minutes": 0.0})
    result = turn(storage, config=no_retries, max_steps=None, say=note)

    assert result.failed_saves == ("heartbeat after step 24: the store did not answer",)
    assert any("heartbeat after step 24 could not be sent" in text for text in said)
    # The checkpoint was stored, so the segment and the run ended where they did.
    assert result.record.stop_reason == "completed"
    assert (result.record.end_step, result.complete) == (24, True)


def test_two_runs_in_one_runtime_do_not_share_scratch_files(
    storage: LocalFolderStorage, turn: Turn
) -> None:
    """Both are at epoch 1, as the uninterrupted runs of the acceptance test are."""
    turn(storage, run="first-run", max_steps=None)
    turn(storage, run="second-run", max_steps=None)

    metrics = {
        run: storage.get(f"runs/{run}/metrics/segment-e0001.jsonl").decode().splitlines()
        for run in ("first-run", "second-run")
    }
    assert len(metrics["first-run"]) == len(metrics["second-run"]) > 0
    assert metrics["first-run"] == metrics["second-run"], "same seed, same steps, same lines"
    steps = [json.loads(line)["step"] for line in metrics["second-run"]]
    assert steps == sorted(steps), "no line of the first run is mixed into the second"


def test_a_segment_on_a_gpu_must_state_its_burn_rate(
    storage: LocalFolderStorage, turn: Turn
) -> None:
    """Described, not real: the refusal comes before anything touches the device."""
    l4 = DeviceInfo(
        kind="cuda",
        name="NVIDIA L4",
        gpu_type="L4",
        total_memory_bytes=24 * 10**9,
        supported_precisions=("bf16", "fp16", "fp32"),
    )
    with pytest.raises(TurnError, match="needs its burn rate"):
        turn(storage, device=l4, burn_rate=0.0)
    assert storage.list_keys("") == []
    # On a CPU a burn rate of zero is what a member gives.
    assert turn(storage, burn_rate=0.0).record.compute_units == 0.0


# Training that fails


def test_an_error_while_training_releases_the_baton_and_is_raised_again(
    storage: LocalFolderStorage, turn: Turn, monkeypatch: pytest.MonkeyPatch
) -> None:
    turn(storage)
    real_step = Trainer._train_step
    steps = 0

    def out_of_memory(trainer: Trainer) -> Any:
        nonlocal steps
        steps += 1
        if steps == 4:
            raise RuntimeError("CUDA out of memory")
        return real_step(trainer)

    monkeypatch.setattr(Trainer, "_train_step", out_of_memory)
    with pytest.raises(RuntimeError, match="out of memory"):
        turn(storage, account="member-b")

    assert the_baton(storage).state == "free"
    line = read_run_log(storage, RUN)[-1]
    assert (line.account, line.stop_reason) == ("member-b", "error")
    assert (line.start_step, line.end_step) == (6, 6), "it ends at the last stored checkpoint"


def test_after_a_non_finite_loss_the_next_turn_needs_an_override(
    storage: LocalFolderStorage, turn: Turn, monkeypatch: pytest.MonkeyPatch
) -> None:
    turn(storage)
    real_step = Trainer._train_step
    steps = 0

    def loss_goes_bad(trainer: Trainer) -> Any:
        nonlocal steps
        steps += 1
        return None if steps == 4 else real_step(trainer)

    with monkeypatch.context() as patched:
        patched.setattr(Trainer, "_train_step", loss_goes_bad)
        failed = turn(storage, account="member-b")
    assert failed.record.stop_reason == "non_finite_loss"
    assert (failed.record.start_step, failed.record.end_step) == (6, 6), "the last good one"
    before = snapshot_of(storage)

    with pytest.raises(ResumeRefusedError, match="non-finite loss after step 6"):
        turn(storage, account="member-c")
    assert snapshot_of(storage) == before

    result = turn(storage, account="member-c", resume_after_non_finite=True)
    assert result.record.overrides == ("resume_after_non_finite",)
    assert result.record.end_step == 12
    # The run has moved on, so the guard is lifted.
    assert turn(storage, account="member-d").record.overrides == ()


# The time budget (FR-RLY-14)


def test_training_stops_before_the_session_ends_to_leave_room_for_the_last_save(
    storage: LocalFolderStorage, turn: Turn, quick: Config
) -> None:
    """Fifteen minutes are kept back. The clock moves a second per reading."""
    assert quick.relay.final_save_minutes == 15.0
    result = turn(storage, hours=0.26, max_steps=None, clock=TickingClock(1.0))

    assert result.report.stop_reason == "time_budget"
    assert 0 < result.record.end_step < 24
    # The whole segment, its last save included, fits in the session.
    assert result.record.seconds <= 0.26 * 3600
    assert newest(storage).step == result.record.end_step, "and the last state was saved"
    assert the_baton(storage).state == "free"


def test_a_session_too_short_to_train_saves_nothing_new_and_releases(
    storage: LocalFolderStorage, turn: Turn
) -> None:
    turn(storage)
    result = turn(storage, account="member-b", hours=0.2, max_steps=None)
    assert result.report.stop_reason == "time_budget"
    assert (result.record.start_step, result.record.end_step) == (6, 6)
    assert the_baton(storage).state == "free"


# A release that fails


def test_a_turn_that_cannot_release_says_the_baton_is_still_held(
    storage: LocalFolderStorage, turn: Turn, said: list[str]
) -> None:
    def break_latest(text: str) -> None:
        said.append(text)
        if text == "checkpoint at step 6 is in the store":
            storage.put(latest_key(RUN), b"not json")

    with pytest.raises(TurnError, match="still held by member-a"):
        turn(storage, say=break_latest)
    assert any("Free it with `enos relay release`" in text for text in said)
    assert the_baton(storage).holder == "member-a"
    with pytest.raises(CheckpointError):
        read_latest(storage, RUN)


# Freeing a baton without training (FR-RLY-08)


def hold(storage: Any, account: str, clock: FakeClock) -> None:
    claim(
        storage,
        RUN,
        start=SegmentStart(account, "L4", "bf16", 4.0, 512, "G1", "c" * 40, TORCH),
        session=f"dead-session-of-{account}",
        identity=RunIdentity(config_hash="c" * 64, seed=0, total_steps=24),
        stale_after_seconds=4500.0,
        confirm_seconds=15.0,
        clock=clock,
    )


def free(storage: Any, account: str, clock: FakeClock, *, own_only: bool) -> Any:
    return free_baton(
        storage,
        RUN,
        account=account,
        own_only=own_only,
        clock=clock,
        code_commit="c" * 40,
        torch_version=TORCH,
    )


def test_a_member_frees_their_own_baton_at_once(
    storage: LocalFolderStorage, clock: FakeClock
) -> None:
    with pytest.raises(TakeoverRefusedError, match="has no baton"):
        free(storage, "member-a", clock, own_only=True)
    hold(storage, "member-a", clock)
    clock.advance(600)

    with pytest.raises(TakeoverRefusedError, match="held by member-a, not by member-b"):
        free(storage, "member-b", clock, own_only=True)
    released = free(storage, "member-a", clock, own_only=True)

    assert the_baton(storage).state == "free"
    assert (released.record.takeover, released.record.gpu_type) == (True, "none")
    lines = read_run_log(storage, RUN)
    assert [(line.epoch, line.stop_reason) for line in lines] == [
        (1, "session_lost"),
        (2, "stop_requested"),
    ]
    usage = run_usage(storage, RUN)
    assert list(usage.gpu_hours_by_type) == ["L4"], "freeing a baton is not GPU time"
    with pytest.raises(TakeoverRefusedError, match="is not held"):
        free(storage, "member-a", clock, own_only=True)


def test_another_members_baton_is_freed_only_once_it_is_stale(
    storage: LocalFolderStorage, clock: FakeClock
) -> None:
    hold(storage, "member-a", clock)
    clock.advance(4500)
    with pytest.raises(TakeoverRefusedError, match="only member-a may take it over"):
        free(storage, "member-b", clock, own_only=False)
    clock.advance(1)
    free(storage, "member-b", clock, own_only=False)

    baton = the_baton(storage)
    assert (baton.state, baton.epoch) == ("free", 2)
    assert [line.account for line in read_run_log(storage, RUN)] == ["member-a", "member-b"]
    assert json.loads(storage.get(f"runs/{RUN}/baton.json"))["lost"] == []
