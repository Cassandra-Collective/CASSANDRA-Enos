"""The checkpoint store on a Hugging Face repository (FR-RLY-13, OI-2).

Every test here runs against ``FakeHub``, a stand-in in memory. Nothing here
has touched the real service, and no test uses the network. What the
stand-in assumes about the service is listed in ``tests/fake_hub.py``.
"""

import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
import torch

from cassandra_enos.clock import FakeClock
from cassandra_enos.config import Config
from cassandra_enos.metrics import ListSink
from cassandra_enos.relay.baton import read_baton
from cassandra_enos.relay.checkpoint import (
    PublishResult,
    load_checkpoint,
    publish_checkpoint,
    read_latest,
)
from cassandra_enos.relay.hf import HubStorage, git_blob_id_of_file
from cassandra_enos.relay.hub import HubError, git_blob_id
from cassandra_enos.relay.local import LocalFolderStorage
from cassandra_enos.relay.runlog import read_run_log
from cassandra_enos.relay.storage import (
    Batched,
    FileToPut,
    InvalidKeyError,
    ObjectNotFoundError,
    ReadOnlyStorage,
    Reclaimable,
    Storage,
    StorageChecksumError,
    StorageError,
    VersionConflictError,
    sha256_bytes,
    sha256_file,
)
from cassandra_enos.relay.turn import TurnRequest, TurnResult, compact_store, run_turn
from cassandra_enos.trainer import SegmentBudget

from .conftest import CLEAN_CODE, TrainerFactory
from .fake_hub import LARGE_FILE_BYTES, FakeHub

BATON = "runs/demo/baton.json"
SMALL = b'{"state": "free"}'
LARGE = bytes(range(256)) * 16


@pytest.fixture
def hub() -> FakeHub:
    return FakeHub()


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def storage(hub: FakeHub, clock: FakeClock) -> HubStorage:
    return HubStorage(hub, clock=clock, retry_seconds=60.0)


def test_the_hub_store_is_a_storage_that_can_reclaim_space(
    storage: HubStorage, tmp_path: Path
) -> None:
    backend: Storage = storage
    assert isinstance(backend, Reclaimable)
    assert not isinstance(LocalFolderStorage(tmp_path / "store"), Reclaimable)
    # Until check-store has passed on the real repository, a claim reads back.
    assert not backend.atomic_conditional_put
    assert HubStorage(FakeHub(), atomic=True).atomic_conditional_put
    assert len(LARGE) >= LARGE_FILE_BYTES > len(SMALL)


# Put and Get


@pytest.mark.parametrize("data", [SMALL, LARGE], ids=["small", "large"])
def test_what_is_put_is_what_get_returns(storage: HubStorage, hub: FakeHub, data: bytes) -> None:
    assert storage.put("runs/demo/object", data) == sha256_bytes(data)
    assert storage.get("runs/demo/object") == data
    assert storage.get("runs/demo/object", sha256=sha256_bytes(data)) == data
    with pytest.raises(StorageChecksumError, match="expected"):
        storage.get("runs/demo/object", sha256=sha256_bytes(b"something else"))
    assert hub.messages == ["put runs/demo/object"], "one commit per object"

    for key in ("runs/demo/missing", "runs/demo"):
        with pytest.raises(ObjectNotFoundError):
            storage.get(key)
        assert storage.get_versioned(key) is None


@pytest.mark.parametrize("data", [SMALL, LARGE], ids=["small", "large"])
def test_a_file_is_put_and_fetched_with_its_checksum(
    storage: HubStorage, tmp_path: Path, data: bytes
) -> None:
    source = tmp_path / "weights"
    source.write_bytes(data)
    assert git_blob_id_of_file(source) == git_blob_id(data)
    storage.put_file("runs/demo/weights", source, sha256=sha256_file(source))

    destination = tmp_path / "scratch" / "weights"
    with pytest.raises(StorageChecksumError):
        storage.get_file("runs/demo/weights", destination, sha256="0" * 64)
    assert not destination.exists()
    assert list(destination.parent.iterdir()) == [], "no partial file is left"

    storage.get_file("runs/demo/weights", destination, sha256=sha256_bytes(data))
    assert destination.read_bytes() == data
    with pytest.raises(ObjectNotFoundError):
        storage.get_file("runs/demo/missing", tmp_path / "out", sha256="0" * 64)


class Corrupting(FakeHub):
    """A Hub that stores something other than what it was given."""

    def commit(
        self,
        *,
        add: Mapping[str, bytes | Path],
        delete: Sequence[str],
        parent: str | None,
        message: str,
    ) -> str:
        damaged: dict[str, bytes | Path] = {}
        for path, content in add.items():
            data = content if isinstance(content, bytes) else content.read_bytes()
            damaged[path] = data[:-1] + bytes([data[-1] ^ 0xFF])
        return super().commit(add=damaged, delete=delete, parent=parent, message=message)


@pytest.mark.parametrize("data", [SMALL, LARGE], ids=["blob-id", "sha-256"])
def test_an_object_the_hub_stored_wrongly_is_removed_and_the_put_refused(
    tmp_path: Path, data: bytes
) -> None:
    """Put writes in place, then verifies against the Hub's own record (FR-RLY-03)."""
    hub = Corrupting()
    storage = HubStorage(hub, clock=FakeClock())
    with pytest.raises(StorageChecksumError, match="nothing was stored"):
        storage.put("runs/demo/object", data)
    assert storage.list_keys("") == []

    source = tmp_path / "weights"
    source.write_bytes(data)
    with pytest.raises(StorageChecksumError, match="nothing was stored"):
        storage.put_file("runs/demo/weights", source, sha256=sha256_bytes(data))
    assert storage.list_keys("") == []


def test_a_large_object_the_hub_reports_no_checksum_for_is_refused(
    storage: HubStorage, hub: FakeHub
) -> None:
    """If the service does not report a SHA-256 for large files, say so loudly."""
    hub.report_sha256 = False
    with pytest.raises(StorageChecksumError, match="reports no SHA-256"):
        storage.put("runs/demo/weights", LARGE)
    assert storage.list_keys("") == []
    # A small file needs none: its git blob id is compared.
    storage.put("runs/demo/state.json", SMALL)


def test_putting_the_same_bytes_again_makes_no_commit(storage: HubStorage, hub: FakeHub) -> None:
    storage.put("runs/demo/object", LARGE)
    commits = hub.commit_count()
    assert storage.put("runs/demo/object", LARGE) == sha256_bytes(LARGE)
    assert hub.commit_count() == commits


# List and Delete


def test_list_gives_the_keys_under_a_prefix_and_skips_what_is_not_an_object(
    storage: HubStorage, hub: FakeHub
) -> None:
    assert storage.list_keys("") == [], "a new repository holds only the Hub's own file"
    assert hub.read(".gitattributes", revision=hub.head()) is not None
    for key in ("runs/b/LATEST", "runs/a/baton.json", "runs/a/checkpoints/step-2/weights"):
        storage.put(key, SMALL)

    assert storage.list_keys("") == [
        "runs/a/baton.json",
        "runs/a/checkpoints/step-2/weights",
        "runs/b/LATEST",
    ]
    assert storage.list_keys("runs/a/checkpoints/") == ["runs/a/checkpoints/step-2/weights"]
    assert storage.list_keys("runs/a/b") == ["runs/a/baton.json"]
    assert storage.list_keys("runs/c/") == []


def test_delete_removes_an_object_and_is_quiet_when_it_is_gone(
    storage: HubStorage, hub: FakeHub
) -> None:
    storage.put("runs/demo/weights", LARGE)
    storage.put("runs/demo/LATEST", SMALL)
    storage.delete("runs/demo/weights")
    commits = hub.commit_count()
    storage.delete("runs/demo/weights")
    storage.delete("runs/never/there")
    assert hub.commit_count() == commits
    assert storage.list_keys("") == ["runs/demo/LATEST"]


@pytest.mark.parametrize("key", ["", "../outside", "runs//a", ".gitattributes", "runs/a b"])
def test_invalid_keys_are_refused_before_the_hub_is_asked(
    storage: HubStorage, hub: FakeHub, key: str
) -> None:
    commits = hub.commit_count()
    for attempt in (
        lambda: storage.put(key, b"x"),
        lambda: storage.get(key),
        lambda: storage.delete(key),
        lambda: storage.conditional_put(key, b"x", expected_version=None),
    ):
        with pytest.raises(InvalidKeyError):
            attempt()
    assert hub.commit_count() == commits


# Conditional put


def test_a_conditional_put_writes_only_the_version_last_read(storage: HubStorage) -> None:
    first = storage.conditional_put(BATON, b"held by a", expected_version=None)
    found = storage.get_versioned(BATON)
    assert found is not None
    assert (found.data, found.version) == (b"held by a", first)

    with pytest.raises(VersionConflictError, match="expected no object"):
        storage.conditional_put(BATON, b"held by b", expected_version=None)
    second = storage.conditional_put(BATON, b"free", expected_version=first)
    with pytest.raises(VersionConflictError):
        storage.conditional_put(BATON, b"held by b", expected_version=first)
    assert storage.get(BATON) == b"free"
    assert second == sha256_bytes(b"free")
    with pytest.raises(VersionConflictError, match="found no object"):
        storage.conditional_put("runs/demo/other", b"x", expected_version=first)


def test_a_commit_to_another_run_is_not_a_conflict(
    storage: HubStorage, hub: FakeHub, clock: FakeClock
) -> None:
    """The Hub versions the whole repository. This store versions one object."""
    version = storage.conditional_put(BATON, b"held by a", expected_version=None)
    others = 0

    def another_run_saves(message: str) -> None:
        nonlocal others
        if message.startswith("conditional put") and others < 3:
            others += 1
            hub.before_commit = None
            hub.commit(
                add={f"runs/other/file-{others}": LARGE}, delete=[], parent=None, message="x"
            )
            hub.before_commit = another_run_saves

    hub.before_commit = another_run_saves
    before = clock.monotonic()
    assert storage.conditional_put(BATON, b"free", expected_version=version) == sha256_bytes(
        b"free"
    )
    assert others == 3, "the head moved three times under it"
    assert storage.get(BATON) == b"free"
    assert clock.monotonic() > before, "it waited between tries"


def test_a_change_to_the_object_itself_is_a_conflict(storage: HubStorage, hub: FakeHub) -> None:
    version = storage.conditional_put(BATON, b"free", expected_version=None)

    def rival_claims(message: str) -> None:
        if message.startswith("conditional put"):
            hub.before_commit = None
            hub.commit(add={BATON: b"held by b"}, delete=[], parent=None, message="rival")

    hub.before_commit = rival_claims
    with pytest.raises(VersionConflictError):
        storage.conditional_put(BATON, b"held by a", expected_version=version)
    assert storage.get(BATON) == b"held by b"


def test_running_out_of_time_is_a_store_failure_not_a_conflict(
    storage: HubStorage, hub: FakeHub, clock: FakeClock
) -> None:
    """The layers above read a conflict on LATEST as a takeover. This is not one."""
    version = storage.conditional_put(BATON, b"free", expected_version=None)
    moves = 0

    def the_head_never_rests(message: str) -> None:
        nonlocal moves
        if message.startswith("conditional put"):
            moves += 1
            hub.before_commit = None
            hub.commit(add={f"runs/other/file-{moves}": SMALL}, delete=[], parent=None, message="x")
            hub.before_commit = the_head_never_rests

    hub.before_commit = the_head_never_rests
    started = clock.monotonic()
    with pytest.raises(StorageError, match="could not be written within 60 seconds") as failure:
        storage.conditional_put(BATON, b"held by a", expected_version=version)
    assert not isinstance(failure.value, VersionConflictError)
    assert clock.monotonic() - started >= 60
    assert moves > 3
    assert storage.get(BATON) == b"free", "and nothing was written"


def test_a_write_that_landed_although_the_hub_reported_a_failure_is_recognised(
    clock: FakeClock,
) -> None:
    class LostAnswer(FakeHub):
        lose = True

        def commit(self, **arguments: Any) -> str:
            head = super().commit(**arguments)
            if self.lose and arguments["message"].startswith("conditional put"):
                self.lose = False
                raise HubError("the connection dropped after the commit was made")
            return head

    hub = LostAnswer()
    storage = HubStorage(hub, clock=clock, retry_seconds=60.0)
    assert storage.conditional_put(BATON, b"held by a", expected_version=None) == sha256_bytes(
        b"held by a"
    )
    assert storage.get(BATON) == b"held by a"
    assert hub.messages.count(f"conditional put {BATON}") == 1, "it was not written twice"


def test_a_hub_that_fails_for_a_while_is_tried_again(hub: FakeHub, clock: FakeClock) -> None:
    storage = HubStorage(hub, clock=clock, retry_seconds=60.0)
    failures = 0

    def unavailable(message: str) -> None:
        nonlocal failures
        if failures < 2:
            failures += 1
            raise HubError("503 Service Unavailable")

    hub.before_commit = unavailable
    storage.conditional_put(BATON, b"held by a", expected_version=None)
    assert failures == 2
    assert storage.get(BATON) == b"held by a"


def test_of_many_sessions_writing_at_once_exactly_one_succeeds(hub: FakeHub) -> None:
    writers = 12
    barrier = threading.Barrier(writers)
    won: list[int] = []
    lost: list[int] = []

    def claim(number: int) -> None:
        own = HubStorage(hub, clock=FakeClock(), retry_seconds=60.0)
        barrier.wait()
        try:
            own.conditional_put(BATON, f"held by {number}".encode(), expected_version=None)
        except VersionConflictError:
            lost.append(number)
        else:
            won.append(number)

    threads = [threading.Thread(target=claim, args=(number,)) for number in range(writers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert len(won) == 1
    assert len(lost) == writers - 1
    assert HubStorage(hub).get(BATON) == f"held by {won[0]}".encode()


# Squashing the history


def test_compacting_frees_what_deleted_objects_held_and_keeps_the_rest(
    storage: HubStorage, hub: FakeHub
) -> None:
    storage.put("runs/demo/old", LARGE)
    storage.put("runs/demo/new", LARGE + b"!")
    storage.put("runs/demo/LATEST", SMALL)
    storage.delete("runs/demo/old")
    assert storage.stored_bytes() == 2 * len(LARGE) + 1, "the deleted file still counts"
    head = hub.head()

    storage.compact()

    assert storage.stored_bytes() == len(LARGE) + 1
    assert hub.head() != head, "every commit id changed"
    assert hub.commit_count() == 1
    assert storage.list_keys("") == ["runs/demo/LATEST", "runs/demo/new"]
    assert storage.get("runs/demo/new") == LARGE + b"!"


def test_a_squash_the_hub_refuses_is_said_and_does_not_end_the_turn_in_an_error(
    storage: HubStorage, hub: FakeHub
) -> None:
    """A member's token may not be allowed to squash. Nobody has tried."""

    def refuse(message: str) -> None:
        raise HubError("403: this token may not rewrite the history")

    hub.squash = refuse  # type: ignore[method-assign]
    said: list[str] = []

    assert compact_store(storage, say=said.append) is False

    assert hub.squashes == 0
    assert len(said) == 1
    assert "not reclaimed" in said[0]
    assert "403" in said[0]


def test_a_store_that_cannot_be_measured_is_still_squashed(
    storage: HubStorage, hub: FakeHub
) -> None:
    storage.put("runs/demo/old", LARGE)
    storage.delete("runs/demo/old")

    def refuse() -> int:
        raise HubError("listing large files failed")

    hub.stored_bytes = refuse  # type: ignore[method-assign]
    said: list[str] = []

    assert compact_store(storage, say=said.append) is True

    assert hub.squashes == 1
    assert "an unknown amount" in said[0]


def test_a_local_folder_has_nothing_to_reclaim(tmp_path: Path) -> None:
    said: list[str] = []

    assert compact_store(LocalFolderStorage(tmp_path / "store"), say=said.append) is False

    assert said == []


def test_a_squash_under_a_read_or_a_write_is_survived(hub: FakeHub, clock: FakeClock) -> None:
    """Another member's turn ends and squashes the history while this one works."""

    class SquashedUnder(FakeHub):
        squash_before_read = 0
        squash_before_commit = 0

        def read(self, path: str, *, revision: str) -> bytes | None:
            if self.squash_before_read:
                self.squash_before_read -= 1
                self.squash("another member's turn ended")
            return super().read(path, revision=revision)

        def commit(self, **arguments: Any) -> str:
            if self.squash_before_commit and arguments["parent"] is not None:
                self.squash_before_commit -= 1
                self.squash("another member's turn ended")
            return super().commit(**arguments)

    hub = SquashedUnder()
    storage = HubStorage(hub, clock=clock, retry_seconds=60.0)
    version = storage.conditional_put(BATON, b"free", expected_version=None)

    hub.squash_before_read = 1
    assert storage.get(BATON) == b"free"
    hub.squash_before_read = 1
    found = storage.get_versioned(BATON)
    assert found is not None
    assert found.version == version

    # The parent it read no longer exists when it commits.
    hub.squash_before_commit = 1
    storage.conditional_put(BATON, b"held by a", expected_version=version)
    assert storage.get(BATON) == b"held by a"
    hub.squash_before_read = 1
    storage.conditional_put(BATON, b"free", expected_version=sha256_bytes(b"held by a"))
    assert storage.get(BATON) == b"free"
    assert hub.squashes == 4


# Several objects in one commit (storage.Batched)


def files_to_put(tmp_path: Path, contents: Mapping[str, bytes]) -> list[FileToPut]:
    items = []
    for number, (key, data) in enumerate(contents.items()):
        source = tmp_path / f"upload-{number}"
        source.write_bytes(data)
        items.append(FileToPut(key=key, source=source, sha256=sha256_bytes(data)))
    return items


GROUP = {
    "runs/demo/checkpoints/step-1/weights": LARGE,
    "runs/demo/checkpoints/step-1/optimizer": LARGE + b"!",
    "runs/demo/checkpoints/step-1/state.json": SMALL,
    "runs/demo/checkpoints/step-1/manifest.json": b'{"files": 3}',
}


def test_the_hub_store_takes_several_objects_in_one_step_and_a_folder_does_not(
    storage: HubStorage, tmp_path: Path
) -> None:
    assert isinstance(storage, Batched)
    assert not isinstance(LocalFolderStorage(tmp_path / "store"), Batched)
    assert not isinstance(ReadOnlyStorage(storage, writable_prefix="runs/demo/results/"), Batched)


def test_several_files_go_in_one_commit_and_each_is_verified(
    storage: HubStorage, hub: FakeHub, tmp_path: Path
) -> None:
    before = len(hub.messages)

    storage.put_files(files_to_put(tmp_path, GROUP))

    assert len(hub.messages) == before + 1, "one commit for the four of them"
    assert storage.list_keys("runs/demo/") == sorted(GROUP)
    for key, data in GROUP.items():
        assert storage.get(key, sha256=sha256_bytes(data)) == data

    storage.put_files([])
    assert len(hub.messages) == before + 1, "nothing to store is no commit"


@pytest.mark.parametrize("fault", ["damaged", "not-listed", "no-checksum-reported"])
def test_if_one_of_several_files_was_not_stored_as_meant_none_is_kept(
    clock: FakeClock, tmp_path: Path, fault: str
) -> None:
    """All or none, and not because a commit is: the Hub is asked about every file."""
    bad = "runs/demo/checkpoints/step-1/optimizer"

    class Faulty(FakeHub):
        def commit(self, **arguments: Any) -> str:
            head = super().commit(**arguments)
            if arguments["message"].startswith("put 4 objects"):
                if fault == "damaged":
                    self.corrupt(bad)
                elif fault == "not-listed":
                    self.forget(bad)
                else:
                    self.report_sha256 = False
            return head

    hub = Faulty()
    storage = HubStorage(hub, clock=clock, retry_seconds=60.0)
    storage.put("runs/demo/LATEST", SMALL)

    with pytest.raises(StorageChecksumError, match="none of the 4 objects was kept") as refusal:
        storage.put_files(files_to_put(tmp_path, GROUP))

    assert bad in str(refusal.value)
    assert storage.list_keys("runs/demo/") == ["runs/demo/LATEST"]


def test_a_commit_of_several_files_that_the_hub_refuses_stores_none(
    storage: HubStorage, hub: FakeHub, tmp_path: Path
) -> None:
    def refuse(message: str) -> None:
        raise HubError("503: try again later")

    hub.before_commit = refuse
    with pytest.raises(StorageError, match="503"):
        storage.put_files(files_to_put(tmp_path, GROUP))
    hub.before_commit = None

    assert storage.list_keys("runs/demo/") == []


def test_the_same_key_twice_and_an_invalid_key_are_refused_before_the_hub_is_asked(
    storage: HubStorage, hub: FakeHub, tmp_path: Path
) -> None:
    twice = files_to_put(tmp_path, {"runs/demo/a": SMALL}) * 2
    with pytest.raises(InvalidKeyError, match="twice"):
        storage.put_files(twice)
    with pytest.raises(InvalidKeyError):
        storage.put_files(files_to_put(tmp_path, {"runs/../outside": SMALL}))
    with pytest.raises(InvalidKeyError):
        storage.delete_many(["runs/demo/a", "/absolute"])
    assert hub.messages == []


def test_several_objects_are_removed_in_one_commit_and_a_missing_one_is_no_error(
    storage: HubStorage, hub: FakeHub, tmp_path: Path
) -> None:
    storage.put_files(files_to_put(tmp_path, GROUP))
    storage.put("runs/demo/LATEST", SMALL)
    before = len(hub.messages)

    storage.delete_many([*GROUP, "runs/demo/checkpoints/step-1/never-stored"])

    assert len(hub.messages) == before + 1, "one commit for the four of them"
    assert storage.list_keys("runs/demo/") == ["runs/demo/LATEST"]

    storage.delete_many(list(GROUP))
    storage.delete_many([])
    assert len(hub.messages) == before + 1, "nothing left to remove is no commit"


def test_a_delete_that_spans_a_folder_and_one_under_it_names_each_file_once(
    storage: HubStorage, hub: FakeHub, tmp_path: Path
) -> None:
    """A folder's listing holds the folders under it, so a key there is listed twice.

    Removing a whole run does this: LATEST lies in the run's folder and the
    checkpoint's files in a folder under it.
    """
    storage.put_files(files_to_put(tmp_path, GROUP))
    storage.put("runs/demo/LATEST", SMALL)
    before = len(hub.messages)
    keys = storage.list_keys("runs/demo/")
    assert "runs/demo/LATEST" in keys
    assert set(GROUP) < set(keys)

    storage.delete_many(keys)

    assert len(hub.messages) == before + 1, "one commit, each file named once"
    assert storage.list_keys("runs/demo/") == []


def test_objects_another_session_removed_in_the_same_moment_are_no_error(
    storage: HubStorage, hub: FakeHub, tmp_path: Path
) -> None:
    """Two sessions' retention meet. The stand-in fails a commit that removes a missing file."""
    storage.put_files(files_to_put(tmp_path, GROUP))
    first = next(iter(GROUP))

    def another_session(message: str) -> None:
        if message.startswith("delete 4 objects"):
            hub.before_commit = None
            hub.commit(add={}, delete=[first], parent=None, message="the other session")

    hub.before_commit = another_session
    storage.delete_many(list(GROUP))

    assert storage.list_keys("runs/demo/") == []
    assert hub.messages[-1].startswith("delete 3 objects")


def test_objects_the_hub_will_not_remove_are_a_store_failure(
    storage: HubStorage, hub: FakeHub, tmp_path: Path
) -> None:
    storage.put_files(files_to_put(tmp_path, GROUP))

    def refuse(message: str) -> None:
        raise HubError("403: this token may not delete")

    hub.before_commit = refuse
    with pytest.raises(StorageError, match="403"):
        storage.delete_many(list(GROUP))
    hub.before_commit = None

    assert storage.list_keys("runs/demo/") == sorted(GROUP)


# A checkpoint is one commit (FR-RLY-01, FR-RLY-03, FR-RLY-04)


def checkpoint_commits(hub: FakeHub, since: int = 0) -> list[str]:
    """What each commit since then was, without the names of the objects."""
    kinds = []
    for message in hub.messages[since:]:
        words = message.split()
        if words[0] == "conditional":
            kinds.append(f"conditional put {words[2].rsplit('/', 1)[1]}")
        elif words[2:3] == ["objects,"]:
            kinds.append(" ".join(words[:3]).rstrip(","))
        else:
            kinds.append(f"{words[0]} {words[1].rsplit('/', 1)[1]}")
    return kinds


def test_a_checkpoint_is_one_commit_and_so_is_the_removal_of_an_old_one(
    make_trainer: TrainerFactory,
    tiny_config: Config,
    storage: HubStorage,
    hub: FakeHub,
    tmp_path: Path,
) -> None:
    trainer = make_trainer(tiny_config.with_overrides({"train.total_steps": 24}))
    seen = []
    for number in range(3):
        trainer.train(SegmentBudget(max_steps=3))
        before = len(hub.messages)
        result = publish_checkpoint(
            storage, "demo", trainer.snapshot(), epoch=1, scratch=tmp_path / "out", now=1.8e9
        )
        seen.append(checkpoint_commits(hub, before))
        assert len(result.deleted) == (1 if number == 2 else 0)

    assert seen == [
        ["put 4 objects", "conditional put LATEST"],
        ["put 4 objects", "conditional put LATEST"],
        ["put 4 objects", "conditional put LATEST", "delete 4 objects"],
    ]
    loaded = load_checkpoint(storage, "demo", scratch=tmp_path / "in")
    assert loaded is not None
    assert loaded.ref.step == 9
    assert not loaded.fallback


def test_a_checkpoint_the_hub_stored_wrongly_is_not_published_and_leaves_no_folder(
    make_trainer: TrainerFactory, tiny_config: Config, clock: FakeClock, tmp_path: Path
) -> None:
    """Safety rests on LATEST not naming the folder, and the folder is removed as well."""

    class LosesAFile(FakeHub):
        faulty = False

        def commit(self, **arguments: Any) -> str:
            head = super().commit(**arguments)
            if self.faulty and arguments["message"].startswith("put 4 objects"):
                self.forget(next(path for path in arguments["add"] if path.endswith("weights")))
            return head

    hub = LosesAFile()
    storage = HubStorage(hub, clock=clock, retry_seconds=60.0)
    trainer = make_trainer(tiny_config.with_overrides({"train.total_steps": 24}))

    def publish() -> PublishResult:
        return publish_checkpoint(
            storage, "demo", trainer.snapshot(), epoch=1, scratch=tmp_path / "out", now=1.8e9
        )

    trainer.train(SegmentBudget(max_steps=3))
    good = publish().ref
    trainer.train(SegmentBudget(max_steps=3))

    hub.faulty = True
    with pytest.raises(StorageChecksumError, match="does not list the object"):
        publish()
    hub.faulty = False

    latest = read_latest(storage, "demo")
    assert latest is not None
    assert latest[0].checkpoints == (good,)
    assert {key.split("/")[3] for key in storage.list_keys("runs/demo/checkpoints/")} == {
        good.directory
    }
    # The same step is published again once the Hub behaves.
    assert publish().ref.step == 6


# A whole relay on the Hub store


def test_a_relay_on_the_hub_store_matches_an_uninterrupted_run_and_reclaims_its_space(
    tmp_path: Path, tiny_config: Config
) -> None:
    """Four members take turns through the Hub store, with read-back claims.

    The run they produce is bit-identical to one trained without a break on a
    local folder, and after each turn the history is squashed, so the store
    holds only the checkpoints it still lists.
    """
    quick = tiny_config.with_overrides(
        {"train.total_steps": 24, "log.log_interval": 8, "eval.val_tokens": 2048}
    )
    hub = FakeHub()
    clock = FakeClock()
    said: list[str] = []

    def turn(store: Storage, account: str, run: str, **changes: Any) -> TurnResult:
        return run_turn(
            store,
            TurnRequest(
                config=quick, seed=0, account=account, burn_rate=0.0, hours=None, run=run, **changes
            ),
            cache_dir=tmp_path / "cache" / run,
            scratch=tmp_path / "scratch",
            clock=clock,
            code=CLEAN_CODE,
            metrics=ListSink(),
            torch_version=torch.__version__,
            code_differs=lambda old, new: False,
            repository=tmp_path,
            say=said.append,
        )

    relay_store = HubStorage(hub, clock=clock, retry_seconds=60.0)
    commits_of_turn = {}
    for number, member in enumerate("abcd", start=1):
        started = clock.now()
        before = len(hub.messages)
        result = turn(relay_store, f"member-{member}", "relay", max_steps=6)
        commits_of_turn[number] = checkpoint_commits(hub, before)
        assert result.complete is (number == 4)
        assert clock.now() - started >= 15, "the claim was confirmed by reading it back"
        assert hub.squashes == number, "the history is squashed when the turn is over"
        assert hub.commit_count() == 1

    # Every commit of the third turn, which saves one checkpoint and removes
    # one. Five belong to the checkpoint; the other six are the turn's own.
    assert commits_of_turn[3] == [
        "conditional put baton.json",  # the claim
        "conditional put LATEST",  # the epoch is raised
        "conditional put baton.json",  # the segment is opened
        "put 4 objects",  # the checkpoint
        "conditional put LATEST",  # the checkpoint
        "delete 4 objects",  # the checkpoint: the one no longer kept
        "conditional put baton.json",  # the checkpoint: the heartbeat
        "put segment-e0003.jsonl",  # the checkpoint: the metrics
        "conditional put baton.json",  # the release
        "conditional put runlog.jsonl",
        "conditional put baton.json",  # the run-log line is settled
    ]

    # Each checkpoint was one commit, and each removal of an old one was one.
    kinds = checkpoint_commits(hub)
    assert kinds.count("put 4 objects") == 4
    assert kinds.count("delete 4 objects") == 2
    one_at_a_time = ("put runs/relay/checkpoints/", "delete runs/relay/checkpoints/")
    assert not [message for message in hub.messages if message.startswith(one_at_a_time)], (
        "nothing of a checkpoint went up or was removed one object at a time"
    )

    lines = read_run_log(relay_store, "relay")
    assert [(line.start_step, line.end_step) for line in lines] == [
        (0, 6),
        (6, 12),
        (12, 18),
        (18, 24),
    ]
    baton = read_baton(relay_store, "relay")
    assert baton is not None
    assert baton[0].state == "complete"
    assert sum("history was squashed" in text for text in said) == 4

    # The store holds what LATEST lists and nothing of what retention deleted.
    latest = read_latest(relay_store, "relay")
    assert latest is not None
    assert [ref.step for ref in latest[0].checkpoints] == [24, 18]
    folders = {key.split("/")[3] for key in relay_store.list_keys("runs/relay/checkpoints/")}
    assert folders == {"step-000000018-e0003", "step-000000024-e0004"}
    sizes = [len(relay_store.get(key)) for key in relay_store.list_keys("")]
    assert relay_store.stored_bytes() == sum(size for size in sizes if size >= LARGE_FILE_BYTES)

    whole_store = LocalFolderStorage(tmp_path / "local-store")
    assert turn(whole_store, "member-a", "whole").complete
    relayed = load_checkpoint(relay_store, "relay", scratch=tmp_path / "read-a")
    whole = load_checkpoint(whole_store, "whole", scratch=tmp_path / "read-b")
    assert relayed is not None
    assert whole is not None
    assert relayed.snapshot.state == whole.snapshot.state
    for mine, theirs in (
        (relayed.snapshot.weights, whole.snapshot.weights),
        (relayed.snapshot.optimizer, whole.snapshot.optimizer),
    ):
        assert mine.keys() == theirs.keys()
        for name, value in mine.items():
            assert torch.equal(value, theirs[name]), name
