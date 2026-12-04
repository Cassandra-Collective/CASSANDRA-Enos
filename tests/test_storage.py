"""The storage interface and its local-folder backend (FR-RLY-03, FR-RLY-06, FR-RLY-13).

Most tests run against both modes of the backend: with an atomic conditional
write, and without one, as a shared mounted folder behaves.
"""

import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from cassandra_enos.relay import local
from cassandra_enos.relay.local import LocalFolderStorage
from cassandra_enos.relay.storage import (
    InvalidKeyError,
    ObjectNotFoundError,
    Storage,
    StorageChecksumError,
    VersionConflictError,
    sha256_bytes,
    sha256_file,
)

BATON = "runs/demo/baton.json"


@pytest.fixture(params=[True, False], ids=["atomic", "not-atomic"])
def storage(request: pytest.FixtureRequest, tmp_path: Path) -> LocalFolderStorage:
    return LocalFolderStorage(tmp_path / "store", atomic=request.param)


def test_the_local_backend_is_a_storage(tmp_path: Path) -> None:
    # The assignment is the test: the type checker refuses it if a method is
    # missing or has another signature.
    backend: Storage = LocalFolderStorage(tmp_path / "store")
    assert backend.atomic_conditional_put


# Put and Get


def test_what_is_put_is_what_get_returns(storage: LocalFolderStorage) -> None:
    checksum = storage.put("runs/demo/notes", b"hello")
    assert checksum == sha256_bytes(b"hello")
    assert storage.get("runs/demo/notes") == b"hello"
    assert storage.get("runs/demo/notes", sha256=checksum) == b"hello"

    storage.put("runs/demo/notes", b"replaced")
    assert storage.get("runs/demo/notes") == b"replaced"


def test_get_refuses_content_that_does_not_match_the_expected_checksum(
    storage: LocalFolderStorage,
) -> None:
    storage.put("runs/demo/notes", b"hello")
    with pytest.raises(StorageChecksumError, match="expected"):
        storage.get("runs/demo/notes", sha256=sha256_bytes(b"something else"))


def test_an_object_that_is_not_there_is_reported(
    storage: LocalFolderStorage, tmp_path: Path
) -> None:
    storage.put("runs/demo/checkpoints/step-1/weights", b"w")
    for key in ("runs/demo/missing", "runs/demo/checkpoints", "runs/other/notes"):
        with pytest.raises(ObjectNotFoundError):
            storage.get(key)
        assert storage.get_versioned(key) is None
        with pytest.raises(ObjectNotFoundError):
            storage.get_file(key, tmp_path / "out", sha256="0" * 64)
    assert not (tmp_path / "out").exists()


def test_put_file_verifies_the_checksum_before_anything_is_visible(
    storage: LocalFolderStorage, tmp_path: Path
) -> None:
    source = tmp_path / "weights"
    source.write_bytes(b"tensor bytes" * 1000)

    with pytest.raises(StorageChecksumError, match="nothing was stored"):
        storage.put_file("runs/demo/weights", source, sha256="0" * 64)
    assert storage.list_keys("") == []

    storage.put_file("runs/demo/weights", source, sha256=sha256_file(source))
    assert storage.get("runs/demo/weights") == source.read_bytes()

    # A later put that fails verification leaves the stored object as it was.
    other = tmp_path / "other"
    other.write_bytes(b"different")
    with pytest.raises(StorageChecksumError):
        storage.put_file("runs/demo/weights", other, sha256=sha256_file(source))
    assert storage.get("runs/demo/weights") == source.read_bytes()


def test_a_write_that_went_wrong_leaves_no_trace(
    storage: LocalFolderStorage, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Put verifies what reached the disk, not what it meant to write (FR-RLY-03)."""
    storage.put("runs/demo/notes", b"good")
    monkeypatch.setattr(local, "sha256_file", lambda path: "f" * 64)
    with pytest.raises(StorageChecksumError):
        storage.put("runs/demo/notes", b"damaged on the way")
    monkeypatch.undo()

    assert storage.get("runs/demo/notes") == b"good"
    assert storage.list_keys("") == ["runs/demo/notes"]
    assert list((storage.root / ".enos-tmp").iterdir()) == [], "no temporary file is left"


def test_get_file_writes_the_destination_only_when_the_checksum_matches(
    storage: LocalFolderStorage, tmp_path: Path
) -> None:
    storage.put("runs/demo/weights", b"tensor bytes")
    destination = tmp_path / "scratch" / "weights"

    with pytest.raises(StorageChecksumError):
        storage.get_file("runs/demo/weights", destination, sha256="0" * 64)
    assert not destination.exists()
    assert list(destination.parent.iterdir()) == [], "no partial file is left"

    storage.get_file("runs/demo/weights", destination, sha256=sha256_bytes(b"tensor bytes"))
    assert destination.read_bytes() == b"tensor bytes"


# List and Delete


def test_list_gives_the_sorted_keys_under_a_prefix(storage: LocalFolderStorage) -> None:
    for key in ("runs/b/LATEST", "runs/a/baton.json", "runs/a/checkpoints/step-2/weights"):
        storage.put(key, b"x")
    storage.conditional_put("runs/a/runlog.jsonl", b"x", expected_version=None)

    assert storage.list_keys("") == [
        "runs/a/baton.json",
        "runs/a/checkpoints/step-2/weights",
        "runs/a/runlog.jsonl",
        "runs/b/LATEST",
    ], "the backend's temporary and lock files are never listed"
    assert storage.list_keys("runs/a/checkpoints/") == ["runs/a/checkpoints/step-2/weights"]
    assert storage.list_keys("runs/a/b") == ["runs/a/baton.json"]
    assert storage.list_keys("runs/c/") == []


def test_delete_removes_an_object_and_is_quiet_when_it_is_gone(
    storage: LocalFolderStorage,
) -> None:
    storage.put("runs/demo/checkpoints/step-1/weights", b"w")
    storage.put("runs/demo/LATEST", b"l")

    storage.delete("runs/demo/checkpoints/step-1/weights")
    storage.delete("runs/demo/checkpoints/step-1/weights")
    assert storage.list_keys("") == ["runs/demo/LATEST"]
    assert not (storage.root / "runs" / "demo" / "checkpoints").exists()
    assert storage.get("runs/demo/LATEST") == b"l"


@pytest.mark.parametrize(
    "key",
    [
        "",
        "/runs/a",
        "runs//a",
        "../outside",
        "runs/../../outside",
        "runs/a/",
        "runs\\a",
        ".enos-tmp/x",
        "runs/.hidden",
        "runs/a b",
    ],
)
def test_keys_that_could_leave_the_store_or_hide_are_refused(
    storage: LocalFolderStorage, key: str, tmp_path: Path
) -> None:
    with pytest.raises(InvalidKeyError):
        storage.put(key, b"x")
    with pytest.raises(InvalidKeyError):
        storage.get(key)
    with pytest.raises(InvalidKeyError):
        storage.delete(key)
    with pytest.raises(InvalidKeyError):
        storage.conditional_put(key, b"x", expected_version=None)
    assert not (tmp_path / "outside").exists()


@pytest.mark.parametrize("prefix", ["../", "/runs", "runs/../..", ".enos-tmp"])
def test_prefixes_that_could_leave_the_store_are_refused(
    storage: LocalFolderStorage, prefix: str
) -> None:
    with pytest.raises(InvalidKeyError):
        storage.list_keys(prefix)


# Conditional put


def test_a_conditional_put_creates_only_what_does_not_exist(storage: LocalFolderStorage) -> None:
    version = storage.conditional_put(BATON, b"held by a", expected_version=None)
    found = storage.get_versioned(BATON)
    assert found is not None
    assert (found.data, found.version) == (b"held by a", version)

    with pytest.raises(VersionConflictError, match="expected no object"):
        storage.conditional_put(BATON, b"held by b", expected_version=None)
    assert storage.get(BATON) == b"held by a"


def test_a_conditional_put_replaces_only_the_version_last_read(
    storage: LocalFolderStorage,
) -> None:
    first = storage.conditional_put(BATON, b"held by a", expected_version=None)
    second = storage.conditional_put(BATON, b"free", expected_version=first)
    assert second != first

    # A writer still holding the first version is refused, and changes nothing.
    with pytest.raises(VersionConflictError):
        storage.conditional_put(BATON, b"held by b", expected_version=first)
    assert storage.get(BATON) == b"free"

    # So is a writer that expects an object which is not there.
    with pytest.raises(VersionConflictError, match="found no object"):
        storage.conditional_put("runs/demo/other", b"x", expected_version=first)
    assert storage.get_versioned("runs/demo/other") is None


@pytest.mark.parametrize("update", [False, True], ids=["create", "replace"])
def test_of_many_threads_writing_at_once_exactly_one_succeeds(tmp_path: Path, update: bool) -> None:
    """Sixteen writers, each with its own handle on the store, as accounts have (FR-RLY-06)."""
    root = tmp_path / "store"
    expected = LocalFolderStorage(root).put(BATON, b"free") if update else None
    writers = 16
    barrier = threading.Barrier(writers)
    won: list[int] = []
    lost: list[int] = []

    def claim(number: int) -> None:
        own = LocalFolderStorage(root)
        barrier.wait()
        try:
            own.conditional_put(BATON, f"held by {number}".encode(), expected_version=expected)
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
    assert LocalFolderStorage(root).get(BATON) == f"held by {won[0]}".encode()


_CLAIM_SCRIPT = """
import sys, time
from pathlib import Path
from cassandra_enos.relay.local import LocalFolderStorage
from cassandra_enos.relay.storage import VersionConflictError

assert "torch" not in sys.modules, "the storage modules must not load PyTorch"
root, name = Path(sys.argv[1]), sys.argv[2]
storage = LocalFolderStorage(root / "store")
(root / f"ready-{name}").touch()
while not (root / "go").exists():
    time.sleep(0.001)
try:
    storage.conditional_put("runs/demo/baton.json", name.encode(), expected_version=None)
except VersionConflictError:
    print("lost")
else:
    print("won")
"""


def test_of_several_processes_claiming_at_once_exactly_one_succeeds(tmp_path: Path) -> None:
    """Separate processes, as separate Colab sessions are (FR-RLY-06)."""
    names = [f"member-{letter}" for letter in "abcd"]
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", _CLAIM_SCRIPT, str(tmp_path), name],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for name in names
    ]
    # Release them together, once every one of them is waiting.
    give_up = time.monotonic() + 120
    while not all((tmp_path / f"ready-{name}").exists() for name in names):
        assert all(process.poll() is None for process in processes), "a claimer died early"
        assert time.monotonic() < give_up, "the claimers never became ready"
        time.sleep(0.01)
    (tmp_path / "go").touch()

    results = {}
    for name, process in zip(names, processes, strict=True):
        out, err = process.communicate(timeout=120)
        assert process.returncode == 0, err
        results[name] = out.strip()

    winners = [name for name, result in results.items() if result == "won"]
    assert len(winners) == 1, results
    assert sorted(results.values()) == ["lost", "lost", "lost", "won"]
    assert LocalFolderStorage(tmp_path / "store").get(BATON) == winners[0].encode()


def test_without_an_atomic_write_two_writers_can_both_succeed(tmp_path: Path) -> None:
    """The documented limit of a folder that cannot lock (FR-RLY-06).

    The second writer lands between the first writer's comparison and its
    write. Both are told they succeeded. Reading the object back is the only
    way either can learn who holds it, which is what the baton does.
    """
    root = tmp_path / "store"
    second = LocalFolderStorage(root, atomic=False)
    outcome: dict[str, str] = {}

    def rival_writes(key: str) -> None:
        outcome["second"] = second.conditional_put(key, b"held by b", expected_version=None)

    first = LocalFolderStorage(root, atomic=False, before_conditional_write=rival_writes)
    assert not first.atomic_conditional_put

    outcome["first"] = first.conditional_put(BATON, b"held by a", expected_version=None)

    assert set(outcome) == {"first", "second"}, "neither writer was refused"
    assert first.get(BATON) == b"held by a", "the later write is the one that stays"
    read_back = second.get_versioned(BATON)
    assert read_back is not None
    assert read_back.version != outcome["second"], "a read-back shows b that it lost"


def test_with_an_atomic_write_nothing_can_land_between_compare_and_write(
    tmp_path: Path,
) -> None:
    def never(key: str) -> None:
        raise AssertionError("the atomic mode has no gap to call this in")

    storage = LocalFolderStorage(tmp_path / "store", before_conditional_write=never)
    storage.conditional_put(BATON, b"held by a", expected_version=None)
    assert storage.get(BATON) == b"held by a"
