"""``enos relay check-store``: trying a store before a run depends on it (OI-2).

The check is run here against the local-folder backend and against the
stand-in Hub, and against stores that are broken on purpose, to show that it
notices. It has never run against the real repository: that is its job on
Colab.
"""

import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pytest

from cassandra_enos import cli
from cassandra_enos.clock import FakeClock
from cassandra_enos.relay.hf import HubStorage
from cassandra_enos.relay.hub import HubError
from cassandra_enos.relay.local import LocalFolderStorage
from cassandra_enos.relay.storage import FileToPut, Storage, StorageError
from cassandra_enos.relay.storecheck import StoreReport, check_store

from .conftest import TickingClock
from .fake_hub import FakeHub


def check(storage: Storage, tmp_path: Path, **options: object) -> StoreReport:
    arguments: dict[str, object] = {
        "scratch": tmp_path / "scratch",
        "clock": TickingClock(0.5),
        "size_bytes": 64 * 1024,
        "races": 3,
    }
    arguments.update(options)
    return check_store(storage, **arguments)  # type: ignore[arg-type]


def failed(report: StoreReport) -> list[str]:
    return [item.name for item in report.checks if item.passed is False]


def test_a_working_local_folder_passes_every_check(tmp_path: Path) -> None:
    storage = LocalFolderStorage(tmp_path / "store")
    storage.put("runs/g1-seed0/LATEST", b"a run that is already there")
    report = check(storage, tmp_path)

    assert report.ok, report.lines()
    names = [item.name for item in report.checks]
    assert names == [
        "a small object is written, and read straight afterwards",
        "a read with the wrong checksum is refused",
        "an object is listed under its prefix",
        "a conditional write creates an object only once",
        "a conditional write that names a stale version is refused",
        "of two writers at the same moment exactly one wins (3 rounds)",
        "a small file (4,096 bytes) is stored from disk and verified",
        "a large file (0 MB) is stored from disk and verified",
        "upload speed",
        "download speed",
        "objects are deleted, and the scratch folder is left empty",
    ]
    assert all(line.startswith(("PASS", "INFO")) for line in report.lines())
    # It worked in a folder of its own, removed it, and touched no run.
    assert storage.list_keys("") == ["runs/g1-seed0/LATEST"]
    assert list((tmp_path / "scratch").iterdir()) == []


def test_a_working_hub_store_passes_and_reports_its_space(tmp_path: Path) -> None:
    hub = FakeHub()
    storage = HubStorage(hub, clock=FakeClock(), retry_seconds=30.0)
    storage.put("runs/g1-seed0/LATEST", b"a run that is already there")
    report = check(storage, tmp_path, compact=True)

    assert report.ok, report.lines()
    names = [item.name for item in report.checks]
    assert names[0] == "the repository is private"
    assert names[-4:] == [
        "objects are deleted, and the scratch folder is left empty",
        "the store holds",
        "the history is squashed and every object is kept",
        "after the squash the store holds",
    ]
    held = {item.name: item for item in report.checks if "holds" in item.name}
    assert all(item.passed is None and "GiB" in item.detail for item in held.values())
    assert hub.squashes == 1
    assert hub.stored_bytes() == 0, "what the check uploaded and deleted no longer counts"
    assert storage.list_keys("") == ["runs/g1-seed0/LATEST"]

    # Without --compact the history is left alone.
    assert check(storage, tmp_path).ok
    assert hub.squashes == 1


def test_a_store_that_takes_several_objects_at_once_is_tried_that_way(tmp_path: Path) -> None:
    """A checkpoint goes up in one step on such a store, so the check tries one."""
    hub = FakeHub()
    storage = HubStorage(hub, clock=FakeClock(), retry_seconds=30.0)
    report = check(storage, tmp_path)

    assert report.ok, report.lines()
    names = [item.name for item in report.checks]
    together = names.index("three files (0.0 MB) are stored in one step and verified")
    assert names[together + 1] == "several objects are removed in one step"
    assert names[together + 2] == "objects are deleted, and the scratch folder is left empty"
    assert any(message.startswith("put 3 objects") for message in hub.messages)
    assert any(message.startswith("delete 3 objects") for message in hub.messages)
    assert storage.list_keys("") == []
    assert list((tmp_path / "scratch").iterdir()) == []


def test_a_store_that_loses_one_of_several_files_is_caught_and_leaves_nothing(
    tmp_path: Path,
) -> None:
    class LosesOne(FakeHub):
        def commit(
            self,
            *,
            add: Mapping[str, bytes | Path],
            delete: Sequence[str],
            parent: str | None,
            message: str,
        ) -> str:
            head = super().commit(add=add, delete=delete, parent=parent, message=message)
            if message.startswith("put 3 objects"):
                self.forget(next(path for path in add if path.endswith("second")))
            return head

    storage = HubStorage(LosesOne(), clock=FakeClock(), retry_seconds=30.0)
    report = check(storage, tmp_path)

    assert failed(report) == ["three files (0.0 MB) are stored in one step and verified"]
    assert "several objects are removed in one step" not in [item.name for item in report.checks]
    assert storage.list_keys("") == []
    assert list((tmp_path / "scratch").iterdir()) == []


def test_a_store_that_damages_one_of_several_files_after_checking_it_is_caught(
    tmp_path: Path,
) -> None:
    """The check reads each file back: the store's own check after a put is not enough."""
    hub = FakeHub()

    class DamagesLater(HubStorage):
        def put_files(self, files: Sequence[FileToPut]) -> None:
            super().put_files(files)
            hub.corrupt(files[1].key)

    storage = DamagesLater(hub, clock=FakeClock(), retry_seconds=30.0)
    report = check(storage, tmp_path)

    assert failed(report) == ["three files (0.0 MB) are stored in one step and verified"]
    assert storage.list_keys("") == []
    assert list((tmp_path / "scratch").iterdir()) == []


def test_a_store_that_does_not_remove_several_objects_is_caught(tmp_path: Path) -> None:
    class KeepsThem(HubStorage):
        def delete_many(self, keys: Sequence[str]) -> None:
            return None

    storage = KeepsThem(FakeHub(), clock=FakeClock(), retry_seconds=30.0)
    report = check(storage, tmp_path)

    assert failed(report) == ["several objects are removed in one step"]
    assert storage.list_keys("") == [], "the clean-up removed them one at a time"


def test_a_public_repository_is_reported(tmp_path: Path) -> None:
    report = check(HubStorage(FakeHub(private=False), clock=FakeClock()), tmp_path)
    assert failed(report) == ["the repository is private"]
    assert not report.ok
    assert "anyone can read the checkpoints" in "\n".join(report.lines())


def both_writers_meet_before_writing() -> Callable[[str], None]:
    """A hook that holds each racing writer until the other has also read.

    It is called with a commit message or a key just before a conditional
    write. Without it the outcome of a race would depend on timing. With it
    both writers have seen "no object" before either writes, every time.
    """
    together = threading.Barrier(2)

    def meet(text: str) -> None:
        if "/race-" in text and not text.startswith(("delete", "put ", "remove")):
            try:
                together.wait(timeout=10)
            except threading.BrokenBarrierError:
                together.reset()

    return meet


def test_a_hub_store_refuses_one_of_two_writers_that_both_saw_nothing(tmp_path: Path) -> None:
    hub = FakeHub()
    hub.before_commit = both_writers_meet_before_writing()
    report = check(HubStorage(hub, clock=FakeClock(), retry_seconds=30.0), tmp_path)
    assert report.ok, report.lines()


class IgnoresTheParent(FakeHub):
    """A service that accepts a commit whatever parent it names."""

    def commit(
        self,
        *,
        add: Mapping[str, bytes | Path],
        delete: Sequence[str],
        parent: str | None,
        message: str,
    ) -> str:
        return super().commit(add=add, delete=delete, parent=None, message=message)


def test_a_service_that_does_not_enforce_the_parent_commit_is_caught(tmp_path: Path) -> None:
    """The one thing nobody has seen the real service do: refuse a stale parent.

    Every check with one writer at a time passes on such a service. Only two
    writers at the same moment show it.
    """
    hub = IgnoresTheParent()
    hub.before_commit = both_writers_meet_before_writing()

    report = check(HubStorage(hub, clock=FakeClock(), retry_seconds=30.0), tmp_path, races=1)
    assert failed(report) == ["of two writers at the same moment exactly one wins (1 rounds)"]
    assert "'a': 'won'" in report.lines()[failed_index(report)]
    assert "'b': 'won'" in report.lines()[failed_index(report)]


def test_a_folder_that_cannot_lock_is_caught_the_same_way(tmp_path: Path) -> None:
    storage = LocalFolderStorage(
        tmp_path / "store",
        atomic=False,
        before_conditional_write=both_writers_meet_before_writing(),
    )
    report = check(storage, tmp_path, races=1)
    assert failed(report) == ["of two writers at the same moment exactly one wins (1 rounds)"]


def failed_index(report: StoreReport) -> int:
    return next(index for index, item in enumerate(report.checks) if item.passed is False)


class Corrupts(FakeHub):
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
            damaged[path] = data[:-1] + bytes([data[-1] ^ 0xFF]) if "large-file" in path else data
        return super().commit(add=damaged, delete=delete, parent=parent, message=message)


def test_a_store_that_damages_a_large_file_is_caught_and_the_check_goes_on(
    tmp_path: Path,
) -> None:
    report = check(HubStorage(Corrupts(), clock=FakeClock()), tmp_path)
    assert failed(report) == ["a large file (0 MB) is stored from disk and verified"]
    assert "nothing was stored" in "\n".join(report.lines())
    assert "upload speed" not in [item.name for item in report.checks]
    # The checks after it still ran, and it cleaned up after itself.
    assert report.checks[-1].name == "the store holds"
    assert list((tmp_path / "scratch").iterdir()) == []


def test_a_store_that_cannot_be_reached_fails_every_check_without_raising(
    tmp_path: Path,
) -> None:
    class Unreachable(FakeHub):
        def head(self) -> str:
            raise HubError("the Hub did not answer")

        def commit(self, **arguments: object) -> str:
            raise HubError("the Hub did not answer")

    report = check(HubStorage(Unreachable(), clock=FakeClock(), retry_seconds=5.0), tmp_path)
    assert not report.ok
    assert len(failed(report)) >= 8
    assert all(
        "the Hub did not answer" in item.detail for item in report.checks if item.passed is False
    )


def test_a_hub_store_without_the_right_to_squash_is_reported(tmp_path: Path) -> None:
    class NoSquash(FakeHub):
        def squash(self, message: str) -> None:
            raise HubError("403 Forbidden: this token may not rewrite history")

    report = check(HubStorage(NoSquash(), clock=FakeClock()), tmp_path, compact=True)
    assert failed(report) == ["the history is squashed and every object is kept"]
    assert "403 Forbidden" in "\n".join(report.lines())


def run(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    code = cli.main(list(args))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_the_command_prints_the_report_and_says_what_to_do(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    store = str(tmp_path / "store")
    scratch = str(tmp_path / "scratch")
    code, out, err = run(
        capsys,
        "relay", "check-store", "--store", store, "--scratch-dir", scratch,
        "--size-mb", "0.25", "--races", "2",
    )  # fmt: skip
    assert code == 0, err
    assert out.count("PASS") == 9
    assert "INFO  upload speed" in out
    assert "Every check passed. Paste this report to the team." in out
    assert "hub_conditional_write_atomic" not in out, "that advice is for the Hub store only"

    code, out, _ = run(capsys, "relay", "compact", "--store", store)
    assert code == 0
    assert "There is nothing to reclaim" in out


def test_a_hugging_face_store_is_named_and_stays_offline_here(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tests force the client library offline, so nothing can reach the Hub."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    storage = cli._open_store("hf:cassandra-collective/enos-checkpoints")
    assert isinstance(storage, HubStorage)
    assert not storage.atomic_conditional_put
    trusted = cli._open_store("hf:cassandra-collective/enos-checkpoints", hub_atomic=True)
    assert trusted.atomic_conditional_put
    assert isinstance(cli._open_store(f"local:{tmp_path}"), LocalFolderStorage)

    with pytest.raises(StorageError, match="offline mode is enabled"):
        storage.get("runs/g1-seed0/LATEST")

    for command in (["relay", "status", "--run", "g1-seed0"], ["relay", "compact"]):
        code, _, _ = run(capsys, *command, "--store", "hf:cassandra-collective/enos-checkpoints")
        assert code in (1, 2)
    code, out, _ = run(
        capsys,
        "relay", "check-store", "--store", "hf:cassandra-collective/enos-checkpoints",
        "--scratch-dir", str(tmp_path / "scratch"), "--size-mb", "0.01", "--races", "1",
    )  # fmt: skip
    assert code == 1
    assert "At least one check FAILED. Do not start a run on this store." in out
    assert "PASS" not in out
