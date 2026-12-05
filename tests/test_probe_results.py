"""The shape probe's results file in the store (FR-BEN, gate G0)."""

import json
from pathlib import Path
from typing import Any

import pytest

from cassandra_enos.accounts import AccountLabelError
from cassandra_enos.clock import FakeClock
from cassandra_enos.probe.results import (
    REQUIRED_FIELDS,
    RETRY_AFTER_SECONDS,
    ResultsError,
    ResultsFile,
    done_tasks,
    parse,
    results_key,
    to_json_line,
)
from cassandra_enos.relay.hf import HubStorage
from cassandra_enos.relay.hub import HubError
from cassandra_enos.relay.local import LocalFolderStorage
from cassandra_enos.relay.storage import StorageError, VersionConflictError, Versioned

from .fake_hub import FakeHub


def line(number: int, key: str = "cell/a", status: str = "fits", **more: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema": 1,
        "id": f"s1-{number:03d}",
        "session": "s1",
        "date": "2026-12-05T10:00:00Z",
        "kind": "cell",
        "key": key,
        "status": status,
        "purpose": "measure",
        "measurement": True,
        "account": "owner",
        "gpu_type": "L4",
        "gpu_name": "NVIDIA L4",
        "torch_version": "2.10.0+cu128",
        "code_commit": "c" * 40,
        "burn_rate": 2.0,
        "precision": "bf16",
        "session_seconds": 10.0 * number,
    }
    base.update(more)
    return base


class FlakyStorage:
    """A store that can be told to fail. Everything else goes to a real folder."""

    atomic_conditional_put = True

    def __init__(self, inner: LocalFolderStorage) -> None:
        self._inner = inner
        self.down = False
        self.conflicts = 0
        self.puts = 0
        self.reads = 0

    def get_versioned(self, key: str) -> Versioned | None:
        self.reads += 1
        if self.down:
            raise StorageError("the store cannot be reached")
        return self._inner.get_versioned(key)

    def conditional_put(self, key: str, data: bytes, *, expected_version: str | None) -> str:
        if self.down:
            raise StorageError("the store cannot be reached")
        if self.conflicts:
            self.conflicts -= 1
            raise VersionConflictError("someone else wrote")
        self.puts += 1
        return self._inner.conditional_put(key, data, expected_version=expected_version)


@pytest.fixture(params=[True, False], ids=["atomic", "read-back"])
def folder(request: pytest.FixtureRequest, tmp_path: Path) -> LocalFolderStorage:
    """Both kinds of local store: with an atomic conditional write and without."""
    return LocalFolderStorage(tmp_path / "store", atomic=request.param)


def problem(results: ResultsFile) -> str | None:
    """Why the store's copy is behind, read afresh each time."""
    return results.store_problem


def stored(storage: Any, name: str = "g0") -> list[dict[str, Any]]:
    found = storage.get_versioned(results_key(name))
    return [] if found is None else parse(found.data)


def test_a_line_goes_to_the_local_file_and_to_the_store(
    folder: LocalFolderStorage, tmp_path: Path
) -> None:
    results = ResultsFile(folder, "g0", tmp_path / "local" / "results.jsonl")
    assert results.load() == []
    results.append(line(1))
    results.append(line(2, key="cell/b", status="does_not_fit"))
    assert results.key == "probe/g0/results.jsonl"
    assert [entry["id"] for entry in stored(folder)] == ["s1-001", "s1-002"]
    assert parse(results.local.read_bytes()) == stored(folder)
    assert problem(results) is None
    # A new session, with an empty disk, reads the same lines back from the store.
    again = ResultsFile(folder, "g0", tmp_path / "other" / "results.jsonl")
    assert again.load() == stored(folder)
    assert parse(again.local.read_bytes()) == stored(folder)


def test_every_line_is_one_json_object_on_one_line(tmp_path: Path) -> None:
    folder = LocalFolderStorage(tmp_path / "store")
    results = ResultsFile(folder, "g0", tmp_path / "results.jsonl")
    results.append(line(1, result={"text": "two\nlines"}))
    results.append(line(2))
    raw = results.local.read_text(encoding="utf-8")
    assert raw.endswith("\n")
    assert len(raw.splitlines()) == 2
    for text in raw.splitlines():
        assert set(REQUIRED_FIELDS) <= set(json.loads(text))


def test_a_line_already_in_the_store_is_not_added_twice(tmp_path: Path) -> None:
    folder = LocalFolderStorage(tmp_path / "store")
    results = ResultsFile(folder, "g0", tmp_path / "results.jsonl")
    results.append(line(1))
    assert results.sync()
    assert results.sync()
    assert len(stored(folder)) == 1


def test_a_store_that_fails_never_loses_a_measured_line(tmp_path: Path) -> None:
    store = FlakyStorage(LocalFolderStorage(tmp_path / "store"))
    clock = FakeClock()
    results = ResultsFile(
        store,  # type: ignore[arg-type]
        "g0",
        tmp_path / "results.jsonl",
        clock=clock,
        retry_after_seconds=120.0,
    )
    results.load()
    results.append(line(1))
    store.down = True
    # The store is gone. The lines are kept locally and nothing is raised.
    results.append(line(2, key="cell/b"))
    results.append(line(3, key="cell/c"))
    assert "cannot be reached" in str(problem(results))
    assert [entry["id"] for entry in parse(results.local.read_bytes())] == [
        "s1-001",
        "s1-002",
        "s1-003",
    ]
    # A store that is down is left alone for a while: each try costs time on a
    # GPU that is paid for. Line 3 did not ask it again.
    reads = store.reads
    clock.advance(60.0)
    results.append(line(4, key="cell/d"))
    assert store.reads == reads
    # Asked for outright, the store is tried at once.
    assert not results.sync()
    assert store.reads == reads + 1
    # The store is back, and the wait is over: the next line takes every
    # waiting one with it.
    store.down = False
    clock.advance(120.0)
    results.append(line(5, key="cell/e"))
    assert problem(results) is None
    assert [entry["id"] for entry in stored(store)] == [
        "s1-001",
        "s1-002",
        "s1-003",
        "s1-004",
        "s1-005",
    ]


def test_a_lost_race_is_read_again_and_retried(tmp_path: Path) -> None:
    store = FlakyStorage(LocalFolderStorage(tmp_path / "store"))
    results = ResultsFile(store, "g0", tmp_path / "results.jsonl")  # type: ignore[arg-type]
    store.conflicts = 2
    results.append(line(1))
    assert problem(results) is None
    assert len(stored(store)) == 1
    # A store that refuses every time is reported, and the line is still local.
    store.conflicts = 100
    results.append(line(2))
    assert "kept changing" in str(problem(results))
    assert len(parse(results.local.read_bytes())) == 2


def test_loading_keeps_lines_only_the_local_file_has(tmp_path: Path) -> None:
    store = FlakyStorage(LocalFolderStorage(tmp_path / "store"))
    results = ResultsFile(store, "g0", tmp_path / "results.jsonl")  # type: ignore[arg-type]
    results.append(line(1))
    store.down = True
    results.append(line(2, key="cell/b"))
    store.down = False
    # The same runtime, the command run again: nothing waiting is thrown away.
    again = ResultsFile(store, "g0", tmp_path / "results.jsonl")  # type: ignore[arg-type]
    assert [entry["id"] for entry in again.load()] == ["s1-001", "s1-002"]
    assert [entry["id"] for entry in stored(store)] == ["s1-001", "s1-002"]


def test_the_results_file_in_the_hugging_face_store(tmp_path: Path) -> None:
    """The store of the real run, on its stand-in: a commit a line, and a Hub that fails."""
    hub = FakeHub()
    clock = FakeClock()
    store = HubStorage(hub, clock=clock, retry_seconds=30.0)
    results = ResultsFile(store, "g0", tmp_path / "results.jsonl", clock=clock)
    assert results.load() == []
    results.append(line(1))
    results.append(line(2, key="cell/b", status="does_not_fit"))
    assert problem(results) is None
    assert [entry["id"] for entry in stored(store)] == ["s1-001", "s1-002"]
    # One commit for each line, and nothing else written.
    assert hub.messages == ["conditional put probe/g0/results.jsonl"] * 2

    # The Hub fails every commit. After the store's own patience the line is
    # reported as waiting; nothing is raised, and the line is on local disk.
    def unavailable(message: str) -> None:
        raise HubError("503 Service Unavailable")

    hub.before_commit = unavailable
    before = clock.monotonic()
    results.append(line(3, key="cell/c"))
    assert "could not be written within 30 seconds" in str(problem(results))
    assert clock.monotonic() - before <= 60.0
    assert len(parse(results.local.read_bytes())) == 3
    assert len(stored(store)) == 2
    # While the store is left alone, a line costs no time at all.
    before = clock.monotonic()
    results.append(line(4, key="cell/d"))
    assert clock.monotonic() == before
    # The Hub is back, and the wait is over.
    hub.before_commit = None
    clock.advance(RETRY_AFTER_SECONDS)
    results.append(line(5, key="cell/e"))
    assert problem(results) is None
    assert [entry["id"] for entry in stored(store)] == [f"s1-00{n}" for n in range(1, 6)]
    # A new session, with an empty disk, reads every line back from the Hub.
    again = ResultsFile(store, "g0", tmp_path / "elsewhere" / "results.jsonl", clock=clock)
    assert [entry["id"] for entry in again.load()] == [f"s1-00{n}" for n in range(1, 6)]

    # A Hub that cannot even be read does not end a session either.
    def unreadable(path: str, *, revision: str) -> bytes | None:
        raise HubError("the connection was reset")

    hub.read = unreadable  # type: ignore[method-assign]
    clock.advance(RETRY_AFTER_SECONDS)
    results.append(line(6, key="cell/f"))
    assert "connection was reset" in str(problem(results))
    assert len(parse(results.local.read_bytes())) == 6


def test_a_probe_does_not_start_when_the_store_cannot_be_read(tmp_path: Path) -> None:
    store = FlakyStorage(LocalFolderStorage(tmp_path / "store"))
    store.down = True
    results = ResultsFile(store, "g0", tmp_path / "results.jsonl")  # type: ignore[arg-type]
    with pytest.raises(StorageError):
        results.load()


def test_an_email_address_never_reaches_the_file(tmp_path: Path) -> None:
    # As an account label it is refused outright.
    with pytest.raises(AccountLabelError):
        to_json_line(line(1, account="someone@example.com"))
    # Anywhere else, such as a path in an error message, it is taken out and
    # the line is kept: a measured line is not thrown away.
    text = to_json_line(line(1, output="File /home/someone@example.com/x.py failed"))
    assert "@" not in text
    assert "<address removed>" in text
    assert json.loads(text)["status"] == "fits"


def test_a_malformed_line_is_refused() -> None:
    incomplete = line(1)
    del incomplete["gpu_type"]
    with pytest.raises(ResultsError, match="gpu_type"):
        to_json_line(incomplete)
    with pytest.raises(ResultsError, match="unknown status"):
        to_json_line(line(1, status="maybe"))
    with pytest.raises(ResultsError, match="schema"):
        to_json_line(line(1, schema=2))
    with pytest.raises(ResultsError, match="true or false"):
        to_json_line(line(1, measurement="yes"))
    with pytest.raises(ValueError, match="Out of range"):
        to_json_line(line(1, result={"loss": float("nan")}))
    with pytest.raises(ResultsError, match="line 2"):
        parse(to_json_line(line(1)).encode() + b"\n{not json}\n")
    with pytest.raises(ResultsError, match="invalid probe name"):
        results_key("../elsewhere")


def test_a_rerun_skips_only_what_this_card_recorded_for_this_purpose() -> None:
    lines = [
        line(1, key="cell/a", status="fits"),
        line(2, key="cell/b", status="does_not_fit"),
        line(3, key="cell/c", status="error"),
        line(4, key="cell/a", gpu_type="A100"),
        line(5, key="cell/d", gpu_type="T4", purpose="smoke", measurement=False, precision="bf16"),
        line(6, key="cell/e", gpu_type="cpu", purpose="tiny", measurement=False, precision="fp32"),
        line(7, key="session", kind="session", status="ok"),
    ]
    on_l4 = done_tasks(lines, gpu_type="L4", purpose="measure", precision="bf16")
    # An error is tried again; a result that does not fit is a result.
    assert set(on_l4) == {"cell/a", "cell/b"}
    assert on_l4["cell/a"]["id"] == "s1-001"
    assert set(done_tasks(lines, gpu_type="A100", purpose="measure", precision="bf16")) == {
        "cell/a"
    }
    # A smoke run's line and a CPU trial's never stand in for a measurement.
    assert done_tasks(lines, gpu_type="T4", purpose="measure", precision="bf16") == {}
    assert set(done_tasks(lines, gpu_type="T4", purpose="smoke", precision="bf16")) == {"cell/d"}
    assert set(done_tasks(lines, gpu_type="cpu", purpose="tiny", precision="fp32")) == {"cell/e"}


def test_the_newest_line_of_a_task_decides() -> None:
    lines = [line(1, status="fits"), line(2, status="error")]
    assert done_tasks(lines, gpu_type="L4", purpose="measure", precision="bf16") == {}
    lines.append(line(3, status="does_not_fit"))
    done = done_tasks(lines, gpu_type="L4", purpose="measure", precision="bf16")
    assert done["cell/a"]["status"] == "does_not_fit"
    # "failed" is tried again as well: a first contact whose loss did not fall.
    lines.append(line(4, status="failed"))
    assert done_tasks(lines, gpu_type="L4", purpose="measure", precision="bf16") == {}
