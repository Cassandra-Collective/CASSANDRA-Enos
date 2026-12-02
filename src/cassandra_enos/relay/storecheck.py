"""Trying a checkpoint store before a run depends on it (OI-2, NFR-06).

The Hugging Face backend was written without access to the real repository.
What it assumes about the service is tested only against a stand-in.
``check_store`` tries each assumption on the store it is given and reports
what it found, one line per check. A member runs it once on Colab, as
``enos relay check-store``, before the acceptance test.

It works in a folder of its own, ``checks/<random>/``, and removes it at the
end. Nothing under ``runs/`` is read or written, with one exception a member
asks for explicitly: ``compact`` squashes the whole repository's history.

It uses only the storage interface, so it runs on the local-folder backend
too, which is how it is tested.
"""

import os
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from cassandra_enos.clock import Clock
from cassandra_enos.relay.storage import (
    Batched,
    FileToPut,
    Reclaimable,
    Storage,
    StorageChecksumError,
    StorageError,
    VersionConflictError,
    sha256_bytes,
    sha256_file,
)

_SMALL = b'{"written by": "enos relay check-store"}\n'
# Far below any size at which a service moves a file to large-file storage.
_SMALL_FILE_BYTES = 4096
_GIB = float(1 << 30)


@dataclass(frozen=True)
class Check:
    name: str
    # True or False for a check that can fail. None for a measurement.
    passed: bool | None
    detail: str = ""


@dataclass(frozen=True)
class StoreReport:
    checks: tuple[Check, ...]

    @property
    def ok(self) -> bool:
        return all(check.passed is not False for check in self.checks)

    def lines(self) -> list[str]:
        marks = {True: "PASS", False: "FAIL", None: "INFO"}
        return [
            f"{marks[check.passed]}  {check.name}" + (f": {check.detail}" if check.detail else "")
            for check in self.checks
        ]


def check_store(
    storage: Storage,
    *,
    scratch: Path,
    clock: Clock,
    size_bytes: int = 64 << 20,
    races: int = 5,
    compact: bool = False,
) -> StoreReport:
    """Try the store and report. Never raises for a failing check.

    ``size_bytes`` is the size of the file uploaded to measure speed.
    ``races`` is how many times two writers are set against each other.
    ``compact`` also squashes the store's history, where the store has one.
    """
    prefix = f"checks/{uuid.uuid4().hex[:12]}"
    checks: list[Check] = []

    def attempt(name: str, action: Callable[[], str | None]) -> bool:
        """Run one check. A returned string fails it with that reason."""
        try:
            problem = action()
        except StorageError as error:
            checks.append(Check(name, False, f"{type(error).__name__}: {error}"))
            return False
        checks.append(Check(name, problem is None, problem or ""))
        return problem is None

    private = getattr(storage, "is_private", None)
    if private is not None:
        attempt(
            "the repository is private",
            lambda: None if private() else "it is public: anyone can read the checkpoints",
        )

    # The five operations.
    def small_object() -> str | None:
        if storage.put(f"{prefix}/small", _SMALL) != sha256_bytes(_SMALL):
            return "put returned another checksum than the content's"
        if storage.get(f"{prefix}/small", sha256=sha256_bytes(_SMALL)) != _SMALL:
            return "what was read is not what was written"
        return None

    def wrong_checksum() -> str | None:
        try:
            storage.get(f"{prefix}/small", sha256=sha256_bytes(b"something else"))
        except StorageChecksumError:
            return None
        return "a read with the wrong checksum was not refused"

    attempt("a small object is written, and read straight afterwards", small_object)
    attempt("a read with the wrong checksum is refused", wrong_checksum)
    attempt(
        "an object is listed under its prefix",
        lambda: (
            None
            if storage.list_keys(f"{prefix}/") == [f"{prefix}/small"]
            else f"the listing was {storage.list_keys(f'{prefix}/')}"
        ),
    )

    # The conditional write.
    def create_once() -> str | None:
        version = storage.conditional_put(f"{prefix}/baton", b"held by a", expected_version=None)
        try:
            storage.conditional_put(f"{prefix}/baton", b"held by b", expected_version=None)
        except VersionConflictError:
            pass
        else:
            return "a second writer was allowed to create the same object"
        found = storage.get_versioned(f"{prefix}/baton")
        if found is None or (found.data, found.version) != (b"held by a", version):
            return "the first writer's object did not survive"
        return None

    def stale_refused() -> str | None:
        found = storage.get_versioned(f"{prefix}/baton")
        if found is None:
            return "the object to replace is missing"
        storage.conditional_put(f"{prefix}/baton", b"free", expected_version=found.version)
        try:
            storage.conditional_put(f"{prefix}/baton", b"held by b", expected_version=found.version)
        except VersionConflictError:
            return None if storage.get(f"{prefix}/baton") == b"free" else "the object changed"
        return "a write that named a stale version was not refused"

    def race() -> str | None:
        for round_number in range(races):
            key = f"{prefix}/race-{round_number}"
            barrier = threading.Barrier(2)
            outcome: dict[str, str] = {}

            def claim(
                name: str,
                key: str = key,
                barrier: threading.Barrier = barrier,
                outcome: dict[str, str] = outcome,
            ) -> None:
                barrier.wait()
                try:
                    storage.conditional_put(key, name.encode(), expected_version=None)
                except VersionConflictError:
                    outcome[name] = "refused"
                except StorageError as error:
                    outcome[name] = f"failed: {error}"
                else:
                    outcome[name] = "won"

            threads = [threading.Thread(target=claim, args=(name,)) for name in ("a", "b")]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            if sorted(outcome.values()) != ["refused", "won"]:
                return f"round {round_number + 1}: {outcome}"
            winner = next(name for name, result in outcome.items() if result == "won")
            if storage.get(key) != winner.encode():
                return f"round {round_number + 1}: the winner's write is not what is stored"
        return None

    attempt("a conditional write creates an object only once", create_once)
    attempt("a conditional write that names a stale version is refused", stale_refused)
    attempt(f"of two writers at the same moment exactly one wins ({races} rounds)", race)

    # Files, on both sides of any large-file threshold.
    scratch.mkdir(parents=True, exist_ok=True)

    def file_round_trip(name: str, size: int) -> tuple[str | None, float, float]:
        source = scratch / f"{name}.upload"
        fetched = scratch / f"{name}.download"
        source.write_bytes(os.urandom(size))
        checksum = sha256_file(source)
        try:
            started = clock.monotonic()
            storage.put_file(f"{prefix}/{name}", source, sha256=checksum)
            uploaded = clock.monotonic() - started
            started = clock.monotonic()
            storage.get_file(f"{prefix}/{name}", fetched, sha256=checksum)
            downloaded = clock.monotonic() - started
            problem = None if sha256_file(fetched) == checksum else "the download differs"
            return problem, uploaded, downloaded
        finally:
            source.unlink(missing_ok=True)
            fetched.unlink(missing_ok=True)

    attempt(
        f"a small file ({_SMALL_FILE_BYTES:,} bytes) is stored from disk and verified",
        lambda: file_round_trip("small-file", _SMALL_FILE_BYTES)[0],
    )
    timing: dict[str, float] = {}

    def large_file() -> str | None:
        problem, timing["up"], timing["down"] = file_round_trip("large-file", size_bytes)
        return problem

    megabytes = size_bytes / 1e6
    if attempt(f"a large file ({megabytes:,.0f} MB) is stored from disk and verified", large_file):
        for direction, key in (("upload", "up"), ("download", "down")):
            seconds = timing[key]
            speed = (
                f"{megabytes / seconds:,.1f} MB per second" if seconds > 0 else "too fast to time"
            )
            checks.append(Check(f"{direction} speed", None, f"{seconds:.1f} seconds, {speed}"))

    # Several objects in one step: the way a checkpoint is stored and removed
    # on a store that has it. Run before the clean-up, which removes whatever
    # a failure here leaves behind.
    if isinstance(storage, Batched):
        group = [f"{prefix}/group/{name}" for name in ("first", "second", "third")]
        sizes = [_SMALL_FILE_BYTES, max(size_bytes // 4, _SMALL_FILE_BYTES), _SMALL_FILE_BYTES]
        sums: dict[str, str] = {}

        def stored_together() -> str | None:
            files = []
            try:
                for key, size in zip(group, sizes, strict=True):
                    source = scratch / f"{key.rsplit('/', 1)[1]}.upload"
                    source.write_bytes(os.urandom(size))
                    sums[key] = sha256_file(source)
                    files.append(FileToPut(key=key, source=source, sha256=sums[key]))
                storage.put_files(files)
            finally:
                for item in files:
                    item.source.unlink(missing_ok=True)
            if storage.list_keys(f"{prefix}/group/") != sorted(group):
                return f"the listing was {storage.list_keys(f'{prefix}/group/')}"
            fetched = scratch / "group.download"
            try:
                for key in group:
                    storage.get_file(key, fetched, sha256=sums[key])
            finally:
                fetched.unlink(missing_ok=True)
            return None

        def removed_together() -> str | None:
            # One of the names does not exist: that must not be an error.
            storage.delete_many([*group, f"{prefix}/group/never-stored"])
            left = storage.list_keys(f"{prefix}/group/")
            return f"{len(left)} object(s) were not removed" if left else None

        megabytes_together = sum(sizes) / 1e6
        if attempt(
            f"three files ({megabytes_together:,.1f} MB) are stored in one step and verified",
            stored_together,
        ):
            attempt("several objects are removed in one step", removed_together)

    # Delete, and leave nothing behind.
    def clean_up() -> str | None:
        for key in storage.list_keys(f"{prefix}/"):
            storage.delete(key)
        left = storage.list_keys(f"{prefix}/")
        return f"{len(left)} object(s) could not be deleted" if left else None

    attempt("objects are deleted, and the scratch folder is left empty", clean_up)

    # Space, and reclaiming it.
    if isinstance(storage, Reclaimable):

        def held(label: str) -> None:
            try:
                checks.append(
                    Check(
                        label,
                        None,
                        f"{storage.stored_bytes() / _GIB:.2f} GiB, old versions included",
                    )
                )
            except StorageError as error:
                checks.append(Check(label, False, str(error)))

        held("the store holds")
        if compact:

            def squash() -> str | None:
                before = storage.list_keys("")
                storage.compact()
                after = storage.list_keys("")
                return None if after == before else "objects changed when the history was squashed"

            if attempt("the history is squashed and every object is kept", squash):
                held("after the squash the store holds")
    return StoreReport(checks=tuple(checks))
