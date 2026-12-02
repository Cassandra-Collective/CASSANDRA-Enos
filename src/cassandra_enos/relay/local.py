"""The local-folder backend of the storage interface (FR-RLY-13).

It keeps each object as a file under one folder. It serves the tests, the
relay acceptance test on a CPU, and anyone who wants to try a relay on one
machine. The team's store is a Hugging Face repository behind the same
interface.

Two modes:

- ``atomic=True`` (the default). A conditional put holds an operating-system
  file lock while it compares and writes, so of two simultaneous conditional
  puts at most one succeeds. The system releases the lock if the process
  dies, so a crash never leaves the store locked.
- ``atomic=False``. A conditional put compares, then writes, with nothing held
  in between. This is how a folder behaves that cannot lock, such as a shared
  mounted Drive: two writers can both pass the comparison and both write. The
  relay layer must then confirm a claim by reading it back (FR-RLY-06).

An object's version is the SHA-256 of its content. Equal content therefore
means equal version, which is harmless for the objects that use versions: the
baton, the run log and LATEST never return to an earlier content.

The lock is held only inside one folder on one machine. It says nothing
about two machines that mount the same network folder.
"""

import contextlib
import os
import shutil
import sys
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

from cassandra_enos.relay.storage import (
    ObjectNotFoundError,
    StorageChecksumError,
    StorageError,
    VersionConflictError,
    Versioned,
    sha256_bytes,
    sha256_file,
    validate_key,
    validate_prefix,
)

_TEMP_DIR = ".enos-tmp"
_LOCK_DIR = ".enos-locks"
_LOCK_TIMEOUT_SECONDS = 30.0
_LOCK_POLL_SECONDS = 0.005
# Windows refuses to replace, read or delete a file another handle has open.
# Such a clash lasts as long as a small read, so it is retried briefly.
_BUSY_TRIES = 100
_BUSY_WAIT_SECONDS = 0.02

if sys.platform == "win32":
    import msvcrt

    def _try_lock(descriptor: int) -> bool:
        os.lseek(descriptor, 0, os.SEEK_SET)
        try:
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True

    def _unlock(descriptor: int) -> None:
        os.lseek(descriptor, 0, os.SEEK_SET)
        msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _try_lock(descriptor: int) -> bool:
        # flock, not lockf: a flock lock belongs to the open file, so two
        # threads of one process exclude each other as two processes do.
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        return True

    def _unlock(descriptor: int) -> None:
        fcntl.flock(descriptor, fcntl.LOCK_UN)


def _when_not_busy[T](action: Callable[[], T]) -> T:
    """Run ``action``, retrying while Windows reports the file as in use."""
    for attempt in range(_BUSY_TRIES):
        try:
            return action()
        except PermissionError:
            if os.name != "nt" or attempt == _BUSY_TRIES - 1:
                raise
            time.sleep(_BUSY_WAIT_SECONDS)
    raise AssertionError("unreachable")


class LocalFolderStorage:
    """A checkpoint store in the folder ``root``.

    ``before_conditional_write`` is for tests of the non-atomic mode: it is
    called with the key after the version comparison and before the write,
    which is where a rival writer can slip in.
    """

    def __init__(
        self,
        root: Path,
        *,
        atomic: bool = True,
        before_conditional_write: Callable[[str], None] | None = None,
    ) -> None:
        self._root = root
        self._atomic = atomic
        self._before_conditional_write = before_conditional_write
        root.mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        return self._root

    @property
    def atomic_conditional_put(self) -> bool:
        return self._atomic

    # Paths

    def _path(self, key: str) -> Path:
        return self._root.joinpath(*validate_key(key).split("/"))

    def _temp(self) -> Path:
        folder = self._root / _TEMP_DIR
        folder.mkdir(exist_ok=True)
        return folder / uuid.uuid4().hex

    def _publish(self, temp: Path, key: str, sha256: str) -> None:
        """Verify the temporary file, then make it visible under ``key`` in one step."""
        written = sha256_file(temp)
        if written != sha256:
            raise StorageChecksumError(
                f"{key}: what was written has SHA-256 {written}, expected {sha256}; "
                "nothing was stored"
            )
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        _when_not_busy(lambda: temp.replace(path))

    # Put

    def put(self, key: str, data: bytes) -> str:
        validate_key(key)
        sha256 = sha256_bytes(data)
        temp = self._temp()
        try:
            with temp.open("wb") as sink:
                sink.write(data)
                sink.flush()
                os.fsync(sink.fileno())
            self._publish(temp, key, sha256)
        finally:
            temp.unlink(missing_ok=True)
        return sha256

    def put_file(self, key: str, source: Path, *, sha256: str) -> None:
        validate_key(key)
        temp = self._temp()
        try:
            with source.open("rb") as reader, temp.open("wb") as sink:
                shutil.copyfileobj(reader, sink, 1 << 20)
                sink.flush()
                os.fsync(sink.fileno())
            self._publish(temp, key, sha256)
        finally:
            temp.unlink(missing_ok=True)

    # Get

    def _read(self, key: str) -> bytes:
        path = self._path(key)
        if path.is_dir():
            raise ObjectNotFoundError(f"no object is stored under {key!r}")
        try:
            return _when_not_busy(path.read_bytes)
        except FileNotFoundError as error:
            raise ObjectNotFoundError(f"no object is stored under {key!r}") from error

    def get(self, key: str, *, sha256: str | None = None) -> bytes:
        data = self._read(key)
        if sha256 is not None and sha256_bytes(data) != sha256:
            raise StorageChecksumError(
                f"{key}: stored content has SHA-256 {sha256_bytes(data)}, expected {sha256}"
            )
        return data

    def get_file(self, key: str, destination: Path, *, sha256: str) -> None:
        path = self._path(key)
        if not path.is_file():
            raise ObjectNotFoundError(f"no object is stored under {key!r}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(destination.name + ".partial")
        try:
            _when_not_busy(lambda: shutil.copyfile(path, partial))
            found = sha256_file(partial)
            if found != sha256:
                raise StorageChecksumError(
                    f"{key}: stored content has SHA-256 {found}, expected {sha256}"
                )
            partial.replace(destination)
        finally:
            partial.unlink(missing_ok=True)

    def get_versioned(self, key: str) -> Versioned | None:
        try:
            data = self._read(key)
        except ObjectNotFoundError:
            return None
        return Versioned(data=data, version=sha256_bytes(data))

    # List

    def list_keys(self, prefix: str) -> list[str]:
        validate_prefix(prefix)
        keys = []
        for folder, subfolders, files in os.walk(self._root):
            if Path(folder) == self._root:
                # The backend's own folders are not objects.
                subfolders[:] = [name for name in subfolders if not name.startswith(".")]
            relative = Path(folder).relative_to(self._root)
            for name in files:
                key = (relative / name).as_posix()
                if key.startswith(prefix):
                    keys.append(key)
        return sorted(keys)

    # Delete

    def delete(self, key: str) -> None:
        path = self._path(key)
        _when_not_busy(lambda: path.unlink(missing_ok=True))
        # Drop the folders the object leaves empty, so a listing shows no trace.
        for parent in path.parents:
            if parent == self._root:
                break
            try:
                parent.rmdir()
            except OSError:
                break

    # Conditional put

    @contextlib.contextmanager
    def _exclusive(self, key: str) -> Iterator[None]:
        folder = self._root / _LOCK_DIR
        folder.mkdir(exist_ok=True)
        descriptor = os.open(
            folder / f"{sha256_bytes(key.encode())[:32]}.lock", os.O_RDWR | os.O_CREAT
        )
        try:
            deadline = time.monotonic() + _LOCK_TIMEOUT_SECONDS
            while not _try_lock(descriptor):
                if time.monotonic() >= deadline:
                    raise StorageError(
                        f"could not lock {key!r} within {_LOCK_TIMEOUT_SECONDS:g} seconds"
                    )
                time.sleep(_LOCK_POLL_SECONDS)
            try:
                yield
            finally:
                _unlock(descriptor)
        finally:
            os.close(descriptor)

    def _require_version(self, key: str, expected_version: str | None) -> None:
        current = self.get_versioned(key)
        found = None if current is None else current.version
        if found != expected_version:
            raise VersionConflictError(
                f"{key}: expected "
                f"{'no object' if expected_version is None else 'version ' + expected_version[:12]}"
                f", found {'no object' if found is None else 'version ' + found[:12]}"
            )

    def conditional_put(self, key: str, data: bytes, *, expected_version: str | None) -> str:
        validate_key(key)
        if self._atomic:
            with self._exclusive(key):
                self._require_version(key, expected_version)
                return self.put(key, data)
        self._require_version(key, expected_version)
        if self._before_conditional_write is not None:
            self._before_conditional_write(key)
        return self.put(key, data)
