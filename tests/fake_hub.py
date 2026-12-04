"""A stand-in for a Hugging Face repository, in memory.

It implements the ``Hub`` port of ``cassandra_enos.relay.hub`` the way the
documentation and the library's source say the real service behaves. Every
behaviour it has is an assumption about that service. They are listed here.
``enos relay check-store`` tries 4 and 5 on the real repository, and 6 and
7 when it is asked to squash. It tries 1 only in a round of its two-writer
race in which both writers read before either wrote, and it cannot tell
such a round from another. It does not try 2, 3, 8 or 9: the store does not
depend on 8 or 9, treats any failure under 2 as "read again", and after a
commit of several files asks about each file, so that it does not lean on 3.
``docs/CHECKPOINT_STORE.md`` says the same for a member:

1. A commit that names a parent is refused unless the head is that parent.
2. A commit that names a parent which no longer exists is refused.
3. A commit is all or nothing.
4. A file above a size threshold is kept in large-file storage, and the Hub
   reports its SHA-256. A smaller file is a plain git file with a blob id.
5. A read straight after a commit sees that commit.
6. A squash keeps the current files and changes every commit id. A read that
   names an old commit then fails.
7. A deleted large file keeps counting towards stored bytes until a squash.
8. A new repository is not empty: it holds a ``.gitattributes``.
9. A commit that changes nothing makes no new commit.
"""

import hashlib
import itertools
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from cassandra_enos.relay.hub import (
    HubConflictError,
    HubError,
    HubFile,
    HubRevisionGoneError,
    git_blob_id,
)

# Files of at least this many bytes go to large-file storage. The real
# threshold is the Hub's own; only its existence matters here.
LARGE_FILE_BYTES = 1024


class FakeHub:
    """One branch of one repository.

    ``before_commit`` is called with the commit's message before every
    commit, outside the lock. It can raise, as a failing service would, or
    commit something itself, as another session would at that moment.
    """

    def __init__(self, *, private: bool = True) -> None:
        self._lock = threading.RLock()
        self._ids = itertools.count(1)
        self._commits: dict[str, dict[str, bytes]] = {}
        self._head = self._new_commit({".gitattributes": b"* text=auto\n"})
        # SHA-256 of every large file ever stored and not yet reclaimed.
        self._large: dict[str, int] = {}
        self._private = private
        self.before_commit: Callable[[str], None] | None = None
        self.report_sha256 = True
        self.messages: list[str] = []
        self.squashes = 0

    def _new_commit(self, files: dict[str, bytes]) -> str:
        commit = hashlib.sha1(f"commit {next(self._ids)}".encode(), usedforsecurity=False)
        self._commits[commit.hexdigest()] = files
        return commit.hexdigest()

    def _at(self, revision: str) -> dict[str, bytes]:
        try:
            return self._commits[revision]
        except KeyError:
            raise HubRevisionGoneError(f"commit {revision[:12]} no longer exists") from None

    def _describe(self, path: str, data: bytes) -> HubFile:
        large = len(data) >= LARGE_FILE_BYTES
        return HubFile(
            path=path,
            size=len(data),
            blob_id=git_blob_id(b"pointer " + data[:16] if large else data),
            sha256=hashlib.sha256(data).hexdigest() if large and self.report_sha256 else None,
        )

    # The port

    def head(self) -> str:
        with self._lock:
            return self._head

    def info(self, path: str, *, revision: str) -> HubFile | None:
        with self._lock:
            files = self._at(revision)
            return self._describe(path, files[path]) if path in files else None

    def read(self, path: str, *, revision: str) -> bytes | None:
        with self._lock:
            return self._at(revision).get(path)

    def download(self, path: str, destination: Path, *, revision: str) -> bool:
        data = self.read(path, revision=revision)
        if data is None:
            return False
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        return True

    def files(self, folder: str, *, revision: str) -> list[HubFile]:
        with self._lock:
            prefix = f"{folder}/" if folder else ""
            return [
                self._describe(path, data)
                for path, data in sorted(self._at(revision).items())
                if path.startswith(prefix)
            ]

    def commit(
        self,
        *,
        add: Mapping[str, bytes | Path],
        delete: Sequence[str],
        parent: str | None,
        message: str,
    ) -> str:
        # Large files are uploaded before the commit is made.
        contents = {
            path: content if isinstance(content, bytes) else content.read_bytes()
            for path, content in add.items()
        }
        if self.before_commit is not None:
            self.before_commit(message)
        with self._lock:
            if parent is not None and parent != self._head:
                raise HubConflictError(f"{message}: the head is no longer {parent[:12]}")
            files = dict(self._commits[self._head])
            missing = [path for path in delete if path not in files]
            if missing:
                raise HubError(f"{message}: {missing[0]} does not exist")
            changed = dict(files)
            changed.update(contents)
            for path in delete:
                del changed[path]
            if changed == files:
                return self._head
            for data in contents.values():
                if len(data) >= LARGE_FILE_BYTES:
                    self._large[hashlib.sha256(data).hexdigest()] = len(data)
            self._head = self._new_commit(changed)
            self.messages.append(message)
            return self._head

    def squash(self, message: str) -> None:
        with self._lock:
            files = self._commits[self._head]
            self._commits = {}
            self._head = self._new_commit(dict(files))
            kept = {
                hashlib.sha256(data).hexdigest()
                for data in files.values()
                if len(data) >= LARGE_FILE_BYTES
            }
            self._large = {sha: size for sha, size in self._large.items() if sha in kept}
            self.squashes += 1

    def stored_bytes(self) -> int:
        with self._lock:
            return sum(self._large.values())

    def is_private(self) -> bool:
        return self._private

    # For tests

    def commit_count(self) -> int:
        with self._lock:
            return len(self._commits)

    def corrupt(self, path: str) -> None:
        """Flip one byte of a stored file, with no commit: damage inside the service."""
        with self._lock:
            data = bytearray(self._commits[self._head][path])
            data[len(data) // 2] ^= 0xFF
            self._commits[self._head][path] = bytes(data)

    def forget(self, path: str) -> None:
        """Drop a stored file, with no commit: a commit that did not store all it was given."""
        with self._lock:
            del self._commits[self._head][path]

    def tamper(self, path: str, data: bytes) -> None:
        """Change a stored file behind the store's back, without a commit."""
        with self._lock:
            self._commits[self._head][path] = data
