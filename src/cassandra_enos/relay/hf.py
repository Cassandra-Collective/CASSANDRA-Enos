"""The checkpoint store on a Hugging Face repository (FR-RLY-13, OI-2).

``HubStorage`` implements the storage interface on top of a ``Hub``, the
small port in ``relay.hub``. Everything a session does to the repository is
a commit, and the repository has one head for all runs. Four things follow.

**Put writes in place, then verifies.** An object is committed under its
final name. The Hub's own record of it is then compared with the checksum
expected: the SHA-256 for a file in large-file storage, the git blob id for a
small one. An object that fails is deleted and the put is refused. A
checkpoint's objects go into a folder nothing refers to until LATEST is
switched, so being visible for a moment before verification harms nothing
(FR-RLY-03).

**A conditional put is per object, built on a per-repository check.** The
Hub can refuse a commit whose parent is no longer the head. Any commit moves
the head, including one to another run. So a refusal alone says nothing
about this object: the object is read again at the new head, and only if its
content changed is the caller told of a conflict. Otherwise the write is
tried again, for a limited time. Running out of time is a store failure, not
a conflict, because the layers above read a conflict on LATEST as a takeover.

**Several objects can go in one commit.** A checkpoint is four objects, and
the Hub advises several files per commit. ``put_files`` and ``delete_many``
are a second capability beside the five operations (``storage.Batched``).
The four objects of a checkpoint are one commit, verified one by one
afterwards, and removed together if any of them fails.

**Deleting does not free storage.** The Hub keeps old versions until the
history is squashed. ``compact`` does that. It is not one of the five
storage operations: it is a separate capability (``storage.Reclaimable``)
that only this backend has. A squash changes every commit id, so a read that
names a commit starts again from the new head.

An object's version is the SHA-256 of its content, as in the local backend.

Nothing here has run against the real service. ``atomic`` says whether a
baton claim may rely on the conditional put alone. It is false until
``enos relay check-store`` has passed on the real repository.
"""

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path

from cassandra_enos.clock import Clock, SystemClock
from cassandra_enos.relay.hub import (
    Hub,
    HubConflictError,
    HubError,
    HubFile,
    HubRevisionGoneError,
    git_blob_id,
)
from cassandra_enos.relay.storage import (
    FileToPut,
    InvalidKeyError,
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

# A read that names a commit is started again this many times if the history
# is squashed under it.
_PINNED_TRIES = 4
# A commit that removes several objects is tried again this many times when
# the Hub refuses it, each time with what is still there.
_DELETE_TRIES = 3
_FIRST_WAIT_SECONDS = 1.0
_LONGEST_WAIT_SECONDS = 30.0


def git_blob_id_of_file(path: Path) -> str:
    """The git blob id of a file's content, read in chunks."""
    digest = hashlib.sha1(b"blob %d\x00" % path.stat().st_size, usedforsecurity=False)
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


class HubStorage:
    """A checkpoint store on one branch of a Hub repository.

    ``retry_seconds`` bounds how long a conditional put keeps trying while
    other sessions' commits move the head.
    """

    def __init__(
        self,
        hub: Hub,
        *,
        atomic: bool = False,
        clock: Clock | None = None,
        retry_seconds: float = 300.0,
    ) -> None:
        self._hub = hub
        self._atomic = atomic
        self._clock: Clock = clock or SystemClock()
        self._retry_seconds = retry_seconds

    @property
    def atomic_conditional_put(self) -> bool:
        return self._atomic

    def _at_head[T](self, read: Callable[[str], T]) -> T:
        """Run a read against the head commit, again if that commit vanishes meanwhile."""
        for _ in range(_PINNED_TRIES):
            head = self._hub.head()
            try:
                return read(head)
            except HubRevisionGoneError:
                continue
        raise HubError("the repository's history was rewritten again and again during a read")

    # Put

    def _mismatch(self, key: str, *, sha256: str, blob_id: Callable[[], str]) -> str | None:
        """How the Hub's record of ``key`` differs from what was meant to be stored.

        None when it agrees. The Hub's record is compared, not the bytes: the
        object is not downloaded again.
        """
        found: HubFile | None = self._at_head(lambda head: self._hub.info(key, revision=head))
        if found is None:
            return "the Hub does not list the object after the commit"
        if found.sha256 is not None:
            matches = found.sha256 == sha256
            seen = f"SHA-256 {found.sha256}"
        else:
            # A small file is kept as a plain git file, and the Hub reports no
            # SHA-256 for it. Its git blob id says as much about its content.
            matches = found.blob_id == blob_id()
            seen = f"no SHA-256 and git blob id {found.blob_id}"
        return None if matches else f"the Hub reports {seen}, expected SHA-256 {sha256}"

    def _verify(self, key: str, *, sha256: str, blob_id: Callable[[], str]) -> None:
        """Refuse, and remove, an object the Hub did not store as it was meant."""
        problem = self._mismatch(key, sha256=sha256, blob_id=blob_id)
        if problem is None:
            return
        self.delete_many([key])
        raise StorageChecksumError(f"{key}: {problem}; nothing was stored")

    def put(self, key: str, data: bytes) -> str:
        validate_key(key)
        sha256 = sha256_bytes(data)
        self._hub.commit(add={key: data}, delete=[], parent=None, message=f"put {key}")
        self._verify(key, sha256=sha256, blob_id=lambda: git_blob_id(data))
        return sha256

    def put_file(self, key: str, source: Path, *, sha256: str) -> None:
        validate_key(key)
        self._hub.commit(add={key: source}, delete=[], parent=None, message=f"put {key}")
        self._verify(key, sha256=sha256, blob_id=lambda: git_blob_id_of_file(source))

    # Several objects in one commit (storage.Batched). Not one of the five operations.

    def put_files(self, files: Sequence[FileToPut]) -> None:
        if not files:
            return
        keys = [validate_key(item.key) for item in files]
        if len(set(keys)) != len(keys):
            raise InvalidKeyError(f"the same key is named twice among {keys}")
        self._hub.commit(
            add={item.key: item.source for item in files},
            delete=[],
            parent=None,
            message=f"put {len(files)} objects, {keys[0]} first",
        )
        problems = []
        for item in files:
            problem = self._mismatch(
                item.key,
                sha256=item.sha256,
                # Bound now: a lambda in a loop would see the last file.
                blob_id=lambda source=item.source: git_blob_id_of_file(source),  # type: ignore[misc]
            )
            if problem is not None:
                problems.append(f"{item.key}: {problem}")
        if not problems:
            return
        # All or none. Whatever of them the Hub does list goes again.
        left = ""
        try:
            self.delete_many(keys)
        except StorageError as error:
            left = f" They could not all be removed ({error})."
        raise StorageChecksumError(
            f"{'; '.join(problems)}; none of the {len(files)} objects was kept.{left}"
        )

    def _present(self, keys: set[str]) -> list[str]:
        """Which of ``keys`` the Hub lists at its head, from one listing per folder."""
        folders = sorted({key.rpartition("/")[0] for key in keys})

        def listing(head: str) -> list[str]:
            # A set: a folder's listing holds the folders under it, so a key in
            # a folder inside another of ``folders`` is listed more than once.
            return sorted(
                {
                    item.path
                    for folder in folders
                    for item in self._hub.files(folder, revision=head)
                    if item.path in keys
                }
            )

        return self._at_head(listing)

    def delete_many(self, keys: Sequence[str]) -> None:
        wanted = {validate_key(key) for key in keys}
        failure: HubError | None = None
        for _ in range(_DELETE_TRIES):
            # Only what is there is named: how the Hub treats a commit that
            # removes a missing file is not something to depend on.
            present = self._present(wanted)
            if not present:
                return
            try:
                self._hub.commit(
                    add={},
                    delete=present,
                    parent=None,
                    message=f"delete {len(present)} objects, {present[0]} first",
                )
            except HubError as error:
                # Another session may have removed some in the same moment.
                failure = error
            else:
                return
        if self._present(wanted):
            raise StorageError(
                f"{len(wanted)} objects could not be removed: {failure}"
            ) from failure

    # Get

    def _read(self, key: str) -> bytes:
        validate_key(key)
        data = self._at_head(lambda head: self._hub.read(key, revision=head))
        if data is None:
            raise ObjectNotFoundError(f"no object is stored under {key!r}")
        return data

    def get(self, key: str, *, sha256: str | None = None) -> bytes:
        data = self._read(key)
        if sha256 is not None and sha256_bytes(data) != sha256:
            raise StorageChecksumError(
                f"{key}: stored content has SHA-256 {sha256_bytes(data)}, expected {sha256}"
            )
        return data

    def get_file(self, key: str, destination: Path, *, sha256: str) -> None:
        validate_key(key)
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(destination.name + ".partial")
        try:
            if not self._at_head(lambda head: self._hub.download(key, partial, revision=head)):
                raise ObjectNotFoundError(f"no object is stored under {key!r}")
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
        folder = prefix.rpartition("/")[0]
        listed = self._at_head(lambda head: self._hub.files(folder, revision=head))
        keys = []
        for item in listed:
            if not item.path.startswith(prefix):
                continue
            try:
                # A repository also holds files that are not objects of the
                # store, such as the .gitattributes the Hub creates.
                keys.append(validate_key(item.path))
            except InvalidKeyError:
                continue
        return sorted(keys)

    # Delete

    def delete(self, key: str) -> None:
        validate_key(key)
        if self._at_head(lambda head: self._hub.info(key, revision=head)) is None:
            return
        try:
            self._hub.commit(add={}, delete=[key], parent=None, message=f"delete {key}")
        except HubError:
            # Another session may have removed it in the same moment.
            if self._at_head(lambda head: self._hub.info(key, revision=head)) is not None:
                raise

    # Conditional put

    def conditional_put(self, key: str, data: bytes, *, expected_version: str | None) -> str:
        validate_key(key)
        wanted = sha256_bytes(data)
        deadline = self._clock.monotonic() + self._retry_seconds
        wait = _FIRST_WAIT_SECONDS
        tried = False
        failure: HubError | None = None
        while True:
            try:
                head = self._hub.head()
                current = self._hub.read(key, revision=head)
            except HubRevisionGoneError:
                # Squashed between the two reads. Look again.
                current, head = None, None
            if head is not None:
                found = None if current is None else sha256_bytes(current)
                if tried and found == wanted:
                    # A write of ours that was reported as failed did land.
                    return wanted
                if found != expected_version:
                    raise VersionConflictError(
                        f"{key}: expected "
                        f"{'no object' if expected_version is None else expected_version[:12]}"
                        f", found {'no object' if found is None else found[:12]}"
                    )
                if found == wanted:
                    # The object already holds exactly these bytes.
                    return wanted
                try:
                    self._hub.commit(
                        add={key: data}, delete=[], parent=head, message=f"conditional put {key}"
                    )
                except HubConflictError as error:
                    # The head moved. That may have been a commit to another
                    # run: the next reading of this object decides.
                    failure = error
                except HubError as error:
                    # The Hub failed. The write may or may not have landed.
                    failure = error
                else:
                    return wanted
                tried = True
            if self._clock.monotonic() >= deadline:
                raise StorageError(
                    f"{key} could not be written within {self._retry_seconds:g} seconds: "
                    f"{failure or 'the repository kept changing'}"
                ) from failure
            self._clock.sleep(wait)
            wait = min(wait * 2, _LONGEST_WAIT_SECONDS)

    # Reclaiming storage (storage.Reclaimable). Not one of the five operations.

    def compact(self) -> None:
        """Squash the repository's history, so deleted objects stop counting.

        It cannot be undone: the list of past commits is lost. The files, the
        run logs and the records are kept. Another session's read or write
        that named an old commit starts again from the new head.
        """
        self._hub.squash("compact: drop the history of deleted checkpoints")

    def stored_bytes(self) -> int:
        """Bytes of large-file storage the repository holds, old versions included."""
        return self._hub.stored_bytes()

    def is_private(self) -> bool:
        return self._hub.is_private()
