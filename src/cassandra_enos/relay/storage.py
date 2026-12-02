"""The storage interface: every read and write of the checkpoint store (FR-RLY-13).

Checkpoints, the baton and the run log are reached only through the five
operations here, so the backend can be chosen or changed without touching the
trainer or the relay logic.

    Put              write under a temporary name, verify, then make visible
    Get              read, verifying against the checksum the caller expects
    List             the keys under a prefix
    Delete           remove an object (used only by checkpoint retention)
    Conditional put  write only if the object is still the version last read

A key is a relative path with ``/`` between its parts, such as
``runs/g1-seed0/LATEST``.

A version is an opaque token. A caller may compare two tokens for equality
and hand one back to ``conditional_put``, nothing else. A conditional put may
be refused although the object did not change, because a backend may version
the whole store and not one object. A caller that is refused therefore reads
the object again and decides from its content.
"""

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

_CHUNK = 1 << 20
_KEY_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_PREFIX = re.compile(r"[A-Za-z0-9._/-]*")


class StorageError(RuntimeError):
    """The checkpoint store could not do what was asked."""


class InvalidKeyError(StorageError):
    """A key is not a valid object name."""


class ObjectNotFoundError(StorageError):
    """No object is stored under the key."""


class StorageChecksumError(StorageError):
    """An object's content does not match the checksum expected for it."""


class VersionConflictError(StorageError):
    """A conditional put was refused: the object is not the version expected."""


@dataclass(frozen=True)
class Versioned:
    """An object's content together with the version it was read at."""

    data: bytes
    version: str


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """The SHA-256 of a file, read in chunks so its size does not matter."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def validate_key(key: str) -> str:
    """Return ``key`` if it names an object, else raise.

    Each part starts with a letter or digit, so a key can never climb out of
    the store (``..``) or collide with a backend's hidden files (``.tmp``).
    """
    parts = key.split("/")
    if not key or not all(_KEY_PART.fullmatch(part) for part in parts):
        raise InvalidKeyError(
            f"invalid storage key {key!r}: use parts of letters, digits, '.', '_' or '-', "
            "each starting with a letter or digit, joined by '/'"
        )
    return key


def validate_prefix(prefix: str) -> str:
    """Return ``prefix`` if it could begin a key, else raise. Empty lists everything."""
    if not _PREFIX.fullmatch(prefix) or ".." in prefix or prefix.startswith(("/", ".")):
        raise InvalidKeyError(f"invalid storage prefix {prefix!r}")
    return prefix


class Storage(Protocol):
    """One checkpoint store. Implemented by each backend."""

    @property
    def atomic_conditional_put(self) -> bool:
        """Whether two simultaneous conditional puts can never both succeed.

        Where this is False, a caller that must be alone (a baton claim)
        confirms its write by reading the object back after a delay (FR-RLY-06).
        """
        ...

    # Put

    def put(self, key: str, data: bytes) -> str:
        """Store ``data`` under ``key`` and return its SHA-256.

        The object becomes visible in one step, after the written bytes were
        verified. A put that fails leaves the previous object, or none.
        """
        ...

    def put_file(self, key: str, source: Path, *, sha256: str) -> None:
        """Store the file at ``source`` under ``key``, like ``put``.

        ``sha256`` is the checksum the caller computed for the file. If what
        reached the store does not match it, nothing becomes visible and
        ``StorageChecksumError`` is raised.
        """
        ...

    # Get

    def get(self, key: str, *, sha256: str | None = None) -> bytes:
        """Return the object's content, verified against ``sha256`` when given.

        Raises ``ObjectNotFoundError`` or ``StorageChecksumError``.
        """
        ...

    def get_file(self, key: str, destination: Path, *, sha256: str) -> None:
        """Copy the object to ``destination``, verified against ``sha256``.

        ``destination`` exists afterwards only if the checksum matched.
        """
        ...

    def get_versioned(self, key: str) -> Versioned | None:
        """The object's content with its version, or None if it does not exist."""
        ...

    # List

    def list_keys(self, prefix: str) -> list[str]:
        """Every visible key that starts with ``prefix``, sorted."""
        ...

    # Delete

    def delete(self, key: str) -> None:
        """Remove the object. Removing one that does not exist is not an error."""
        ...

    # Conditional put

    def conditional_put(self, key: str, data: bytes, *, expected_version: str | None) -> str:
        """Store ``data`` only if the object is still at ``expected_version``.

        ``expected_version=None`` means the object must not exist yet. Returns
        the new version. Raises ``VersionConflictError`` when refused; the
        object is then unchanged by this call.
        """
        ...


@runtime_checkable
class Reclaimable(Protocol):
    """A store in which deleting an object does not free its space.

    This is not part of the storage interface. It is a capability a backend
    may have: the Hugging Face store keeps deleted objects in its history
    until the history is squashed. A local folder has nothing to reclaim.
    """

    def compact(self) -> None:
        """Free the space that deleted objects still hold."""
        ...

    def stored_bytes(self) -> int:
        """Bytes the store holds, deleted objects not yet reclaimed included."""
        ...


@dataclass(frozen=True)
class FileToPut:
    """One file for ``Batched.put_files``: where it goes, where it is, its checksum."""

    key: str
    source: Path
    sha256: str


@runtime_checkable
class Batched(Protocol):
    """A store in which every write costs something, so several go in one step.

    This is not part of the storage interface. It is a capability a backend
    may have: on the Hugging Face store every write is a commit, and a
    checkpoint is four objects. A caller that finds it uses it, and otherwise
    uses ``put_file`` and ``delete`` one object at a time, with the same
    result. A local folder gains nothing from it and does not have it.
    """

    def put_files(self, files: Sequence[FileToPut]) -> None:
        """Store every file under its key, each verified like ``put_file``.

        All of them or none: if any does not match its checksum, every one of
        them is removed and ``StorageChecksumError`` is raised.
        """
        ...

    def delete_many(self, keys: Sequence[str]) -> None:
        """Remove the objects. One that does not exist is not an error."""
        ...


class ReadOnlyError(StorageError):
    """A write was tried through a read-only view of the store."""


class ReadOnlyStorage:
    """A view of a store for evaluation (FR-EVL-07).

    Everything can be read. The only write allowed is a ``put`` under
    ``writable_prefix``, which is where a run's result records live.
    Evaluation is given this view, so it cannot change a run even by mistake.
    """

    def __init__(self, inner: Storage, *, writable_prefix: str) -> None:
        self._inner = inner
        self._writable_prefix = writable_prefix

    @property
    def atomic_conditional_put(self) -> bool:
        return self._inner.atomic_conditional_put

    def _refuse(self, operation: str, key: str) -> ReadOnlyError:
        return ReadOnlyError(
            f"{operation} of {key!r} refused: evaluation reads a run and writes only result "
            f"records under {self._writable_prefix!r}"
        )

    def put(self, key: str, data: bytes) -> str:
        if not key.startswith(self._writable_prefix):
            raise self._refuse("put", key)
        return self._inner.put(key, data)

    def put_file(self, key: str, source: Path, *, sha256: str) -> None:
        raise self._refuse("put_file", key)

    def get(self, key: str, *, sha256: str | None = None) -> bytes:
        return self._inner.get(key, sha256=sha256)

    def get_file(self, key: str, destination: Path, *, sha256: str) -> None:
        self._inner.get_file(key, destination, sha256=sha256)

    def get_versioned(self, key: str) -> Versioned | None:
        return self._inner.get_versioned(key)

    def list_keys(self, prefix: str) -> list[str]:
        return self._inner.list_keys(prefix)

    def delete(self, key: str) -> None:
        raise self._refuse("delete", key)

    def conditional_put(self, key: str, data: bytes, *, expected_version: str | None) -> str:
        raise self._refuse("conditional_put", key)
