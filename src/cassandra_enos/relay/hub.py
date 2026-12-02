"""The port to a Hugging Face repository: what the checkpoint store needs from it.

``Hub`` is a small interface: the head commit, read and download a file at a
commit, list files with their checksums, commit additions and deletions with
an optional parent, squash the history, and report stored bytes.
``HuggingFaceHub`` implements it with the ``huggingface_hub`` library, and is
the only code in this project that talks to Hugging Face. It holds no logic
of its own: it translates calls and errors. The logic is in ``relay.hf`` and
is tested against a stand-in for this port.

Nothing here has run against the real service. The library version locked is
2.5.0. What its documentation and source leave open, and ``enos relay
check-store`` is there to find out, is listed in
``docs/CHECKPOINT_STORE.md``.

The token is never handled here. The library reads it from the ``HF_TOKEN``
environment variable.
"""

import hashlib
import shutil
import tempfile
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
from huggingface_hub.errors import (
    EntryNotFoundError,
    HfHubHTTPError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from huggingface_hub.hf_api import RepoFile

from cassandra_enos.relay.storage import StorageError

DEFAULT_BRANCH = "main"


class HubError(StorageError):
    """The Hub did not do what was asked."""


class HubConflictError(HubError):
    """A commit was refused, and the head is no longer the parent it named."""


class HubRevisionGoneError(HubError):
    """A commit that was named no longer exists: the history was squashed."""


@dataclass(frozen=True)
class HubFile:
    """One file in the repository, as the Hub describes it."""

    path: str
    size: int
    # The git blob id. For a file in large-file storage this is its pointer's.
    blob_id: str
    # The SHA-256 the Hub reports, which it does for a file in large-file storage.
    sha256: str | None


def git_blob_id(data: bytes) -> str:
    """The id git gives a file with this content: SHA-1 of a header and the bytes."""
    return hashlib.sha1(b"blob %d\x00" % len(data) + data, usedforsecurity=False).hexdigest()


class Hub(Protocol):
    """One branch of one repository."""

    def head(self) -> str:
        """The id of the branch's newest commit."""
        ...

    def info(self, path: str, *, revision: str) -> HubFile | None:
        """What the Hub records about the file at ``revision``, or None if it is not there."""
        ...

    def read(self, path: str, *, revision: str) -> bytes | None:
        """A file's content at ``revision``, or None if it is not there. For small files."""
        ...

    def download(self, path: str, destination: Path, *, revision: str) -> bool:
        """Copy a file at ``revision`` to ``destination``. False if it is not there."""
        ...

    def files(self, folder: str, *, revision: str) -> list[HubFile]:
        """Every file under ``folder`` at ``revision``, at any depth. Empty for no folder."""
        ...

    def commit(
        self,
        *,
        add: Mapping[str, bytes | Path],
        delete: Sequence[str],
        parent: str | None,
        message: str,
    ) -> str:
        """Make one commit and return the head afterwards.

        With ``parent``, the commit must be refused unless the head is that
        commit. Raises ``HubConflictError`` when it was refused and the head
        has moved; ``HubError`` for any other failure.
        """
        ...

    def squash(self, message: str) -> None:
        """Replace the branch's history with one commit holding the current files."""
        ...

    def stored_bytes(self) -> int:
        """Bytes of large-file storage the repository holds, old versions included."""
        ...

    def is_private(self) -> bool: ...


class HuggingFaceHub:
    """A branch of a Hugging Face repository, through ``huggingface_hub``."""

    def __init__(
        self,
        repo_id: str,
        *,
        api: HfApi | None = None,
        branch: str = DEFAULT_BRANCH,
        repo_type: str = "model",
    ) -> None:
        self.repo_id = repo_id
        self._api = api or HfApi()
        self._branch = branch
        self._repo_type = repo_type

    def _call[T](self, what: str, action: Callable[[], T]) -> T:
        """Run one call to the Hub and turn its failures into this project's errors."""
        try:
            return action()
        except RepositoryNotFoundError as error:
            raise HubError(
                f"{what}: repository {self.repo_id} was not found, or this account may not "
                "read it. Is the HF_TOKEN of a member with access set?"
            ) from error
        except RevisionNotFoundError as error:
            raise HubRevisionGoneError(f"{what}: the commit named no longer exists") from error
        except HubError:
            raise
        except Exception as error:
            # The boundary to a service: whatever it raises is a store failure.
            raise HubError(f"{what} failed: {type(error).__name__}: {error}") from error

    def head(self) -> str:
        refs = self._call(
            "reading the head",
            lambda: self._api.list_repo_refs(self.repo_id, repo_type=self._repo_type),
        )
        for branch in refs.branches:
            if branch.name == self._branch:
                return str(branch.target_commit)
        raise HubError(f"repository {self.repo_id} has no branch {self._branch!r}")

    @staticmethod
    def _describe(entry: RepoFile) -> HubFile:
        return HubFile(
            path=entry.path,
            size=entry.size,
            blob_id=entry.blob_id,
            sha256=None if entry.lfs is None else str(entry.lfs["sha256"]),
        )

    def info(self, path: str, *, revision: str) -> HubFile | None:
        found = self._call(
            f"looking up {path}",
            lambda: self._api.get_paths_info(
                self.repo_id, [path], revision=revision, repo_type=self._repo_type
            ),
        )
        for entry in found:
            if isinstance(entry, RepoFile) and entry.path == path:
                return self._describe(entry)
        return None

    def download(self, path: str, destination: Path, *, revision: str) -> bool:
        # The library writes into a folder and keeps bookkeeping files beside
        # what it fetched. A folder of its own keeps those out of the caller's.
        folder = destination.parent / f".hub-{uuid.uuid4().hex}"

        def fetch() -> bool:
            try:
                fetched = self._api.hf_hub_download(
                    self.repo_id,
                    path,
                    revision=revision,
                    repo_type=self._repo_type,
                    local_dir=folder,
                )
            except EntryNotFoundError:
                return False
            destination.parent.mkdir(parents=True, exist_ok=True)
            Path(fetched).replace(destination)
            return True

        try:
            return self._call(f"downloading {path}", fetch)
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def read(self, path: str, *, revision: str) -> bytes | None:
        folder = Path(tempfile.gettempdir()) / f"enos-hub-{uuid.uuid4().hex}"
        target = folder / "object"
        try:
            if not self.download(path, target, revision=revision):
                return None
            return target.read_bytes()
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def files(self, folder: str, *, revision: str) -> list[HubFile]:
        def listing() -> list[HubFile]:
            try:
                entries = list(
                    self._api.list_repo_tree(
                        self.repo_id,
                        path_in_repo=folder or None,
                        recursive=True,
                        revision=revision,
                        repo_type=self._repo_type,
                    )
                )
            except EntryNotFoundError:
                return []
            return [self._describe(entry) for entry in entries if isinstance(entry, RepoFile)]

        return self._call(f"listing {folder or 'the repository'}", listing)

    def commit(
        self,
        *,
        add: Mapping[str, bytes | Path],
        delete: Sequence[str],
        parent: str | None,
        message: str,
    ) -> str:
        operations: list[CommitOperationAdd | CommitOperationDelete] = [
            CommitOperationAdd(
                path_in_repo=path,
                path_or_fileobj=content if isinstance(content, bytes) else str(content),
            )
            for path, content in add.items()
        ]
        operations += [CommitOperationDelete(path_in_repo=path) for path in delete]
        try:
            made = self._api.create_commit(
                self.repo_id,
                operations,
                commit_message=message,
                revision=self._branch,
                parent_commit=parent,
                repo_type=self._repo_type,
            )
        except RevisionNotFoundError as error:
            # The parent named is gone: the history was squashed since it was read.
            raise HubConflictError(f"{message}: the parent commit no longer exists") from error
        except HfHubHTTPError as error:
            # Neither the documentation nor the library says which error a
            # refusal for a moved head is. So the head itself is asked.
            if parent is not None and self.head() != parent:
                raise HubConflictError(
                    f"{message}: refused, and the head is no longer {parent[:12]}"
                ) from error
            raise HubError(f"{message} failed: {error}") from error
        except Exception as error:
            raise HubError(f"{message} failed: {type(error).__name__}: {error}") from error
        return str(made.oid)

    def squash(self, message: str) -> None:
        self._call(
            "squashing the history",
            lambda: self._api.super_squash_history(
                self.repo_id,
                branch=self._branch,
                commit_message=message,
                repo_type=self._repo_type,
            ),
        )

    def stored_bytes(self) -> int:
        return self._call(
            "measuring storage",
            lambda: sum(
                item.size
                for item in self._api.list_lfs_files(self.repo_id, repo_type=self._repo_type)
            ),
        )

    def is_private(self) -> bool:
        info = self._call(
            "reading the repository's settings",
            lambda: self._api.repo_info(self.repo_id, repo_type=self._repo_type),
        )
        return bool(info.private)
