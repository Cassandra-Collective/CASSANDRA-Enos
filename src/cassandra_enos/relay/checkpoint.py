"""Checkpoints in the store: publish, load with fallback, and retention.

A checkpoint is one folder of four objects (FR-RLY-01):

    runs/<run>/checkpoints/step-<n>-e<epoch>/weights        safetensors
    runs/<run>/checkpoints/step-<n>-e<epoch>/optimizer      safetensors
    runs/<run>/checkpoints/step-<n>-e<epoch>/state.json     step, cursor, random state, ...
    runs/<run>/checkpoints/step-<n>-e<epoch>/manifest.json  SHA-256 and size of the three

``runs/<run>/LATEST`` lists the verified checkpoints, newest first, each with
the SHA-256 of its manifest. The checksums form a chain: LATEST vouches for a
manifest and the manifest vouches for each file. The SHA-256 of the manifest
is the checkpoint's checksum, the value a result record names.

The epoch is the baton's counter: it rises with every claim and takeover.
It appears twice. In the folder name, so two sessions never write the same
folder. In LATEST, so a session that was taken over cannot publish: a
takeover raises LATEST's epoch (``fence``), and a publish from a lower epoch
is refused.

Publishing is atomic (FR-RLY-03): the files and the manifest are stored
first, each verified by the backend, and only then is LATEST switched, with a
conditional put. A session that dies before the switch leaves LATEST on the
previous checkpoint.

A store in which every write costs something takes the four objects in one
step, and removes a superseded checkpoint's objects in one step
(``storage.Batched``). Everything else here is the same on every store. What
keeps a half-written or half-removed folder harmless is never the order of
the writes alone: it is that LATEST does not list the folder.
"""

import json
import re
import shutil
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cassandra_enos.relay.storage import (
    Batched,
    FileToPut,
    ObjectNotFoundError,
    Storage,
    StorageChecksumError,
    StorageError,
    VersionConflictError,
    sha256_bytes,
    sha256_file,
)
from cassandra_enos.state import (
    JsonDict,
    StateError,
    bytes_to_json,
    file_to_tensors,
    json_to_bytes,
    tensors_to_file,
)
from cassandra_enos.trainer import Snapshot

CHECKPOINT_FORMAT = 1
STATE_FILE = "state.json"
MANIFEST_FILE = "manifest.json"
# The three files a manifest vouches for.
CHECKPOINT_FILES = ("weights", "optimizer", STATE_FILE)

_RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_DIRECTORY = re.compile(r"step-(\d+)-e(\d+)")
_SWITCH_TRIES = 3
# Copied from the state into the manifest, so a resume can be checked
# (FR-RLY-09, FR-RLY-11) before the weights are fetched.
_SUMMARY_FIELDS = (
    "config_hash",
    "seed",
    "code_commit",
    "run_precision",
    "segment_precision",
    "torch_version",
    "tokens_trained",
)


class CheckpointError(RuntimeError):
    """A checkpoint could not be published or loaded."""


class PublishConflictError(CheckpointError):
    """This session may not publish: the run has moved to a later epoch."""


class NoUsableCheckpointError(CheckpointError):
    """Every checkpoint LATEST lists failed verification."""


class RetentionBlockedError(CheckpointError):
    """Retention cannot tell which checkpoints are protected, so it deletes nothing."""


class _DamagedError(CheckpointError):
    """A checkpoint's objects do not agree with each other."""


def validate_run(run: str) -> str:
    if not _RUN_NAME.fullmatch(run):
        raise CheckpointError(
            f"invalid run name {run!r}: use 1 to 64 letters, digits, '.', '_' or '-', "
            "starting with a letter or digit"
        )
    return run


def run_prefix(run: str) -> str:
    return f"runs/{validate_run(run)}"


def latest_key(run: str) -> str:
    return f"{run_prefix(run)}/LATEST"


def results_prefix(run: str) -> str:
    return f"{run_prefix(run)}/results/"


def checkpoint_directory(step: int, epoch: int) -> str:
    # Zero-padded, so a sorted listing is in training order.
    return f"step-{step:09d}-e{epoch:04d}"


def checkpoint_key(run: str, directory: str, name: str) -> str:
    return f"{run_prefix(run)}/checkpoints/{directory}/{name}"


@dataclass(frozen=True)
class CheckpointRef:
    """One published checkpoint, as LATEST names it."""

    step: int
    epoch: int
    directory: str
    manifest_sha256: str

    @property
    def checksum(self) -> str:
        """The checkpoint's checksum: the SHA-256 of its manifest."""
        return self.manifest_sha256

    def to_dict(self) -> JsonDict:
        return {
            "step": self.step,
            "epoch": self.epoch,
            "directory": self.directory,
            "manifest_sha256": self.manifest_sha256,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CheckpointRef":
        return cls(
            step=int(data["step"]),
            epoch=int(data["epoch"]),
            directory=str(data["directory"]),
            manifest_sha256=str(data["manifest_sha256"]),
        )


@dataclass(frozen=True)
class Latest:
    """The content of ``runs/<run>/LATEST``."""

    run: str
    # The epoch of the session that last wrote LATEST, or took the run over.
    epoch: int
    # Verified checkpoints, newest first.
    checkpoints: tuple[CheckpointRef, ...]

    def to_bytes(self) -> bytes:
        return json_to_bytes(
            {
                "format": CHECKPOINT_FORMAT,
                "run": self.run,
                "epoch": self.epoch,
                "checkpoints": [ref.to_dict() for ref in self.checkpoints],
            }
        )

    @classmethod
    def from_bytes(cls, data: bytes, run: str) -> "Latest":
        try:
            value = json.loads(data.decode("utf-8"))
            if value["format"] != CHECKPOINT_FORMAT:
                raise CheckpointError(
                    f"LATEST of run {run!r} has unsupported format {value['format']!r}"
                )
            if value["run"] != run:
                raise CheckpointError(f"LATEST of run {run!r} belongs to run {value['run']!r}")
            return cls(
                run=run,
                epoch=int(value["epoch"]),
                checkpoints=tuple(CheckpointRef.from_dict(item) for item in value["checkpoints"]),
            )
        except (ValueError, KeyError, TypeError) as error:
            raise CheckpointError(f"LATEST of run {run!r} cannot be read: {error}") from error


@dataclass(frozen=True)
class PublishResult:
    ref: CheckpointRef
    # Checkpoint folders retention removed after the publish.
    deleted: tuple[str, ...]
    # Why retention removed nothing, when it could not run. The checkpoint
    # itself is published either way.
    retention_error: str | None


@dataclass(frozen=True)
class Rejected:
    """A checkpoint that failed verification on load, and why."""

    ref: CheckpointRef
    reason: str


@dataclass
class LoadedCheckpoint:
    snapshot: Snapshot
    ref: CheckpointRef
    manifest: JsonDict
    # Newer checkpoints that failed verification before this one was used.
    rejected: tuple[Rejected, ...]

    @property
    def fallback(self) -> bool:
        """Whether this is not the newest checkpoint (FR-RLY-10)."""
        return bool(self.rejected)


def read_latest(storage: Storage, run: str) -> tuple[Latest, str] | None:
    """LATEST and the version it was read at, or None if the run has none."""
    found = storage.get_versioned(latest_key(run))
    if found is None:
        return None
    return Latest.from_bytes(found.data, run), found.version


def _refuse_if_fenced(current: tuple[Latest, str] | None, epoch: int, run: str) -> None:
    if current is not None and current[0].epoch > epoch:
        raise PublishConflictError(
            f"run {run!r} is at epoch {current[0].epoch}, and this session holds epoch {epoch}: "
            "the run was taken over, so this session may not publish"
        )


def fence(storage: Storage, run: str, *, epoch: int) -> Latest:
    """Raise LATEST's epoch to ``epoch``, keeping its checkpoints.

    After this, no session of an earlier epoch can publish. A takeover calls
    it before the new holder trains. Creates LATEST, with no checkpoints, if
    the run has none yet.
    """
    for _ in range(_SWITCH_TRIES):
        current = read_latest(storage, run)
        _refuse_if_fenced(current, epoch, run)
        if current is not None and current[0].epoch == epoch:
            return current[0]
        wanted = Latest(
            run=run, epoch=epoch, checkpoints=() if current is None else current[0].checkpoints
        )
        try:
            storage.conditional_put(
                latest_key(run),
                wanted.to_bytes(),
                expected_version=None if current is None else current[1],
            )
        except VersionConflictError:
            continue
        return wanted
    raise PublishConflictError(f"LATEST of run {run!r} kept changing; the epoch was not raised")


def _store_objects(storage: Storage, files: Sequence[FileToPut]) -> None:
    """Store a checkpoint's objects: in one step where the store offers it."""
    if isinstance(storage, Batched):
        storage.put_files(files)
        return
    for item in files:
        storage.put_file(item.key, item.source, sha256=item.sha256)


def _remove_objects(storage: Storage, keys: Sequence[str]) -> None:
    """Remove objects, in the order given: in one step where the store offers it."""
    if isinstance(storage, Batched):
        storage.delete_many(keys)
        return
    for key in keys:
        storage.delete(key)


def _write_local(snapshot: Snapshot, folder: Path) -> dict[str, dict[str, Any]]:
    """Write the three files to ``folder`` and return each one's SHA-256 and size."""
    folder.mkdir(parents=True, exist_ok=True)
    tensors_to_file(snapshot.weights, folder / "weights")
    tensors_to_file(snapshot.optimizer, folder / "optimizer")
    (folder / STATE_FILE).write_bytes(json_to_bytes(snapshot.state))
    # Hashed by reading back in chunks: memory use does not grow with the file.
    return {
        name: {"sha256": sha256_file(folder / name), "size": (folder / name).stat().st_size}
        for name in CHECKPOINT_FILES
    }


def _switch_latest(
    storage: Storage,
    run: str,
    ref: CheckpointRef,
    *,
    epoch: int,
    retain: int,
    drop: frozenset[str],
    current: tuple[Latest, str] | None,
) -> Latest:
    """Make ``ref`` the newest checkpoint in LATEST, or raise PublishConflictError."""
    for _ in range(_SWITCH_TRIES):
        _refuse_if_fenced(current, epoch, run)
        earlier = [
            old
            for old in (() if current is None else current[0].checkpoints)
            if old.directory != ref.directory and old.manifest_sha256 not in drop
        ]
        wanted = Latest(run=run, epoch=epoch, checkpoints=(ref, *earlier[: retain - 1]))
        try:
            storage.conditional_put(
                latest_key(run),
                wanted.to_bytes(),
                expected_version=None if current is None else current[1],
            )
        except VersionConflictError:
            # Refused. The store decides what happened: read LATEST again.
            current = read_latest(storage, run)
            if current is not None and current[0] == wanted:
                return wanted
            continue
        return wanted
    raise PublishConflictError(
        f"LATEST of run {run!r} kept changing; checkpoint {ref.directory} was not published"
    )


def publish_checkpoint(
    storage: Storage,
    run: str,
    snapshot: Snapshot,
    *,
    epoch: int,
    scratch: Path,
    now: float,
    retain: int = 2,
    drop: Collection[str] = (),
) -> PublishResult:
    """Store ``snapshot`` as the run's newest checkpoint (FR-RLY-01, FR-RLY-03).

    ``epoch`` is the baton epoch this session holds. ``scratch`` is a folder
    on local disk for the files while they are written and uploaded. ``now``
    is the wall-clock time recorded in the manifest. ``retain`` is how many
    verified checkpoints LATEST keeps. ``drop`` names, by checksum, earlier
    checkpoints that must leave LATEST: those a resume found damaged.

    Raises ``PublishConflictError`` if the run was taken over. LATEST is then
    untouched. Afterwards retention removes the folders nothing refers to.
    """
    if retain < 1:
        raise CheckpointError("at least one checkpoint must be retained")
    step = int(snapshot.state["step"])
    current = read_latest(storage, run)
    # Checked before the upload, so a session that was taken over stops early.
    _refuse_if_fenced(current, epoch, run)

    directory = checkpoint_directory(step, epoch)
    # One session holds an epoch, and it cannot be at one step in two states.
    # So a folder LATEST already lists is this very checkpoint: writing it
    # again would touch files LATEST vouches for, and change nothing.
    for published in () if current is None else current[0].checkpoints:
        if published.directory == directory:
            return PublishResult(ref=published, deleted=(), retention_error=None)

    folder = scratch / directory
    try:
        files = _write_local(snapshot, folder)
        manifest: JsonDict = {
            "format": CHECKPOINT_FORMAT,
            "run": run,
            "step": step,
            "epoch": epoch,
            "created_at": datetime.fromtimestamp(now, tz=UTC).isoformat(timespec="seconds"),
            "files": files,
        }
        manifest.update({name: snapshot.state.get(name) for name in _SUMMARY_FIELDS})
        manifest_bytes = json_to_bytes(manifest)
        manifest_sha256 = sha256_bytes(manifest_bytes)
        (folder / MANIFEST_FILE).write_bytes(manifest_bytes)
        # The manifest is last: where the objects go one at a time, an upload
        # that stops early never leaves a folder with a manifest in it.
        _store_objects(
            storage,
            [
                *(
                    FileToPut(
                        key=checkpoint_key(run, directory, name),
                        source=folder / name,
                        sha256=files[name]["sha256"],
                    )
                    for name in CHECKPOINT_FILES
                ),
                FileToPut(
                    key=checkpoint_key(run, directory, MANIFEST_FILE),
                    source=folder / MANIFEST_FILE,
                    sha256=manifest_sha256,
                ),
            ],
        )
    finally:
        shutil.rmtree(folder, ignore_errors=True)

    ref = CheckpointRef(
        step=step, epoch=epoch, directory=directory, manifest_sha256=manifest_sha256
    )

    latest = _switch_latest(
        storage, run, ref, epoch=epoch, retain=retain, drop=frozenset(drop), current=current
    )

    # Only now, with LATEST on the new checkpoint, may older ones go.
    try:
        deleted = apply_retention(storage, run, latest, epoch=epoch)
        retention_error = None
    except (StorageError, RetentionBlockedError) as error:
        deleted, retention_error = (), str(error)
    return PublishResult(ref=ref, deleted=deleted, retention_error=retention_error)


def _parse_manifest(data: bytes, run: str, ref: CheckpointRef) -> JsonDict:
    try:
        manifest = bytes_to_json(data)
        if manifest["format"] != CHECKPOINT_FORMAT:
            raise _DamagedError(f"unsupported checkpoint format {manifest['format']!r}")
        if manifest["run"] != run or int(manifest["step"]) != ref.step:
            raise _DamagedError("the manifest describes another checkpoint")
        for name in CHECKPOINT_FILES:
            if not isinstance(manifest["files"][name]["sha256"], str):
                raise _DamagedError(f"the manifest has no checksum for {name}")
    except (KeyError, TypeError, ValueError, StateError) as error:
        raise _DamagedError(f"the manifest is incomplete: {error}") from error
    return manifest


def _fetch(
    storage: Storage, run: str, ref: CheckpointRef, scratch: Path
) -> tuple[Snapshot, JsonDict]:
    """Fetch and verify one checkpoint. Nothing is parsed before its checksum matched."""
    manifest_bytes = storage.get(
        checkpoint_key(run, ref.directory, MANIFEST_FILE), sha256=ref.manifest_sha256
    )
    manifest = _parse_manifest(manifest_bytes, run, ref)
    folder = scratch / ref.directory
    try:
        for name in CHECKPOINT_FILES:
            storage.get_file(
                checkpoint_key(run, ref.directory, name),
                folder / name,
                sha256=manifest["files"][name]["sha256"],
            )
        snapshot = Snapshot(
            weights=file_to_tensors(folder / "weights"),
            optimizer=file_to_tensors(folder / "optimizer"),
            state=bytes_to_json((folder / STATE_FILE).read_bytes()),
        )
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if int(snapshot.state["step"]) != ref.step:
        raise _DamagedError("the state file is from another step than the manifest names")
    return snapshot, manifest


def load_checkpoint(storage: Storage, run: str, *, scratch: Path) -> LoadedCheckpoint | None:
    """The newest checkpoint of ``run`` that verifies, or None for a run with none.

    Tries the checkpoints LATEST lists, newest first (FR-RLY-10). One is
    rejected when an object is missing, a checksum does not match, or its
    objects disagree; the result says which were rejected and why, so the
    caller can record the fallback. If every one is rejected this raises
    ``NoUsableCheckpointError``: a run is never restarted from nothing.

    Any other storage failure, such as the store being unreachable, is raised
    as it is. It says nothing about the checkpoint, so it is no reason to fall
    back.
    """
    current = read_latest(storage, run)
    if current is None or not current[0].checkpoints:
        return None
    rejected: list[Rejected] = []
    for ref in current[0].checkpoints:
        try:
            snapshot, manifest = _fetch(storage, run, ref, scratch)
        except (ObjectNotFoundError, StorageChecksumError, _DamagedError) as error:
            rejected.append(Rejected(ref=ref, reason=str(error)))
            continue
        return LoadedCheckpoint(
            snapshot=snapshot, ref=ref, manifest=manifest, rejected=tuple(rejected)
        )
    reasons = "; ".join(f"{item.ref.directory}: {item.reason}" for item in rejected)
    raise NoUsableCheckpointError(
        f"no checkpoint of run {run!r} passed verification ({reasons}). "
        "Refusing to start the run again from nothing."
    )


def protected_checksums(storage: Storage, run: str) -> frozenset[str]:
    """Checksums of the checkpoints a gate result was measured on (FR-RLY-04).

    A gate result is a result record in the store that carries a pass line.
    A record without one is kept as a record, and does not stop retention
    from deleting its checkpoint: an evaluation in the middle of a run would
    otherwise keep gigabytes for good.

    Raises ``RetentionBlockedError`` if any record cannot be read: a record
    that cannot be read may be the one that protects a gate checkpoint.
    """
    found: set[str] = set()
    for key in storage.list_keys(results_prefix(run)):
        try:
            record = json.loads(storage.get(key).decode("utf-8"))
            checksum = record["checkpoint_checksum"]
            if not isinstance(checksum, str) or not checksum:
                raise ValueError("checkpoint_checksum is empty")
            has_pass_line = record.get("pass_line") is not None
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise RetentionBlockedError(
                f"result record {key} cannot be read ({error}), so no checkpoint is deleted"
            ) from error
        if has_pass_line:
            found.add(checksum)
    return frozenset(found)


def _stored_checksum(storage: Storage, run: str, directory: str) -> str | None:
    try:
        return sha256_bytes(storage.get(checkpoint_key(run, directory, MANIFEST_FILE)))
    except ObjectNotFoundError:
        return None


def apply_retention(storage: Storage, run: str, latest: Latest, *, epoch: int) -> tuple[str, ...]:
    """Delete the checkpoint folders nothing refers to, and return their names.

    Kept: every checkpoint ``latest`` lists, every checkpoint a result record
    names, and every folder of a later epoch than ``epoch``, which belongs to
    a session that took the run over. Everything else is deleted: superseded
    checkpoints, and folders left by an upload that never finished.

    Call this only after LATEST has been switched.
    """
    protected = protected_checksums(storage, run)
    listed = {ref.directory for ref in latest.checkpoints}
    prefix = f"{run_prefix(run)}/checkpoints/"
    folders: dict[str, list[str]] = {}
    for key in storage.list_keys(prefix):
        folders.setdefault(key[len(prefix) :].split("/", 1)[0], []).append(key)

    deleted: list[str] = []
    doomed: list[str] = []
    for directory in sorted(folders):
        match = _DIRECTORY.fullmatch(directory)
        if directory in listed or match is None or int(match[2]) > epoch:
            continue
        if protected and _stored_checksum(storage, run, directory) in protected:
            continue
        # The manifest goes first, so where objects go one at a time what is
        # left never looks like a whole checkpoint. LATEST lists none of these
        # folders, so nothing would load one either way.
        doomed += sorted(folders[directory], key=lambda name: not name.endswith(MANIFEST_FILE))
        deleted.append(directory)
    _remove_objects(storage, doomed)
    return tuple(deleted)
