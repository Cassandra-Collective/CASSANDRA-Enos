"""Checkpoints in the store (FR-RLY-01, FR-RLY-03, FR-RLY-04, FR-RLY-10, NFR-09).

Everything here runs on a CPU with the tiny model, in fp32. Every test runs
twice: against the local-folder backend, which stores a checkpoint's objects
one at a time, and against the Hugging Face store on its stand-in, which
stores them in one commit (``storage.Batched``). The two paths must not
differ in anything a test here can see.
"""

import json
import pickle
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
import torch

from cassandra_enos.config import Config
from cassandra_enos.relay import checkpoint as checkpoint_module
from cassandra_enos.relay.checkpoint import (
    CHECKPOINT_FILES,
    CheckpointError,
    CheckpointRef,
    Latest,
    NoUsableCheckpointError,
    PublishConflictError,
    PublishResult,
    apply_retention,
    checkpoint_key,
    fence,
    latest_key,
    load_checkpoint,
    publish_checkpoint,
    read_latest,
)
from cassandra_enos.relay.hf import HubStorage
from cassandra_enos.relay.local import LocalFolderStorage
from cassandra_enos.relay.storage import (
    Batched,
    FileToPut,
    Storage,
    StorageError,
    VersionConflictError,
    Versioned,
    sha256_bytes,
)
from cassandra_enos.state import file_to_tensors
from cassandra_enos.trainer import SegmentBudget, Snapshot, Trainer

from .conftest import TrainerFactory
from .fake_hub import FakeHub

RUN = "tiny-seed0"
NOW = 1_800_000_000.0


@pytest.fixture(scope="module")
def quick(tiny_config: Config) -> Config:
    """The tiny model on a 24-step schedule."""
    return tiny_config.with_overrides(
        {
            "train.total_steps": 24,
            "log.log_interval": 4,
            "eval.val_interval": 8,
            "eval.val_tokens": 2048,
        }
    )


class StandInStore(HubStorage):
    """The Hugging Face store on its stand-in, which a test can reach to do damage."""

    def __init__(self) -> None:
        self.hub = FakeHub()
        super().__init__(self.hub, retry_seconds=30.0)


@pytest.fixture(params=["folder", "hub"])
def storage(request: pytest.FixtureRequest, tmp_path: Path) -> Storage:
    if request.param == "hub":
        return StandInStore()
    return LocalFolderStorage(tmp_path / "store")


def test_the_two_stores_take_the_two_paths(storage: Storage) -> None:
    """Otherwise running every test twice would show nothing."""
    assert isinstance(storage, Batched) is isinstance(storage, StandInStore)


Publisher = Callable[..., PublishResult]


@pytest.fixture
def publish(tmp_path: Path) -> Publisher:
    """Publish a trainer's current state, with the test's scratch folder."""

    def publisher(store: Storage, trainer: Trainer, *, epoch: int = 1, **kwargs: Any) -> Any:
        return publish_checkpoint(
            store,
            RUN,
            trainer.snapshot(),
            epoch=epoch,
            scratch=tmp_path / "scratch",
            now=NOW,
            **kwargs,
        )

    return publisher


def train(trainer: Trainer, steps: int) -> None:
    trainer.train(SegmentBudget(max_steps=steps))


def folders(storage: Storage) -> list[str]:
    """The checkpoint folders in the store, in order."""
    prefix = f"runs/{RUN}/checkpoints/"
    return sorted({key[len(prefix) :].split("/")[0] for key in storage.list_keys(prefix)})


def listed(storage: Storage) -> list[str]:
    """The folders LATEST lists, newest first."""
    found = read_latest(storage, RUN)
    assert found is not None
    return [ref.directory for ref in found[0].checkpoints]


def damage(storage: Storage, ref: CheckpointRef, name: str) -> None:
    """Flip one byte of a stored object, behind the storage interface's back."""
    key = checkpoint_key(RUN, ref.directory, name)
    if isinstance(storage, StandInStore):
        storage.hub.corrupt(key)
        return
    assert isinstance(storage, LocalFolderStorage)
    path = storage.root.joinpath(*key.split("/"))
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    path.write_bytes(bytes(data))


def assert_same_state(first: Snapshot, second: Snapshot) -> None:
    assert first.state == second.state
    for mine, theirs in ((first.weights, second.weights), (first.optimizer, second.optimizer)):
        assert mine.keys() == theirs.keys()
        for name, value in mine.items():
            assert torch.equal(value, theirs[name]), name


class Hooked:
    """A storage that calls ``hook(operation, key)`` before every write.

    The hook can raise, as a session that dies at that point would, or act as
    another session would at that moment.

    Around a store that takes several objects in one step, it does too, and
    the hook is called once for each object before the step is made. So a
    test that dies at the n-th write means the same on both stores.
    """

    def __new__(cls, inner: Storage, hook: Callable[[str, str], None]) -> "Hooked":
        if isinstance(inner, Batched) and not issubclass(cls, _HookedBatch):
            cls = type(cls.__name__, (cls, _HookedBatch), {})
        return super().__new__(cls)

    def __init__(self, inner: Storage, hook: Callable[[str, str], None]) -> None:
        self._inner = inner
        self._hook = hook

    @property
    def atomic_conditional_put(self) -> bool:
        return self._inner.atomic_conditional_put

    def put(self, key: str, data: bytes) -> str:
        self._hook("put", key)
        return self._inner.put(key, data)

    def put_file(self, key: str, source: Path, *, sha256: str) -> None:
        self._hook("put_file", key)
        self._inner.put_file(key, source, sha256=sha256)

    def conditional_put(self, key: str, data: bytes, *, expected_version: str | None) -> str:
        self._hook("conditional_put", key)
        return self._inner.conditional_put(key, data, expected_version=expected_version)

    def get(self, key: str, *, sha256: str | None = None) -> bytes:
        return self._inner.get(key, sha256=sha256)

    def get_file(self, key: str, destination: Path, *, sha256: str) -> None:
        self._inner.get_file(key, destination, sha256=sha256)

    def get_versioned(self, key: str) -> Versioned | None:
        return self._inner.get_versioned(key)

    def list_keys(self, prefix: str) -> list[str]:
        return self._inner.list_keys(prefix)

    def delete(self, key: str) -> None:
        self._inner.delete(key)


class _HookedBatch:
    """What ``Hooked`` gains around a store with ``storage.Batched``."""

    _inner: Storage
    _hook: Callable[[str, str], None]

    def put_files(self, files: Sequence[FileToPut]) -> None:
        for item in files:
            self._hook("put_files", item.key)
        assert isinstance(self._inner, Batched)
        self._inner.put_files(files)

    def delete_many(self, keys: Sequence[str]) -> None:
        assert isinstance(self._inner, Batched)
        self._inner.delete_many(keys)


# What a checkpoint holds (FR-RLY-01)


def test_a_checkpoint_holds_everything_needed_to_continue(
    make_trainer: TrainerFactory, quick: Config, storage: Storage, publish: Publisher
) -> None:
    trainer = make_trainer(quick)
    train(trainer, 3)
    result = publish(storage, trainer)

    folder = "step-000000003-e0001"
    assert result.ref == CheckpointRef(
        step=3, epoch=1, directory=folder, manifest_sha256=result.ref.checksum
    )
    assert storage.list_keys("") == [
        f"runs/{RUN}/LATEST",
        f"runs/{RUN}/checkpoints/{folder}/manifest.json",
        f"runs/{RUN}/checkpoints/{folder}/optimizer",
        f"runs/{RUN}/checkpoints/{folder}/state.json",
        f"runs/{RUN}/checkpoints/{folder}/weights",
    ]

    # The chain: LATEST names the manifest's hash, the manifest each file's.
    manifest_bytes = storage.get(checkpoint_key(RUN, folder, "manifest.json"))
    assert sha256_bytes(manifest_bytes) == result.ref.checksum
    assert listed(storage) == [folder]
    manifest = json.loads(manifest_bytes)
    assert set(manifest["files"]) == set(CHECKPOINT_FILES)
    for name, entry in manifest["files"].items():
        stored = storage.get(checkpoint_key(RUN, folder, name))
        assert (sha256_bytes(stored), len(stored)) == (entry["sha256"], entry["size"]), name

    state = json.loads(storage.get(checkpoint_key(RUN, folder, "state.json")))
    assert state["step"] == 3
    assert state["cursor"] == trainer.stream.cursor.to_dict()
    assert set(state["rng"]) == {"torch", "python", "numpy", "cuda"}
    assert state["config_hash"] == quick.canonical_hash()
    assert state["code_commit"] == trainer.setup.code.commit
    assert state["seed"] == 0
    assert set(state["optimizer"]) == {"muon", "adam"}

    # What a resume checks is readable from the manifest, before any weights.
    for name in ("config_hash", "seed", "code_commit", "run_precision", "torch_version"):
        assert manifest[name] == state[name], name
    assert (manifest["run"], manifest["step"], manifest["epoch"]) == (RUN, 3, 1)


def test_the_stored_files_are_the_bytes_a_snapshot_serialises_to(
    make_trainer: TrainerFactory, quick: Config, storage: Storage, publish: Publisher
) -> None:
    trainer = make_trainer(quick)
    train(trainer, 2)
    snapshot = trainer.snapshot()
    result = publish(storage, trainer)
    for name, expected in snapshot.to_files().items():
        assert storage.get(checkpoint_key(RUN, result.ref.directory, name)) == expected, name


def test_a_loaded_checkpoint_is_the_snapshot_that_was_published(
    make_trainer: TrainerFactory,
    quick: Config,
    storage: Storage,
    publish: Publisher,
    tmp_path: Path,
) -> None:
    assert load_checkpoint(storage, RUN, scratch=tmp_path / "in") is None, "a new run has none"

    trainer = make_trainer(quick)
    train(trainer, 3)
    result = publish(storage, trainer)

    loaded = load_checkpoint(storage, RUN, scratch=tmp_path / "in")
    assert loaded is not None
    assert loaded.ref == result.ref
    assert not loaded.fallback
    assert loaded.manifest["step"] == 3
    assert_same_state(loaded.snapshot, trainer.snapshot())
    assert not any((tmp_path / "in").iterdir()), "the local copies are removed after loading"
    assert not any((tmp_path / "scratch").iterdir()), "and after publishing"


def test_a_checkpoint_before_the_first_step_can_be_published_and_loaded(
    make_trainer: TrainerFactory,
    quick: Config,
    storage: Storage,
    publish: Publisher,
    tmp_path: Path,
) -> None:
    """No optimizer has state yet, so the optimizer file holds no tensor."""
    trainer = make_trainer(quick)
    publish(storage, trainer)
    loaded = load_checkpoint(storage, RUN, scratch=tmp_path / "in")
    assert loaded is not None
    assert loaded.ref.step == 0
    assert_same_state(loaded.snapshot, trainer.snapshot())


def test_a_run_resumed_through_the_store_is_bit_identical_to_an_uninterrupted_one(
    make_trainer: TrainerFactory, quick: Config, storage: Storage, tmp_path: Path
) -> None:
    """Four sessions, each a new trainer that knows only what the store holds."""
    whole = make_trainer(quick, cache="whole")
    whole.train()

    for session in range(1, 5):
        trainer = make_trainer(quick, cache=f"session-{session}")
        loaded = load_checkpoint(storage, RUN, scratch=tmp_path / "in")
        if loaded is not None:
            trainer.restore(loaded.snapshot)
        assert trainer.step == (session - 1) * 6

        def save(current: Trainer, epoch: int = session) -> None:
            publish_checkpoint(
                storage,
                RUN,
                current.snapshot(),
                epoch=epoch,
                scratch=tmp_path / "scratch",
                now=NOW,
            )

        report = trainer.train(SegmentBudget(max_steps=6), checkpoint=save)
        assert report.checkpoints == 1

    assert trainer.step == 24
    assert report.stop_reason == "completed"
    assert_same_state(trainer.snapshot(), whole.snapshot())
    final = load_checkpoint(storage, RUN, scratch=tmp_path / "in")
    assert final is not None
    assert final.ref.directory == "step-000000024-e0004"
    assert final.snapshot.state["last_val_loss"] == whole.last_val_loss


# Atomic publish (FR-RLY-03)


@pytest.mark.parametrize(
    "dies_at",
    [1, 2, 3, 4, 5],
    ids=["first-file", "second-file", "third-file", "manifest", "switching-latest"],
)
def test_a_publish_that_dies_at_any_stage_leaves_the_previous_checkpoint_latest(
    make_trainer: TrainerFactory,
    quick: Config,
    storage: Storage,
    publish: Publisher,
    tmp_path: Path,
    dies_at: int,
) -> None:
    trainer = make_trainer(quick)
    train(trainer, 3)
    good = publish(storage, trainer).ref
    kept = trainer.snapshot()
    train(trainer, 3)

    writes = 0

    def die(operation: str, key: str) -> None:
        nonlocal writes
        writes += 1
        if writes == dies_at:
            raise StorageError(f"the session died before {operation} of {key}")

    with pytest.raises(StorageError, match="the session died"):
        publish(Hooked(storage, die), trainer)

    # LATEST never moved, and what it names still loads, whole.
    assert listed(storage) == [good.directory]
    loaded = load_checkpoint(storage, RUN, scratch=tmp_path / "in")
    assert loaded is not None
    assert loaded.ref == good
    assert not loaded.fallback
    assert_same_state(loaded.snapshot, kept)

    # The next publish succeeds and clears away what the failed one left.
    train(trainer, 3)
    after = publish(storage, trainer).ref
    assert listed(storage) == [after.directory, good.directory]
    assert folders(storage) == [good.directory, after.directory]


def test_publishing_the_same_step_twice_touches_nothing_latest_vouches_for(
    make_trainer: TrainerFactory,
    quick: Config,
    storage: Storage,
    publish: Publisher,
    tmp_path: Path,
) -> None:
    """A session asked to save again at a step it has already published."""
    trainer = make_trainer(quick)
    train(trainer, 3)
    first = publish(storage, trainer)

    def no_write(operation: str, key: str) -> None:
        raise AssertionError(f"{operation} of {key}: a published checkpoint was written again")

    again = publish_checkpoint(
        Hooked(storage, no_write),
        RUN,
        trainer.snapshot(),
        epoch=1,
        scratch=tmp_path / "scratch",
        now=NOW + 3600,
    )
    assert again.ref == first.ref
    assert listed(storage) == [first.ref.directory]

    # A later session at the same step has its own epoch, and so its own folder.
    other = publish(storage, trainer, epoch=2)
    assert other.ref.directory == "step-000000003-e0002"
    assert listed(storage) == [other.ref.directory, first.ref.directory]


def test_a_refusal_that_changed_nothing_is_tried_again(
    make_trainer: TrainerFactory, quick: Config, storage: Storage, publish: Publisher
) -> None:
    """A backend may refuse a conditional put although the object did not change."""
    refusals = 0

    def refuse_once(operation: str, key: str) -> None:
        nonlocal refusals
        if operation == "conditional_put" and refusals == 0:
            refusals += 1
            raise VersionConflictError("the store moved, though LATEST did not")

    trainer = make_trainer(quick)
    train(trainer, 3)
    result = publish(Hooked(storage, refuse_once), trainer)
    assert refusals == 1
    assert listed(storage) == [result.ref.directory]


def test_a_switch_that_landed_but_was_reported_refused_counts_as_published(
    make_trainer: TrainerFactory, quick: Config, storage: Storage, publish: Publisher
) -> None:
    class LostAnswer(Hooked):
        def conditional_put(self, key: str, data: bytes, *, expected_version: str | None) -> str:
            self._inner.conditional_put(key, data, expected_version=expected_version)
            raise VersionConflictError("the answer was lost on the way back")

    trainer = make_trainer(quick)
    train(trainer, 3)
    result = publish(LostAnswer(storage, lambda operation, key: None), trainer)
    assert listed(storage) == [result.ref.directory]


# Verification and fallback (FR-RLY-10, NFR-09)


@pytest.mark.parametrize("name", [*CHECKPOINT_FILES, "manifest.json"])
def test_a_damaged_object_is_caught_and_the_previous_checkpoint_is_used(
    make_trainer: TrainerFactory,
    quick: Config,
    storage: Storage,
    publish: Publisher,
    tmp_path: Path,
    name: str,
) -> None:
    trainer = make_trainer(quick)
    train(trainer, 3)
    older = publish(storage, trainer).ref
    kept = trainer.snapshot()
    train(trainer, 3)
    newer = publish(storage, trainer).ref
    damage(storage, newer, name)

    loaded = load_checkpoint(storage, RUN, scratch=tmp_path / "in")
    assert loaded is not None
    assert loaded.ref == older
    assert loaded.fallback
    assert [item.ref for item in loaded.rejected] == [newer]
    assert name in loaded.rejected[0].reason
    assert "expected" in loaded.rejected[0].reason
    assert_same_state(loaded.snapshot, kept)
    assert not any((tmp_path / "in").iterdir()), "nothing of the damaged checkpoint is left"


def test_a_missing_object_is_caught_like_a_damaged_one(
    make_trainer: TrainerFactory,
    quick: Config,
    storage: Storage,
    publish: Publisher,
    tmp_path: Path,
) -> None:
    trainer = make_trainer(quick)
    train(trainer, 3)
    older = publish(storage, trainer).ref
    train(trainer, 3)
    newer = publish(storage, trainer).ref
    storage.delete(checkpoint_key(RUN, newer.directory, "optimizer"))

    loaded = load_checkpoint(storage, RUN, scratch=tmp_path / "in")
    assert loaded is not None
    assert loaded.ref == older
    assert "no object is stored" in loaded.rejected[0].reason


def test_when_every_checkpoint_is_damaged_the_run_is_refused(
    make_trainer: TrainerFactory,
    quick: Config,
    storage: Storage,
    publish: Publisher,
    tmp_path: Path,
) -> None:
    trainer = make_trainer(quick)
    train(trainer, 3)
    older = publish(storage, trainer).ref
    train(trainer, 3)
    newer = publish(storage, trainer).ref
    damage(storage, older, "weights")
    damage(storage, newer, "manifest.json")

    with pytest.raises(NoUsableCheckpointError, match="from nothing") as refusal:
        load_checkpoint(storage, RUN, scratch=tmp_path / "in")
    assert older.directory in str(refusal.value)
    assert newer.directory in str(refusal.value)


def test_nothing_is_parsed_before_its_checksum_matched(
    make_trainer: TrainerFactory,
    quick: Config,
    storage: Storage,
    publish: Publisher,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file someone swapped in the store never reaches a parser (NFR-09)."""
    trainer = make_trainer(quick)
    train(trainer, 3)
    older = publish(storage, trainer).ref
    train(trainer, 3)
    newer = publish(storage, trainer).ref
    storage.put(checkpoint_key(RUN, newer.directory, "weights"), pickle.dumps({"w": [1.0, 2.0]}))

    parsed: list[str] = []
    real_parser = file_to_tensors

    def recording_parser(path: Path) -> dict[str, torch.Tensor]:
        parsed.append(path.parent.name)
        return real_parser(path)

    monkeypatch.setattr(checkpoint_module, "file_to_tensors", recording_parser)
    loaded = load_checkpoint(storage, RUN, scratch=tmp_path / "in")

    assert loaded is not None
    assert loaded.ref == older
    assert parsed == [older.directory, older.directory], "only the verified checkpoint was parsed"


def test_an_unreachable_store_is_not_mistaken_for_a_damaged_checkpoint(
    make_trainer: TrainerFactory,
    quick: Config,
    storage: Storage,
    publish: Publisher,
    tmp_path: Path,
) -> None:
    class Unreachable(Hooked):
        def get_file(self, key: str, destination: Path, *, sha256: str) -> None:
            raise StorageError("the store did not answer")

    trainer = make_trainer(quick)
    for _ in range(2):
        train(trainer, 3)
        publish(storage, trainer)

    with pytest.raises(StorageError, match="did not answer"):
        load_checkpoint(
            Unreachable(storage, lambda operation, key: None), RUN, scratch=tmp_path / "in"
        )


def test_a_checkpoint_found_damaged_leaves_latest_at_the_next_publish(
    make_trainer: TrainerFactory,
    quick: Config,
    storage: Storage,
    publish: Publisher,
    tmp_path: Path,
) -> None:
    first = make_trainer(quick, cache="a")
    train(first, 3)
    older = publish(storage, first).ref
    train(first, 3)
    newer = publish(storage, first).ref
    damage(storage, newer, "weights")

    second = make_trainer(quick, cache="b")
    loaded = load_checkpoint(storage, RUN, scratch=tmp_path / "in")
    assert loaded is not None
    second.restore(loaded.snapshot)
    train(second, 6)
    after = publish(
        storage, second, epoch=2, drop=[item.ref.checksum for item in loaded.rejected]
    ).ref

    assert listed(storage) == [after.directory, older.directory]
    assert folders(storage) == [older.directory, after.directory], "the damaged one is deleted"


def test_a_latest_that_cannot_be_read_is_refused(storage: Storage, tmp_path: Path) -> None:
    storage.put(latest_key(RUN), b"not json")
    with pytest.raises(CheckpointError, match="cannot be read"):
        load_checkpoint(storage, RUN, scratch=tmp_path / "in")

    storage.put(latest_key(RUN), Latest(run="another-run", epoch=1, checkpoints=()).to_bytes())
    with pytest.raises(CheckpointError, match="belongs to run"):
        load_checkpoint(storage, RUN, scratch=tmp_path / "in")


@pytest.mark.parametrize("run", ["", "../other", "a/b", ".hidden", "x" * 65])
def test_invalid_run_names_are_refused(storage: Storage, tmp_path: Path, run: str) -> None:
    with pytest.raises(CheckpointError, match="invalid run name"):
        load_checkpoint(storage, run, scratch=tmp_path / "in")


# Retention (FR-RLY-04)


def test_retention_keeps_the_last_two_checkpoints(
    make_trainer: TrainerFactory, quick: Config, storage: Storage, publish: Publisher
) -> None:
    assert quick.relay.retain_checkpoints == 2, "the SRS's proposed value is the default"
    trainer = make_trainer(quick)
    published: list[str] = []
    for number in range(4):
        train(trainer, 3)
        result = publish(storage, trainer, retain=quick.relay.retain_checkpoints)
        published.append(result.ref.directory)
        assert result.retention_error is None
        assert result.deleted == tuple(published[max(0, number - 2) : max(0, number - 1)])
        assert folders(storage) == published[-2:]
        assert listed(storage) == published[-2:][::-1]


def test_the_number_of_checkpoints_kept_can_be_set(
    make_trainer: TrainerFactory, quick: Config, storage: Storage, publish: Publisher
) -> None:
    trainer = make_trainer(quick)
    published = []
    for _ in range(5):
        train(trainer, 2)
        published.append(publish(storage, trainer, retain=3).ref.directory)
    assert folders(storage) == published[-3:]

    with pytest.raises(CheckpointError, match="at least one"):
        publish(storage, trainer, retain=0)
    with pytest.raises(ValueError, match="retain_checkpoints"):
        quick.with_overrides({"relay.retain_checkpoints": 0})


def test_a_checkpoint_a_result_record_names_is_never_deleted(
    make_trainer: TrainerFactory,
    quick: Config,
    storage: Storage,
    publish: Publisher,
    tmp_path: Path,
) -> None:
    trainer = make_trainer(quick)
    train(trainer, 3)
    gate = publish(storage, trainer).ref
    measured = trainer.snapshot()
    pass_line = {"gate": "G1", "metric": "val_loss", "threshold": 3.28, "direction": "<="}
    record = {
        "run": RUN,
        "metric": "val_loss",
        "checkpoint_checksum": gate.checksum,
        "pass_line": pass_line,
    }
    storage.put(f"runs/{RUN}/results/g1-val-loss.json", json.dumps(record).encode())

    published = []
    for _ in range(3):
        train(trainer, 3)
        published.append(publish(storage, trainer).ref.directory)
        # An evaluation in the middle of a run names a checkpoint and carries
        # no pass line. It is a record, and it protects nothing.
        check = {
            "run": RUN,
            "checkpoint_checksum": publish(storage, trainer).ref.checksum,
            "pass_line": None,
        }
        storage.put(f"runs/{RUN}/results/check-{len(published)}.json", json.dumps(check).encode())

    assert listed(storage) == published[-2:][::-1], "LATEST lists the newest two as always"
    assert folders(storage) == [gate.directory, *published[-2:]]
    # The gate checkpoint is still whole: every object matches its manifest.
    manifest = json.loads(storage.get(checkpoint_key(RUN, gate.directory, "manifest.json")))
    for name in CHECKPOINT_FILES:
        storage.get(
            checkpoint_key(RUN, gate.directory, name), sha256=manifest["files"][name]["sha256"]
        )
    assert measured.state["step"] == manifest["step"] == 3


@pytest.mark.parametrize(
    "content",
    [b"not json", b'{"metric": "val_loss"}', b'{"checkpoint_checksum": ""}', b"[1, 2]"],
    ids=["not-json", "no-checksum", "empty-checksum", "not-an-object"],
)
def test_a_result_record_that_cannot_be_read_stops_all_deletion(
    make_trainer: TrainerFactory,
    quick: Config,
    storage: Storage,
    publish: Publisher,
    content: bytes,
) -> None:
    """It may be the record that protects a gate checkpoint."""
    storage.put(f"runs/{RUN}/results/g1-val-loss.json", content)
    trainer = make_trainer(quick)
    published = []
    for _ in range(4):
        train(trainer, 3)
        result = publish(storage, trainer)
        published.append(result.ref.directory)
        assert result.deleted == ()
        assert result.retention_error is not None
        assert "no checkpoint is deleted" in result.retention_error

    assert folders(storage) == published, "nothing was deleted"
    assert listed(storage) == published[-2:][::-1], "and every publish still went through"


# The publish guard: a session that was taken over cannot publish


def test_a_session_that_was_taken_over_cannot_publish(
    make_trainer: TrainerFactory,
    quick: Config,
    storage: Storage,
    publish: Publisher,
    tmp_path: Path,
) -> None:
    old = make_trainer(quick, cache="old")
    train(old, 3)
    shared = publish(storage, old, epoch=1).ref

    # Another member takes over: the epoch rises, the checkpoints stay.
    assert fence(storage, RUN, epoch=2).checkpoints == (shared,)
    new = make_trainer(quick, cache="new")
    loaded = load_checkpoint(storage, RUN, scratch=tmp_path / "in")
    assert loaded is not None
    new.restore(loaded.snapshot)

    # The old session was only slow. It wakes up and tries to save.
    train(old, 3)
    before = storage.list_keys("")
    with pytest.raises(PublishConflictError, match="taken over"):
        publish(storage, old, epoch=1)
    assert storage.list_keys("") == before, "it uploaded nothing"
    assert listed(storage) == [shared.directory]

    train(new, 6)
    mine = publish(storage, new, epoch=2).ref
    assert listed(storage) == [mine.directory, shared.directory]

    # The old session stays locked out, whatever it tries later.
    with pytest.raises(PublishConflictError):
        publish(storage, old, epoch=1)
    assert listed(storage) == [mine.directory, shared.directory]


def test_a_takeover_that_lands_during_an_upload_still_blocks_the_publish(
    make_trainer: TrainerFactory,
    quick: Config,
    storage: Storage,
    publish: Publisher,
) -> None:
    """There is no window: the takeover arrives after the old session's last check."""
    old = make_trainer(quick, cache="old")
    train(old, 3)
    shared = publish(storage, old, epoch=1).ref
    train(old, 3)

    def takeover_before_the_switch(operation: str, key: str) -> None:
        if operation == "conditional_put":
            fence(storage, RUN, epoch=2)

    with pytest.raises(PublishConflictError, match="taken over"):
        publish(Hooked(storage, takeover_before_the_switch), old, epoch=1)

    found = read_latest(storage, RUN)
    assert found is not None
    assert found[0] == Latest(run=RUN, epoch=2, checkpoints=(shared,))
    orphan = "step-000000006-e0001"
    assert folders(storage) == [shared.directory, orphan], "its files are in a folder of its own"

    # The new holder's first publish removes what the old session left behind.
    new = make_trainer(quick, cache="new")
    new.restore(old.snapshot())
    train(new, 3)
    mine = publish(storage, new, epoch=2)
    assert orphan in mine.deleted
    assert folders(storage) == [shared.directory, mine.ref.directory]
    assert mine.ref.directory == "step-000000009-e0002"


def test_an_old_session_never_deletes_a_later_holders_folder(
    make_trainer: TrainerFactory, quick: Config, storage: Storage, publish: Publisher
) -> None:
    trainer = make_trainer(quick)
    train(trainer, 3)
    publish(storage, trainer, epoch=1)
    uploading = f"runs/{RUN}/checkpoints/step-000000006-e0002/weights"
    storage.put(uploading, b"a later holder's upload, not yet finished")
    storage.put(f"runs/{RUN}/checkpoints/not-a-checkpoint/readme", b"something else")

    found = read_latest(storage, RUN)
    assert found is not None
    assert apply_retention(storage, RUN, found[0], epoch=1) == ()
    assert storage.get(uploading)
    assert "not-a-checkpoint" in folders(storage), "only checkpoint folders are ever deleted"


def test_fencing_a_run_without_checkpoints_and_the_order_of_epochs(
    storage: Storage, tmp_path: Path
) -> None:
    assert read_latest(storage, RUN) is None
    assert fence(storage, RUN, epoch=3) == Latest(run=RUN, epoch=3, checkpoints=())
    assert load_checkpoint(storage, RUN, scratch=tmp_path / "in") is None, "still a new run"

    version = storage.get_versioned(latest_key(RUN))
    assert fence(storage, RUN, epoch=3).epoch == 3, "raising to the same epoch changes nothing"
    assert storage.get_versioned(latest_key(RUN)) == version

    with pytest.raises(PublishConflictError):
        fence(storage, RUN, epoch=2)
