"""The adapter to the Hugging Face client library (FR-RLY-13, NFR-07).

``HuggingFaceHub`` is the only code that talks to the real service, and it
cannot be run against it here. These tests replace the library's ``HfApi``
with a stand-in and check two things: what the adapter asks the library for,
and how it turns the library's answers and errors into this project's.

They say nothing about how the real service behaves. That is what
``enos relay check-store`` is for.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx2
import pytest
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
from huggingface_hub.errors import (
    HfHubHTTPError,
    RemoteEntryNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from huggingface_hub.hf_api import RepoFile, RepoFolder

from cassandra_enos.relay.hub import (
    HubConflictError,
    HubError,
    HubFile,
    HubRevisionGoneError,
    HuggingFaceHub,
    git_blob_id,
)

REPO = "cassandra-collective/enos-checkpoints"
HEAD = "a" * 40
OTHER = "b" * 40


def http_error(kind: type[HfHubHTTPError], status: int) -> HfHubHTTPError:
    request = httpx2.Request("POST", "https://hub.invalid/api")
    return kind(f"{status} from the Hub", response=httpx2.Response(status, request=request))


class StubApi:
    """Records every call, and answers from what the test put in."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.head = HEAD
        self.tree: list[Any] = []
        self.content: dict[str, bytes] = {}
        self.fail: dict[str, Exception] = {}

    def _record(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        self.calls.append((name, args, kwargs))
        if name in self.fail:
            raise self.fail[name]

    def list_repo_refs(self, *args: Any, **kwargs: Any) -> Any:
        self._record("list_repo_refs", args, kwargs)
        return SimpleNamespace(
            branches=[
                SimpleNamespace(name="other", target_commit=OTHER),
                SimpleNamespace(name="main", target_commit=self.head),
            ]
        )

    def get_paths_info(self, *args: Any, **kwargs: Any) -> Any:
        self._record("get_paths_info", args, kwargs)
        return self.tree

    def list_repo_tree(self, *args: Any, **kwargs: Any) -> Any:
        self._record("list_repo_tree", args, kwargs)
        return iter(self.tree)

    def hf_hub_download(self, repo_id: str, filename: str, **kwargs: Any) -> str:
        self._record("hf_hub_download", (repo_id, filename), kwargs)
        target = Path(kwargs["local_dir"]) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.content[filename])
        (Path(kwargs["local_dir"]) / ".cache").mkdir()
        return str(target)

    def create_commit(self, *args: Any, **kwargs: Any) -> Any:
        self._record("create_commit", args, kwargs)
        return SimpleNamespace(oid=OTHER)

    def super_squash_history(self, *args: Any, **kwargs: Any) -> None:
        self._record("super_squash_history", args, kwargs)

    def list_lfs_files(self, *args: Any, **kwargs: Any) -> Any:
        self._record("list_lfs_files", args, kwargs)
        return iter([SimpleNamespace(size=1000), SimpleNamespace(size=234)])

    def repo_info(self, *args: Any, **kwargs: Any) -> Any:
        self._record("repo_info", args, kwargs)
        return SimpleNamespace(private=True)

    def last(self, name: str) -> dict[str, Any]:
        return next(kwargs for call, _, kwargs in reversed(self.calls) if call == name)


@pytest.fixture
def api() -> StubApi:
    return StubApi()


@pytest.fixture
def hub(api: StubApi) -> HuggingFaceHub:
    return HuggingFaceHub(REPO, api=cast(HfApi, api))


# The library's record classes take the Hub's raw fields and have no typed
# constructor, so the type checker is told to let these three calls be.


def large_file(path: str = "runs/a/weights") -> RepoFile:
    lfs = {"size": 3000, "oid": "d" * 64, "pointerSize": 134}
    return RepoFile(path=path, size=3000, oid="c" * 40, lfs=lfs)  # type: ignore[no-untyped-call]


def small_file(path: str = "runs/a/LATEST") -> RepoFile:
    blob = git_blob_id(b'{"state": "free"}')
    return RepoFile(path=path, size=17, oid=blob)  # type: ignore[no-untyped-call]


def folder(path: str = "runs/a/checkpoints") -> RepoFolder:
    return RepoFolder(path=path, oid="e" * 40)  # type: ignore[no-untyped-call]


def test_the_head_is_the_newest_commit_of_the_branch(hub: HuggingFaceHub, api: StubApi) -> None:
    assert hub.head() == HEAD
    assert api.calls[-1] == ("list_repo_refs", (REPO,), {"repo_type": "model"})
    other = HuggingFaceHub(REPO, api=cast(HfApi, api), branch="missing")
    with pytest.raises(HubError, match="no branch 'missing'"):
        other.head()


def test_a_files_record_carries_the_checksum_the_hub_reports(
    hub: HuggingFaceHub, api: StubApi
) -> None:
    api.tree = [large_file(), small_file(), folder()]
    assert hub.info("runs/a/weights", revision=HEAD) == HubFile(
        path="runs/a/weights", size=3000, blob_id="c" * 40, sha256="d" * 64
    )
    small = hub.info("runs/a/LATEST", revision=HEAD)
    assert small is not None
    assert (small.sha256, small.blob_id) == (None, git_blob_id(b'{"state": "free"}'))
    assert hub.info("runs/a/missing", revision=HEAD) is None
    assert api.last("get_paths_info") == {"revision": HEAD, "repo_type": "model"}

    assert [item.path for item in hub.files("runs/a", revision=HEAD)] == [
        "runs/a/weights",
        "runs/a/LATEST",
    ], "folders are not files"
    assert api.last("list_repo_tree") == {
        "path_in_repo": "runs/a",
        "recursive": True,
        "revision": HEAD,
        "repo_type": "model",
    }
    hub.files("", revision=HEAD)
    assert api.last("list_repo_tree")["path_in_repo"] is None

    api.fail["list_repo_tree"] = http_error(RemoteEntryNotFoundError, 404)
    assert hub.files("runs/never", revision=HEAD) == [], "a folder that does not exist is empty"


def test_a_download_is_pinned_to_a_commit_and_leaves_nothing_behind(
    hub: HuggingFaceHub, api: StubApi, tmp_path: Path
) -> None:
    api.content["runs/a/weights"] = b"tensor bytes"
    destination = tmp_path / "scratch" / "weights"
    assert hub.download("runs/a/weights", destination, revision=HEAD)
    assert destination.read_bytes() == b"tensor bytes"
    assert [path.name for path in destination.parent.iterdir()] == ["weights"]
    asked = api.last("hf_hub_download")
    assert (asked["revision"], asked["repo_type"]) == (HEAD, "model")

    assert hub.read("runs/a/weights", revision=HEAD) == b"tensor bytes"

    api.fail["hf_hub_download"] = http_error(RemoteEntryNotFoundError, 404)
    assert not hub.download("runs/a/missing", tmp_path / "scratch" / "missing", revision=HEAD)
    assert hub.read("runs/a/missing", revision=HEAD) is None
    assert [path.name for path in destination.parent.iterdir()] == ["weights"]


def test_a_commit_names_its_parent_and_returns_the_new_head(
    hub: HuggingFaceHub, api: StubApi, tmp_path: Path
) -> None:
    source = tmp_path / "weights"
    source.write_bytes(b"tensor bytes")
    made = hub.commit(
        add={"runs/a/LATEST": b"{}", "runs/a/weights": source},
        delete=["runs/a/old"],
        parent=HEAD,
        message="publish",
    )
    assert made == OTHER
    _, args, kwargs = api.calls[-1]
    assert args[0] == REPO
    operations = args[1]
    assert [type(operation) for operation in operations] == [
        CommitOperationAdd,
        CommitOperationAdd,
        CommitOperationDelete,
    ]
    assert [operation.path_in_repo for operation in operations] == [
        "runs/a/LATEST",
        "runs/a/weights",
        "runs/a/old",
    ]
    assert operations[0].path_or_fileobj == b"{}"
    assert operations[1].path_or_fileobj == str(source), "a file is uploaded from disk"
    assert kwargs == {
        "commit_message": "publish",
        "revision": "main",
        "parent_commit": HEAD,
        "repo_type": "model",
    }

    hub.commit(add={"runs/a/x": b"x"}, delete=[], parent=None, message="put")
    assert api.last("create_commit")["parent_commit"] is None


def test_a_checkpoint_goes_to_the_library_as_one_commit_and_leaves_as_one(
    hub: HuggingFaceHub, api: StubApi, tmp_path: Path
) -> None:
    """What ``HubStorage.put_files`` and ``delete_many`` send: several files, one call."""
    names = ["weights", "optimizer", "state.json", "manifest.json"]
    sources = {}
    for name in names:
        sources[f"runs/a/checkpoints/step-1/{name}"] = tmp_path / name
        (tmp_path / name).write_bytes(name.encode())
    calls = len(api.calls)

    hub.commit(add=sources, delete=[], parent=None, message="put 4 objects")

    assert len(api.calls) == calls + 1
    operations = api.calls[-1][1][1]
    assert [type(operation) for operation in operations] == [CommitOperationAdd] * 4
    assert [operation.path_in_repo for operation in operations] == list(sources)
    assert [operation.path_or_fileobj for operation in operations] == [
        str(source) for source in sources.values()
    ], "every file is uploaded from disk, none is read into memory here"

    hub.commit(add={}, delete=list(sources), parent=None, message="delete 4 objects")

    assert len(api.calls) == calls + 2
    operations = api.calls[-1][1][1]
    assert [type(operation) for operation in operations] == [CommitOperationDelete] * 4
    assert [operation.path_in_repo for operation in operations] == list(sources)


@pytest.mark.parametrize("status", [412, 409, 400, 500], ids=lambda status: f"http-{status}")
def test_a_refused_commit_is_a_conflict_when_the_head_has_moved_whatever_the_error(
    hub: HuggingFaceHub, api: StubApi, status: int
) -> None:
    """Nobody has seen which error the real service gives. The head itself is asked."""
    api.fail["create_commit"] = http_error(HfHubHTTPError, status)

    api.head = OTHER
    with pytest.raises(HubConflictError, match="the head is no longer aaaaaaaaaaaa"):
        hub.commit(add={"runs/a/LATEST": b"{}"}, delete=[], parent=HEAD, message="switch")

    # The head did not move: the Hub failed for another reason.
    api.head = HEAD
    with pytest.raises(HubError) as failure:
        hub.commit(add={"runs/a/LATEST": b"{}"}, delete=[], parent=HEAD, message="switch")
    assert not isinstance(failure.value, HubConflictError)

    # Without a parent there is nothing to conflict with.
    api.head = OTHER
    with pytest.raises(HubError) as failure:
        hub.commit(add={"runs/a/LATEST": b"{}"}, delete=[], parent=None, message="put")
    assert not isinstance(failure.value, HubConflictError)


def test_a_parent_that_no_longer_exists_is_a_conflict(hub: HuggingFaceHub, api: StubApi) -> None:
    """The history was squashed after the head was read."""
    api.fail["create_commit"] = http_error(RevisionNotFoundError, 404)
    with pytest.raises(HubConflictError, match="no longer exists"):
        hub.commit(add={"runs/a/LATEST": b"{}"}, delete=[], parent=HEAD, message="switch")


def test_the_librarys_errors_become_this_projects(hub: HuggingFaceHub, api: StubApi) -> None:
    api.fail["get_paths_info"] = http_error(RevisionNotFoundError, 404)
    with pytest.raises(HubRevisionGoneError):
        hub.info("runs/a/LATEST", revision=HEAD)

    api.fail["list_repo_refs"] = http_error(RepositoryNotFoundError, 401)
    with pytest.raises(HubError, match="Is the HF_TOKEN of a member with access set"):
        hub.head()

    api.fail["list_lfs_files"] = ConnectionError("the network is down")
    with pytest.raises(HubError, match="measuring storage failed: ConnectionError"):
        hub.stored_bytes()

    api.fail["create_commit"] = TimeoutError("timed out")
    with pytest.raises(HubError, match="TimeoutError"):
        hub.commit(add={"runs/a/x": b"x"}, delete=[], parent=None, message="put")


def test_squash_storage_and_privacy_ask_the_library(hub: HuggingFaceHub, api: StubApi) -> None:
    hub.squash("compact")
    assert api.calls[-1] == (
        "super_squash_history",
        (REPO,),
        {"branch": "main", "commit_message": "compact", "repo_type": "model"},
    )
    assert hub.stored_bytes() == 1234
    assert hub.is_private()


def test_the_adapter_never_handles_a_token(
    hub: HuggingFaceHub, api: StubApi, tmp_path: Path
) -> None:
    """NFR-07: the library reads HF_TOKEN from the environment. This code never sees it."""
    api.tree = [small_file()]
    api.content["runs/a/LATEST"] = b"{}"
    hub.head()
    hub.info("runs/a/LATEST", revision=HEAD)
    hub.files("runs/a", revision=HEAD)
    hub.read("runs/a/LATEST", revision=HEAD)
    hub.download("runs/a/LATEST", tmp_path / "LATEST", revision=HEAD)
    hub.commit(add={"runs/a/x": b"x"}, delete=["runs/a/y"], parent=HEAD, message="commit")
    hub.squash("compact")
    hub.stored_bytes()
    hub.is_private()

    assert {name for name, _, _ in api.calls} == {
        "list_repo_refs",
        "get_paths_info",
        "list_repo_tree",
        "hf_hub_download",
        "create_commit",
        "super_squash_history",
        "list_lfs_files",
        "repo_info",
    }
    for name, _, kwargs in api.calls:
        assert "token" not in kwargs, name
    source = Path("src/cassandra_enos/relay/hub.py").read_text(encoding="utf-8")
    assert "token=" not in source
    assert "os.environ" not in source
    assert "getenv" not in source
