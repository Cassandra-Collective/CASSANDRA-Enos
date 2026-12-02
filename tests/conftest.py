"""Shared fixtures. Every test runs on a CPU with a tiny model or no model at all."""

import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from cassandra_enos.clock import FakeClock
from cassandra_enos.config import Config
from cassandra_enos.provenance import CodeState

# No test may reach Hugging Face. The client library reads this when it is first
# imported, and would otherwise use a login saved on the machine without asking.
os.environ["HF_HUB_OFFLINE"] = "1"

REPO = Path(__file__).resolve().parents[1]
CORPUS_MANIFEST = REPO / "data" / "synthetic-english" / "manifest.toml"
CLEAN_CODE = CodeState(commit="c" * 40, dirty=False)


@pytest.fixture(autouse=True, scope="session")
def _limit_threads() -> None:
    torch.set_num_threads(2)


@pytest.fixture(scope="session")
def tiny_config() -> Config:
    return Config.named("tiny")


class TickingClock(FakeClock):
    """A fake clock that moves forward by a fixed amount every time it is read."""

    def __init__(self, tick: float) -> None:
        super().__init__()
        self._tick = tick

    def monotonic(self) -> float:
        self.advance(self._tick)
        return super().monotonic()


# Factories for a checked run setup and for a trainer on the tiny model. Each
# call gets its own cache folder under the test's temporary directory.
SetupFactory = Callable[..., Any]
TrainerFactory = Callable[..., Any]


@pytest.fixture
def make_setup(tmp_path: Path, tiny_config: Config) -> SetupFactory:
    from cassandra_enos.run import prepare_run

    def factory(
        config: Config | None = None, *, seed: int = 0, cache: str = "cache", **kwargs: Any
    ) -> Any:
        kwargs.setdefault("code", CLEAN_CODE)
        return prepare_run(config or tiny_config, seed=seed, cache_dir=tmp_path / cache, **kwargs)

    return factory


@pytest.fixture
def make_trainer(make_setup: SetupFactory) -> TrainerFactory:
    from cassandra_enos.metrics import ListSink
    from cassandra_enos.trainer import Trainer

    def factory(
        config: Config | None = None,
        *,
        seed: int = 0,
        clock: FakeClock | None = None,
        compile_model: bool = False,
        **kwargs: Any,
    ) -> Any:
        return Trainer(
            make_setup(config, seed=seed, **kwargs),
            clock=clock or FakeClock(),
            metrics=ListSink(),
            compile_model=compile_model,
        )

    return factory


_GIT_IDENTITY = (
    "-c", "user.name=test",
    "-c", "user.email=test@example.invalid",
    "-c", "commit.gpgsign=false",
    "-c", "init.defaultBranch=main",
)  # fmt: skip


def git(repo: Path, *args: str) -> str:
    """Run git in a scratch repository with a fixed identity and no signing."""
    result = subprocess.run(
        ["git", "-C", str(repo), *_GIT_IDENTITY, *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


@pytest.fixture
def scratch_repo(tmp_path: Path) -> Path:
    """An empty git repository with one commit."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / "README").write_text("scratch\n")
    git(repo, "add", "README")
    git(repo, "commit", "-q", "-m", "first")
    return repo
