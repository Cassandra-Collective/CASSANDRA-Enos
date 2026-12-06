"""The trial of deterministic mode, on a CPU with the tiny model (NFR-01, FR-RLY-16).

Everything here validates the trial's own code: that its tasks run, that the
exact comparisons can come out both ways, and that a session finds what an
earlier one left. On a CPU in fp32 a run repeats whatever the mode, so no test
here says anything about a GPU. That is what the two sessions on Colab are
for.
"""

import copy
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import torch

from cassandra_enos import cli
from cassandra_enos.clock import FakeClock
from cassandra_enos.config import Config
from cassandra_enos.device import cpu_device
from cassandra_enos.metrics import ListSink
from cassandra_enos.probe import repeat
from cassandra_enos.probe.harness import (
    ProbeError,
    ProbeOptions,
    ProbeReport,
    SubprocessRunner,
    TaskError,
    run_probe,
)
from cassandra_enos.probe.plan import (
    REPEAT_ENVIRONMENT,
    REPEAT_LOCAL_STORE,
    build_plan,
    describe,
    environment_task,
    repeat_key,
    repeat_run_name,
    repeat_run_task,
    repeat_store_task,
    repeat_tasks,
)
from cassandra_enos.probe.results import (
    RESULTS_SCHEMA,
    ResultsFile,
    done_tasks,
    parse,
    results_key,
)
from cassandra_enos.probe.worker import Context, run_task
from cassandra_enos.provenance import CodeState
from cassandra_enos.relay.hf import HubStorage
from cassandra_enos.relay.local import LocalFolderStorage
from cassandra_enos.relay.stores import StoreNameError, open_named_store
from cassandra_enos.state import tensor_digest
from cassandra_enos.trainer import SegmentBudget, Trainer

from .conftest import CLEAN_CODE
from .fake_hub import FakeHub
from .test_probe_harness import environment

JsonDict = dict[str, Any]
TINY = build_plan("repeat-tiny")
PART_1 = ["list", "det-a", "det-b", "plain-a", "plain-b", "det-resume", "forward-det",
          "forward-plain", "upload"]  # fmt: skip
NORMAL_PAIR = "normal mode, twice on this machine (expected to differ on a GPU)"
STATE_PARTS = ("weights", "optimizer", "other state")


def state(where: str, value: bool | None) -> dict[str, bool | None]:
    """What a comparison of two states holds: one check for each part."""
    return {f"{part} {where}": value for part in STATE_PARTS}


PART_2 = ["download", "list", "det-a", "det-resume", "forward-det", "forward-plain", "remove"]


@pytest.fixture(autouse=True)
def _pytorch_s_switch_is_put_back() -> Iterator[None]:
    """The switch belongs to the whole process: no test may leave it on."""
    yield
    assert torch.are_deterministic_algorithms_enabled() is False, "a test left the switch on"
    torch.use_deterministic_algorithms(False)


def context() -> Context:
    return Context(device=cpu_device(), code=CLEAN_CODE)


# The digest


def test_one_changed_bit_changes_the_digest() -> None:
    tensors = {
        "weights": torch.arange(6, dtype=torch.float32).reshape(2, 3),
        "scalar": torch.ones(()),
        "half": torch.zeros(3, dtype=torch.bfloat16),
        "empty": torch.zeros(0),
    }
    digest = tensor_digest(tensors)
    assert tensor_digest({name: value.clone() for name, value in tensors.items()}) == digest
    # The same tensors in another order of insertion are the same state.
    assert tensor_digest(dict(reversed(list(tensors.items())))) == digest
    flipped = {name: value.clone() for name, value in tensors.items()}
    flipped["weights"].view(torch.int32)[1, 2] ^= 1
    assert tensor_digest(flipped) != digest
    # The same bytes under another name, type or shape are another state.
    renamed = {("other" if name == "scalar" else name): value for name, value in tensors.items()}
    assert tensor_digest(renamed) != digest
    reshaped = {**tensors, "weights": tensors["weights"].reshape(3, 2)}
    assert tensor_digest(reshaped) != digest
    retyped = {**tensors, "weights": tensors["weights"].view(torch.int32)}
    assert tensor_digest(retyped) != digest


def test_a_snapshot_s_digest_follows_every_part_of_the_state(make_trainer: Any) -> None:
    trainer: Trainer = make_trainer()
    trainer.train(SegmentBudget(max_steps=2))
    first = trainer.snapshot()
    digest = first.digest()
    assert set(digest) == {"weights", "optimizer", "state", "all"}
    assert trainer.snapshot().digest() == digest, "taking a snapshot changes nothing"

    def changed(part: str, change: Callable[[Any], None]) -> None:
        other = copy.deepcopy(first)
        change(other)
        after = other.digest()
        assert after[part] != digest[part]
        assert after["all"] != digest["all"]
        assert all(after[name] == digest[name] for name in digest if name not in (part, "all"))

    def flip(tensors: dict[str, torch.Tensor]) -> None:
        name = next(
            key for key, value in tensors.items() if value.numel() and value.is_floating_point()
        )
        tensors[name].reshape(-1).view(torch.uint8)[0] ^= 1

    changed("weights", lambda snapshot: flip(snapshot.weights))
    changed("optimizer", lambda snapshot: flip(snapshot.optimizer))
    changed("state", lambda snapshot: snapshot.state.update(step=snapshot.state["step"] + 1))
    cursor = dict(first.state["cursor"])
    changed("state", lambda snapshot: snapshot.state.update(cursor={**cursor, "moved": True}))
    # One more step is another state in every part.
    trainer.train(SegmentBudget(max_steps=1))
    later = trainer.snapshot().digest()
    assert all(later[name] != digest[name] for name in digest)


# The trainer's switch


def test_the_switch_is_off_unless_asked_for(make_trainer: Any, make_setup: Any) -> None:
    plain: Trainer = make_trainer()
    assert plain.deterministic is False
    assert torch.are_deterministic_algorithms_enabled() is False
    try:
        trainer = Trainer(make_setup(), clock=FakeClock(), metrics=ListSink(), deterministic=True)
        assert trainer.deterministic is True
        assert torch.are_deterministic_algorithms_enabled() is True
        assert torch.is_deterministic_algorithms_warn_only_enabled() is False
        trainer.train(SegmentBudget(max_steps=2))
    finally:
        torch.use_deterministic_algorithms(False)


# The plan


def test_the_repeat_plans_hold_the_trial_and_no_grid() -> None:
    plan = build_plan("repeat")
    assert (plan.purpose, plan.precision, plan.allow_mixed_precision) == ("measure", "bf16", False)
    assert plan.rows == ()
    assert plan.compiled == ()
    assert plan.first_contact is None
    assert plan.repeat is not None
    assert (plan.repeat.config, plan.repeat.steps, plan.repeat.save_at) == ("accept", 40, 20)
    assert plan.repeat.overrides == ()
    smoke = build_plan("repeat-smoke")
    assert (smoke.purpose, smoke.allow_mixed_precision) == ("smoke", True)
    assert TINY.purpose == "tiny"
    assert TINY.repeat is not None
    assert TINY.repeat.config == "tiny"

    for part, names in ((1, PART_1), (2, PART_2)):
        tasks = repeat_tasks(plan, part, store="hf:a/b", run="probe-x")
        assert [task["key"] for task in tasks] == [repeat_key(part, name) for name in names]
        # Every child gets what PyTorch asks for before CUDA starts.
        assert all(task["environment"] == REPEAT_ENVIRONMENT for task in tasks)
        assert all(task["part"] == part for task in tasks)
    assert "CUBLAS_WORKSPACE_CONFIG" in REPEAT_ENVIRONMENT
    # The second session's keys are its own: it is never skipped for the first's lines.
    first = {task["key"] for task in repeat_tasks(plan, 1, store="s", run="r")}
    second = {task["key"] for task in repeat_tasks(plan, 2, store="s", run="r")}
    assert not first & second
    text = "\n".join(describe(plan))
    assert "config accept, 40 steps, state saved at step 20" in text
    assert "part 2: download, list, det-a, det-resume, forward-det, forward-plain, remove" in text
    assert repeat_run_name("repeat") == "probe-repeat"


def test_the_measured_run_is_the_acceptance_config_itself() -> None:
    """Logging every step does not make it another run: the hash is the config's."""
    plan = build_plan("repeat")
    task = repeat_run_task(plan, 1, "det-a", deterministic=True)
    assert repeat._config(task).canonical_hash() == Config.named("accept").canonical_hash()
    assert repeat._config(task).log.log_interval == 1
    # The smoke run's is another, and it never counts as a measurement.
    smoke = repeat_run_task(build_plan("repeat-smoke"), 1, "det-a", deterministic=True)
    assert repeat._config(smoke).train.micro_batch == 4
    assert repeat._config(smoke).train.allow_mixed_precision is True


# One task


def test_a_run_reports_exact_losses_and_the_state_at_two_points(tmp_path: Path) -> None:
    task = repeat_run_task(TINY, 1, "det-a", deterministic=True, save=True)
    result = run_task(task, tmp_path, context())
    assert result["status"] == "ok"
    assert (result["deterministic"], result["resumed"], result["first_step"]) == (True, False, 1)
    assert len(result["losses_hex"]) == 8
    assert all(float.fromhex(value) > 0 for value in result["losses_hex"])
    assert (result["middle"]["step"], result["end"]["step"]) == (4, 8)
    # Each field of the rest of the state has a digest of its own, so a difference has a name.
    fields = result["middle"]["state_fields"]
    assert {"step", "tokens_trained", "code_commit", "seed", "config_hash"} <= set(fields)
    assert {"rng.torch", "rng.python", "rng.numpy", "rng.cuda"} <= set(fields)
    assert any(name.startswith("cursor.") for name in fields)
    assert any(name.startswith("optimizer.") for name in fields)
    changed = {name for name in fields if fields[name] != result["end"]["state_fields"].get(name)}
    assert {"step", "tokens_trained"} <= changed
    assert not {"seed", "config_hash", "code_commit"} & changed
    assert result["middle"]["digest"]["all"] != result["end"]["digest"]["all"]
    assert float.fromhex(result["middle"]["forward_loss_hex"]) == result["middle"]["forward_loss"]
    assert result["config_hash"] == Config.named("tiny").canonical_hash()
    assert (tmp_path / REPEAT_LOCAL_STORE).is_dir()

    resumed = run_task(
        repeat_run_task(TINY, 1, "det-resume", deterministic=True, resume=True), tmp_path, context()
    )
    assert (resumed["status"], resumed["resumed"], resumed["first_step"]) == ("ok", True, 5)
    # The state the trainer rebuilt is the state that was saved, and so is what follows.
    assert resumed["loaded_digest"] == result["middle"]["digest"]
    assert resumed["middle"] == result["middle"]
    assert resumed["losses_hex"] == result["losses_hex"][4:]
    assert resumed["end"]["digest"] == result["end"]["digest"]


def test_a_resume_with_no_checkpoint_is_an_error_and_not_a_result(tmp_path: Path) -> None:
    task = repeat_run_task(TINY, 1, "det-resume", deterministic=True, resume=True)
    with pytest.raises(RuntimeError, match="not in the scratch folder"):
        run_task(task, tmp_path, context())


def test_an_operation_pytorch_refuses_is_a_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    message = (
        "index_add_cuda_ does not have a deterministic implementation, but you set "
        "'torch.use_deterministic_algorithms(True)'."
    )

    def refuse(self: Trainer, budget: SegmentBudget | None = None) -> None:
        raise RuntimeError(message)

    monkeypatch.setattr(Trainer, "train", refuse)
    task = repeat_run_task(TINY, 1, "det-a", deterministic=True)
    result = run_task(task, tmp_path, context())
    assert result["status"] == "not_deterministic"
    assert result["message"] == message
    assert "losses_hex" not in result
    # A rerun does not try it again: it is a result about the card and the model.
    line = {"kind": "repeat_run", "key": task["key"], "status": "not_deterministic",
            "gpu_type": "L4", "purpose": "measure", "precision": "bf16"}  # fmt: skip
    assert task["key"] in done_tasks([line], gpu_type="L4", purpose="measure", precision="bf16")

    # Any other failure is an error, and is raised.
    def break_(self: Trainer, budget: SegmentBudget | None = None) -> None:
        raise RuntimeError("CUDA error: something else")

    monkeypatch.setattr(Trainer, "train", break_)
    with pytest.raises(RuntimeError, match="something else"):
        run_task(task, tmp_path, context())


def test_the_listing_run_names_what_only_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_train = Trainer.train
    seen: list[tuple[bool, bool]] = []

    def train(self: Trainer, budget: SegmentBudget | None = None) -> Any:
        seen.append(
            (
                torch.are_deterministic_algorithms_enabled(),
                torch.is_deterministic_algorithms_warn_only_enabled(),
            )
        )
        warnings.warn(
            "cumsum_cuda_kernel does not have a deterministic implementation", stacklevel=1
        )
        warnings.warn("something about another matter", stacklevel=1)
        return real_train(self, budget)

    monkeypatch.setattr(Trainer, "train", train)
    result = run_task(repeat_tasks(TINY, 1, store="s", run="r")[0], tmp_path, context())
    assert seen == [(True, True)], "the listing run warns and does not stop"
    assert result["status"] == "ok"
    assert result["steps_trained"] == 2
    assert result["not_deterministic"] == [
        "cumsum_cuda_kernel does not have a deterministic implementation"
    ]
    assert result["other_warnings"] >= 1


# A whole trial, with the real tasks in this process


class InProcess:
    """Runs the real tasks here, on the CPU. Any exception is a task error."""

    def __init__(self, scratch: Path, *, stop_at: str | None = None) -> None:
        self.scratch = scratch
        self.stop_at = stop_at
        self.calls: list[str] = []

    def __call__(self, task: JsonDict) -> JsonDict:
        if task["key"] == self.stop_at:
            raise KeyboardInterrupt
        self.calls.append(task["key"])
        try:
            return run_task(task, self.scratch, context())
        except Exception as error:
            raise TaskError(str(error), returncode=1, output=repr(error)) from error


class Trial:
    """One store and, for each runtime, a scratch folder of its own."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.store = tmp_path / "store"
        self.said: list[str] = []

    def run(
        self, part: int, runtime: str, *, runner: Any = None, **more: Any
    ) -> tuple[ProbeReport, Any]:
        scratch = self.tmp_path / runtime
        runner = runner or InProcess(scratch / "repeat", stop_at=more.pop("stop_at", None))
        options: dict[str, Any] = {
            "account": "owner", "grid": "repeat-tiny", "part": part, "name": "repeat",
            "scratch": scratch, "store_name": str(self.store),
        }  # fmt: skip
        options.update(more)
        self.said.clear()
        report = run_probe(
            LocalFolderStorage(self.store),
            ProbeOptions(**options),
            runner=runner,
            code=CLEAN_CODE,
            say=self.said.append,
        )
        return report, runner

    def lines(self) -> list[JsonDict]:
        found = LocalFolderStorage(self.store).get_versioned(results_key("repeat"))
        return [] if found is None else parse(found.data)

    def comparisons(self, part: int) -> dict[str, JsonDict]:
        prefix = repeat_key(part, "compare/")
        return {
            line["key"][len(prefix) :]: line
            for line in self.lines()
            if line["kind"] == "comparison" and line["key"].startswith(prefix)
        }

    @property
    def text(self) -> str:
        return "\n".join(self.said)


def test_the_whole_trial_on_a_cpu_in_two_sessions(tmp_path: Path) -> None:
    """Both parts with the real tasks, the second from another scratch folder.

    Validates the trial's code only. On a CPU in fp32 every run repeats.
    """
    trial = Trial(tmp_path)
    report, runner = trial.run(1, "runtime-1")
    assert report.complete, trial.text
    assert runner.calls == ["environment", *(repeat_key(1, name) for name in PART_1)]
    first = trial.comparisons(1)
    assert set(first) == {
        "deterministic, twice on this machine",
        "deterministic, resumed in a new process",
        "normal mode, twice on this machine (expected to differ on a GPU)",
        "forward loss in deterministic mode, against the deterministic run that saved it",
        "forward loss in normal mode, against the deterministic run that saved it",
    }
    assert all(line["status"] == "ok" for line in first.values()), trial.text
    resumed = first["deterministic, resumed in a new process"]["result"]["checks"]
    assert resumed == {
        **state("rebuilt from the checkpoint", True),
        "forward loss after the load": True,
        "losses of the steps after": True,
        **state("at the end", True),
    }
    assert all(line["measurement"] is False for line in trial.lines())
    # The checkpoint is in the store, under the trial's own run.
    store = LocalFolderStorage(trial.store)
    assert store.list_keys("runs/probe-repeat/")

    # Another runtime: nothing in its scratch folder, everything through the store.
    report, runner = trial.run(2, "runtime-2")
    assert report.complete, trial.text
    assert runner.calls == ["environment", *(repeat_key(2, name) for name in PART_2)]
    assert report.skipped == 0, "the second part is never skipped for the first's lines"
    second = trial.comparisons(2)
    assert set(second) == {
        "machine",
        "deterministic, on the two machines",
        "the checkpoint, through the store",
        "deterministic, resumed on the second machine",
        "forward loss on the two machines, deterministic mode",
        "forward loss on the two machines, normal mode",
    }
    assert all(line["status"] == "ok" for name, line in second.items() if name != "machine"), (
        trial.text
    )
    # The checkpoint left the store with the trial; its results file stays.
    assert store.list_keys("runs/probe-repeat/") == []
    assert store.get_versioned(results_key("repeat")) is not None

    # The same command again in the first runtime: all of it is recorded.
    report, runner = trial.run(1, "runtime-1")
    assert runner.calls == ["environment"]
    assert report.skipped == len(PART_1)


def test_a_new_runtime_makes_the_checkpoint_again(tmp_path: Path) -> None:
    """A session lost after the save: its runtime's disk is gone with it."""
    trial = Trial(tmp_path)
    report, runner = trial.run(1, "runtime-1", stop_at=repeat_key(1, "det-resume"))
    assert report.stop_reason == "interrupted"
    assert runner.calls[-1] == repeat_key(1, "plain-b")
    report, runner = trial.run(1, "runtime-1b")
    assert report.complete, trial.text
    # Its lines must all be one machine's, so the part starts again: nothing is skipped.
    assert runner.calls == ["environment", *(repeat_key(1, name) for name in PART_1)]
    assert report.skipped == 0
    assert "the part is run again from its start" in trial.text
    newest = {line["key"]: line for line in trial.lines() if line["kind"] == "repeat_run"}
    sessions = {line["session"] for line in newest.values()}
    assert len(sessions) == 1, "the pair that is compared comes from one session"
    # det-a saves the checkpoint; plain-a finds it there and saves nothing.
    assert "checkpoint_checksum" in newest[repeat_key(1, "det-a")]["result"]
    assert "checkpoint_checksum" not in newest[repeat_key(1, "plain-a")]["result"]


def test_a_runtime_lost_late_in_a_part_starts_the_part_again(tmp_path: Path) -> None:
    """Cut off after the resume: the forward losses and the upload are still to come."""
    trial = Trial(tmp_path)
    report, runner = trial.run(1, "runtime-1", stop_at=repeat_key(1, "forward-plain"))
    assert report.stop_reason == "interrupted"
    report, runner = trial.run(1, "runtime-1b")
    assert report.complete, trial.text
    assert runner.calls == ["environment", *(repeat_key(1, name) for name in PART_1)]
    # In the same runtime a cut-off part is only finished: the checkpoint is still there.
    other = Trial(tmp_path / "other")
    other.run(1, "runtime-1", stop_at=repeat_key(1, "forward-plain"))
    report, runner = other.run(1, "runtime-1")
    assert report.complete, other.text
    assert runner.calls == [
        "environment", repeat_key(1, "forward-plain"), repeat_key(1, "upload"),
    ]  # fmt: skip


# The comparisons, on stand-in results that differ


def point(step: int, tag: str) -> JsonDict:
    return {
        "step": step,
        "digest": {"weights": tag, "optimizer": tag, "state": tag, "all": tag},
        "state_fields": {"step": str(step), "rng.cuda": tag, "code_commit": "c"},
        "forward_loss": 1.5,
        "forward_loss_hex": (1.5).hex(),
    }


class StandIn:
    """Answers each task of the trial from a table, changed by ``alter``."""

    def __init__(
        self, alter: Callable[[str, JsonDict], JsonDict | None] = lambda key, result: result, *,
        env: JsonDict | None = None, plain_saves: bool = False,
    ) -> None:  # fmt: skip
        self.alter = alter
        # Whether the normal-mode run finds no checkpoint and saves its own.
        self.plain_saves = plain_saves
        self.env = env or {**environment("L4"), "gpu_uuid": "GPU-1"}
        self.calls: list[str] = []

    def __call__(self, task: JsonDict) -> JsonDict:
        kind, key = task["kind"], task["key"]
        if kind == "environment":
            return dict(self.env)
        self.calls.append(key)
        result: JsonDict
        if kind == "repeat_list":
            result = {"status": "ok", "not_deterministic": []}
        elif kind == "repeat_run":
            losses = [float(step).hex() for step in range(1, task["steps"] + 1)]
            result = {
                "status": "ok",
                "losses_hex": losses[task["save_at"] :] if task["resume"] else losses,
                "middle": point(task["save_at"], "middle"),
                "end": point(task["steps"], "end"),
                "tokens_per_second": 1000.0 if task["deterministic"] else 2000.0,
            }
            if task["save"] or (task["save_if_missing"] and self.plain_saves):
                result["checkpoint_checksum"] = "a checksum"
        elif kind == "repeat_forward":
            result = {
                "status": "ok",
                "digest": point(0, "middle")["digest"],
                "forward_loss_hex": (1.5).hex(),
                "repeats_in_this_process": True,
            }
        else:
            result = {"status": "ok", "seconds": 1.0, "digest": point(0, "middle")["digest"]}
        altered = self.alter(key, result)
        if altered is None:
            raise TaskError("the process ended with code 1 and no result", returncode=1)
        return altered


def stand_in_trial(
    tmp_path: Path, part: int, runner: StandIn, **more: Any
) -> tuple[Trial, ProbeReport]:
    trial = Trial(tmp_path)
    more.setdefault("grid", "repeat")
    more.setdefault("burn_rate", 2.73)
    more.setdefault("clock", None)
    clock = more.pop("clock") or FakeClock()
    code = more.pop("code", CLEAN_CODE)
    scratch = tmp_path / f"runtime-{part}"
    (scratch / "repeat" / REPEAT_LOCAL_STORE).mkdir(parents=True, exist_ok=True)
    report = run_probe(
        LocalFolderStorage(trial.store),
        ProbeOptions(
            account="owner",
            part=part,
            name="repeat",
            scratch=scratch,
            store_name="hf:org/repo",
            **more,
        ),
        runner=runner,
        clock=clock,
        code=code,
        say=trial.said.append,
    )
    return trial, report


def test_a_pair_that_differs_is_said_and_recorded(tmp_path: Path) -> None:
    def alter(key: str, result: JsonDict) -> JsonDict:
        if key == repeat_key(1, "plain-b"):
            # As on a GPU: the losses part at step 3, and the state after them.
            result["losses_hex"][2:] = [float(-step).hex() for step in range(3, 41)]
            result["middle"] = point(20, "another middle")
            result["end"] = point(40, "another end")
        if key == repeat_key(1, "det-resume"):
            result["losses_hex"][4] = (99.0).hex()
            result["end"] = point(40, "another end")
        return result

    trial, report = stand_in_trial(tmp_path, 1, StandIn(alter))
    assert report.complete
    found = trial.comparisons(1)
    assert found["deterministic, twice on this machine"]["status"] == "ok"
    plain = found[NORMAL_PAIR]
    assert plain["status"] == "differs"
    assert plain["result"]["first_step_that_differs"] == 3
    # A state that differs names the fields that do.
    assert plain["result"]["other_state_fields_that_differ_at_the_save_point"] == ["rng.cuda"]
    assert plain["result"]["other_state_fields_that_differ_at_the_end"] == ["rng.cuda"]
    assert "other state, at the save point: rng.cuda" in trial.text
    assert plain["result"]["expected_to_differ"] is True
    assert plain["result"]["checks"] == {
        "losses": False, **state("at the save point", False), **state("at the end", False),
    }  # fmt: skip
    resumed = found["deterministic, resumed in a new process"]
    assert resumed["status"] == "differs"
    # The state came back and the loss after the load agrees; the training after it does not.
    assert resumed["result"]["checks"] == {
        **state("rebuilt from the checkpoint", True),
        "forward loss after the load": True,
        "losses of the steps after": False,
        **state("at the end", False),
    }
    assert resumed["result"]["first_step_that_differs"] == 25
    assert "DIFFERS      deterministic, resumed in a new process" in trial.text
    assert (
        "speed: 1,000 tokens/s in deterministic mode, 2,000 in normal mode (0.50 of it)"
        in trial.text
    )
    # Lines of a plan that measures, on a GPU, are measurements.
    assert all(line["measurement"] is True for line in trial.lines())


def test_a_refused_operation_is_reported_and_the_rest_is_still_measured(tmp_path: Path) -> None:
    refusal = {
        "status": "not_deterministic",
        "message": "x does not have a deterministic implementation",
    }

    def alter(key: str, result: JsonDict) -> JsonDict:
        if key.endswith("/list"):
            result["not_deterministic"] = ["x does not have a deterministic implementation"]
        if "/det-" in key or key.endswith("forward-det"):
            return dict(refusal)
        return result

    runner = StandIn(alter, plain_saves=True)
    trial, report = stand_in_trial(tmp_path, 1, runner)
    assert report.errors == 0, "a refusal is a result"
    assert "PyTorch named 1 operation(s) with no deterministic form" in trial.text
    assert "REFUSED in repeat/p1/det-a" in trial.text
    found = trial.comparisons(1)
    # Nothing to compare is not "identical" and not "differs": the line says so.
    pair = found["deterministic, twice on this machine"]
    assert pair["status"] == "failed"
    assert set(pair["result"]["checks"].values()) == {None}
    assert "not compared deterministic, twice on this machine" in " ".join(trial.text.split())
    assert found[NORMAL_PAIR]["status"] == "ok"
    # The normal-mode run's state is the checkpoint, and what needs no deterministic
    # mode is compared against it.
    assert "the checkpoint is the normal-mode run's" in trial.text
    normal = found["forward loss in normal mode, against the normal run that saved it"]
    assert normal["status"] == "ok"
    assert normal["result"]["checks"]["forward loss"] is True
    refused = found["forward loss in deterministic mode, against the normal run that saved it"]
    assert refused["status"] == "failed"
    assert runner.calls[-1] == repeat_key(1, "upload"), "the checkpoint still goes to the store"
    # A second session of part 1 tries none of it again.
    runner.calls.clear()
    stand_in_trial(tmp_path, 1, runner)
    assert runner.calls == []


def test_the_second_part_compares_with_the_first_across_the_store(tmp_path: Path) -> None:
    stand_in_trial(tmp_path, 1, StandIn())

    def alter(key: str, result: JsonDict) -> JsonDict:
        if key == repeat_key(2, "det-a"):
            result["losses_hex"][0] = (7.0).hex()
            result["end"] = point(40, "the other machine's end")
        if key == repeat_key(2, "forward-plain"):
            result["forward_loss_hex"] = (1.25).hex()
        return result

    other = StandIn(alter, env={**environment("L4"), "gpu_uuid": "GPU-2"})
    trial, report = stand_in_trial(tmp_path, 2, other)
    assert report.complete
    assert other.calls == [repeat_key(2, name) for name in PART_2]
    found = trial.comparisons(2)
    assert found["machine"]["result"] == {"another_card": True}
    assert "the two sessions ran on two different cards" in trial.text
    across = found["deterministic, on the two machines"]
    assert (across["status"], across["result"]["first_step_that_differs"]) == ("differs", 1)
    assert found["the checkpoint, through the store"]["status"] == "ok"
    assert found["the checkpoint, through the store"]["result"]["checks"] == state(
        "as the first machine saved it", True
    )
    assert found["deterministic, resumed on the second machine"]["status"] == "ok"
    assert found["forward loss on the two machines, deterministic mode"]["status"] == "ok"
    normal = found["forward loss on the two machines, normal mode"]
    assert normal["status"] == "differs"
    assert normal["result"]["checks"] == {"forward loss": False, "twice in one process": True}


def test_the_second_part_is_refused_on_another_commit(tmp_path: Path) -> None:
    """A state names its commit: on another one every state would differ, whatever the numbers."""
    stand_in_trial(tmp_path, 1, StandIn())
    runner = StandIn(env={**environment("L4"), "gpu_uuid": "GPU-2"})
    trial, report = stand_in_trial(
        tmp_path, 2, runner, code=CodeState(commit="d" * 40, dirty=False)
    )
    assert report.stop_reason == "another_commit"
    assert runner.calls == []
    assert "part 1 ran on commit cccccccccccc and this checkout is at dddddddddddd" in trial.text
    assert trial.comparisons(2) == {}
    # On part 1's commit it runs.
    _trial, report = stand_in_trial(tmp_path, 2, runner)
    assert report.complete


def test_a_smoke_run_s_second_part_follows_its_first_on_a_t4(tmp_path: Path) -> None:
    """The run sheet's first step: both parts on a free T4, at no cost."""
    t4 = {**environment("T4", native_bf16=False), "gpu_uuid": "GPU-7"}
    stand_in_trial(tmp_path, 1, StandIn(env=t4), grid="repeat-smoke", burn_rate=None)
    runner = StandIn(env={**t4, "gpu_uuid": "GPU-8"})
    trial, report = stand_in_trial(tmp_path, 2, runner, grid="repeat-smoke", burn_rate=None)
    assert report.complete, trial.text
    assert runner.calls == [repeat_key(2, name) for name in PART_2]
    assert all(line["measurement"] is False for line in trial.lines())
    # A measurement's second part never takes a smoke run's first part for its own.
    measured = StandIn(env={**environment("L4"), "gpu_uuid": "GPU-2"})
    _trial, report = stand_in_trial(tmp_path, 2, measured)
    assert report.stop_reason == "no_first_part"


def test_what_pytorch_refuses_does_not_take_the_rest_of_the_trial_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real tasks, with training refused whenever deterministic mode is on.

    The normal-mode run's state becomes the checkpoint, so the forward loss
    in normal mode is still measured on both machines.
    """
    real_train = Trainer.train

    def train(self: Trainer, budget: SegmentBudget | None = None) -> Any:
        if self.deterministic:
            raise RuntimeError(
                "some_kernel does not have a deterministic implementation, but you set "
                "'torch.use_deterministic_algorithms(True)'."
            )
        return real_train(self, budget)

    monkeypatch.setattr(Trainer, "train", train)
    trial = Trial(tmp_path)
    report, _runner = trial.run(1, "runtime-1")
    assert report.complete, trial.text
    assert report.errors == 0, "a refusal is a result, and nothing after it is an error"
    statuses = {
        line["key"].split("/")[-1]: line["status"]
        for line in trial.lines()
        if line["kind"].startswith("repeat_")
    }
    assert statuses == {
        "list": "ok", "det-a": "not_deterministic", "det-b": "not_deterministic",
        "plain-a": "ok", "plain-b": "ok", "det-resume": "not_deterministic",
        # A forward pass trains nothing, so it is not refused here.
        "forward-det": "ok", "forward-plain": "ok", "upload": "ok",
    }  # fmt: skip
    assert "the checkpoint is the normal-mode run's" in trial.text
    first = trial.comparisons(1)
    normal = first["forward loss in normal mode, against the normal run that saved it"]
    assert normal["status"] == "ok", trial.text
    assert first["deterministic, twice on this machine"]["status"] == "failed"
    assert first[NORMAL_PAIR]["status"] == "ok"

    report, runner = trial.run(2, "runtime-2")
    assert report.complete, trial.text
    assert runner.calls == ["environment", *(repeat_key(2, name) for name in PART_2)]
    second = trial.comparisons(2)
    assert second["forward loss on the two machines, normal mode"]["status"] == "ok"
    assert second["the checkpoint, through the store"]["status"] == "ok"
    assert second["deterministic, on the two machines"]["status"] == "failed"
    assert LocalFolderStorage(trial.store).list_keys("runs/probe-repeat/") == []


def test_a_missing_variable_is_a_fault_of_the_setup_and_not_a_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(self: Trainer, budget: SegmentBudget | None = None) -> None:
        raise RuntimeError(
            "Deterministic behavior was enabled, but this operation is not deterministic "
            "because it uses CuBLAS. Set the environment variable CUBLAS_WORKSPACE_CONFIG."
        )

    monkeypatch.setattr(Trainer, "train", refuse)
    task = repeat_run_task(TINY, 1, "det-a", deterministic=True)
    # Raised, so the harness records an error and a rerun tries again.
    with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG"):
        run_task(task, tmp_path, context())


def test_the_checkpoint_crosses_a_store_like_the_hub_and_leaves_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Upload, download and remove against the stand-in for Hugging Face.

    A folder store deletes one object at a time and has nothing to squash;
    the Hub's store deletes in one commit and squashes its history.
    """
    hub = FakeHub()
    store = HubStorage(hub)
    monkeypatch.setattr(repeat, "open_named_store", lambda name: store)
    first, second = tmp_path / "runtime-1", tmp_path / "runtime-2"
    saved = run_task(
        repeat_run_task(TINY, 1, "det-a", deterministic=True, save=True), first, context()
    )

    def store_task(part: int, action: str) -> JsonDict:
        return repeat_store_task(TINY, part, action, store="hf:org/repo", run="probe-repeat")

    uploaded = run_task(store_task(1, "upload"), first, context())
    assert uploaded["status"] == "ok"
    assert uploaded["digest"] == saved["middle"]["digest"]
    assert (uploaded["step"], uploaded["removed_first"]) == (4, 0)
    assert store.list_keys("runs/probe-repeat/")
    # A second try of the upload clears what the first left under the trial's run.
    again = run_task(store_task(1, "upload"), first, context())
    assert again["removed_first"] == uploaded["objects"]
    assert again["digest"] == uploaded["digest"]

    downloaded = run_task(store_task(2, "download"), second, context())
    assert downloaded["digest"] == uploaded["digest"]
    assert downloaded["fell_back"] is False
    resumed = run_task(
        repeat_run_task(TINY, 2, "det-resume", deterministic=True, resume=True), second, context()
    )
    assert resumed["end"]["digest"] == saved["end"]["digest"]

    # The results file lives in the same store and outlives the squash.
    results = ResultsFile(store, "repeat", tmp_path / "results.jsonl", clock=FakeClock())
    line = {
        "schema": RESULTS_SCHEMA, "id": "s-001", "session": "s", "date": "2026-12-06T00:00:00Z",
        "kind": "repeat_store", "key": "repeat/p2/download", "status": "ok", "purpose": "tiny",
        "measurement": False, "account": "owner", "gpu_type": "cpu", "gpu_name": "cpu",
        "torch_version": torch.__version__, "code_commit": "c" * 40, "burn_rate": 0.0,
        "precision": "fp32", "session_seconds": 1.0,
    }  # fmt: skip
    results.append(line)
    removed = run_task(store_task(2, "remove"), second, context())
    assert removed["status"] == "ok"
    assert removed["removed"] == uploaded["objects"]
    assert removed["compacted"] is True
    assert removed["stored_bytes_after"] < removed["stored_bytes_before"]
    assert store.list_keys("runs/probe-repeat/") == []
    results.append({**line, "id": "s-002", "key": "repeat/p2/remove"})
    assert results.store_problem is None
    assert [item["id"] for item in parse(store.get(results_key("repeat")))] == ["s-001", "s-002"]
    # With nothing left, a download says where the checkpoint should have been.
    with pytest.raises(RuntimeError, match="part 1 puts it there"):
        run_task(store_task(2, "download"), second, context())


def test_the_same_card_twice_is_said(tmp_path: Path) -> None:
    stand_in_trial(tmp_path, 1, StandIn())
    trial, _ = stand_in_trial(tmp_path, 2, StandIn())
    assert trial.comparisons(2)["machine"]["result"] == {"another_card": False}
    assert "both sessions ran on the SAME card" in trial.text


def test_the_second_part_waits_for_the_first(tmp_path: Path) -> None:
    runner = StandIn()
    trial, report = stand_in_trial(tmp_path, 2, runner)
    assert report.stop_reason == "no_first_part"
    assert runner.calls == []
    assert "part 1 comes first" in trial.text
    assert trial.comparisons(2) == {}
    assert not report.complete


def test_a_session_stopped_early_leaves_the_checkpoint_in_the_store(tmp_path: Path) -> None:
    stand_in_trial(tmp_path, 1, StandIn())
    clock = FakeClock()

    def alter(key: str, result: JsonDict) -> JsonDict:
        # Each task takes six minutes, so the 30 of the plan run out.
        clock.advance(360.0)
        return result

    runner = StandIn(alter, env={**environment("L4"), "gpu_uuid": "GPU-2"})
    _trial, report = stand_in_trial(tmp_path, 2, runner, clock=clock)
    assert report.stop_reason == "time_budget"
    assert repeat_key(2, "remove") not in runner.calls
    assert repeat_key(2, "remove") in report.not_reached


# What a session refuses


def test_a_repeat_trial_needs_its_part_its_store_and_a_card_it_measures(tmp_path: Path) -> None:
    with pytest.raises(ProbeError, match="--part 1"):
        stand_in_trial(tmp_path, None, StandIn())  # type: ignore[arg-type]
    with pytest.raises(ProbeError, match="needs the name of the store"):
        run_probe(
            LocalFolderStorage(tmp_path / "store"),
            ProbeOptions(account="owner", grid="repeat", part=1, burn_rate=2.0, scratch=tmp_path),
            runner=StandIn(),
            code=CLEAN_CODE,
            say=lambda text: None,
        )
    t4 = {**environment("T4", native_bf16=False), "gpu_uuid": "GPU-9"}
    with pytest.raises(ProbeError, match="native bf16"):
        stand_in_trial(tmp_path, 1, StandIn(env=t4))
    with pytest.raises(ProbeError, match="needs --burn-rate"):
        stand_in_trial(tmp_path, 1, StandIn(), burn_rate=None)
    # A smoke run of it is allowed there, and is never a measurement.
    trial, report = stand_in_trial(
        tmp_path, 1, StandIn(env=t4), grid="repeat-smoke", burn_rate=None
    )
    assert (report.purpose, report.complete) == ("smoke", True)
    assert all(line["measurement"] is False for line in trial.lines())
    # And --part belongs to nothing else.
    with pytest.raises(ProbeError, match="--part belongs to a repeat trial"):
        stand_in_trial(tmp_path, 1, StandIn(), grid="reduced")


# The child's environment, the runtime's id, the command


def test_a_child_gets_what_its_task_asks_for_in_its_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, str]] = []

    class Done:
        returncode = 1
        stderr = "stopped by the test"

    def run(command: list[str], **kwargs: Any) -> Done:
        seen.append(kwargs["env"])
        return Done()

    monkeypatch.setattr("cassandra_enos.probe.harness.subprocess.run", run)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.setenv("KEPT", "yes")
    runner = SubprocessRunner(tmp_path, timeout_seconds=5.0)
    for task in (repeat_tasks(TINY, 1, store="s", run="r")[1], environment_task()):
        with pytest.raises(TaskError):
            runner(task)
    with_variable, without = seen
    assert with_variable["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert with_variable["KEPT"] == "yes"
    # A task that asks for nothing changes nothing.
    assert "CUBLAS_WORKSPACE_CONFIG" not in without
    assert without["KEPT"] == "yes"


def test_the_environment_carries_an_id_for_the_card(tmp_path: Path) -> None:
    result = run_task(environment_task(), tmp_path, context())
    assert "gpu_uuid" in result


def test_the_command_names_the_part_and_hands_the_store_s_name_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[ProbeOptions] = []

    def fake(storage: Any, options: ProbeOptions) -> ProbeReport:
        seen.append(options)
        return ProbeReport(mode="repeat", purpose="measure", gpu_type="L4")

    monkeypatch.setattr(cli, "run_probe", fake)
    store = str(tmp_path / "store")
    monkeypatch.setenv("ENOS_STORE", store)
    arguments = ["probe", "--account", "owner", "--burn-rate", "2.73", "--name", "repeat"]
    assert cli.main([*arguments, "--grid", "repeat", "--part", "2"]) == 0
    assert (seen[-1].grid, seen[-1].part, seen[-1].store_name) == ("repeat", 2, store)
    # Any other plan hands no store name to a child.
    assert cli.main(["probe", "--account", "owner", "--burn-rate", "2.73"]) == 0
    assert (seen[-1].part, seen[-1].store_name) == (None, None)
    with pytest.raises(SystemExit):
        cli.main([*arguments, "--grid", "repeat", "--part", "3"])
    assert "--part" in capsys.readouterr().err
    assert cli.main(["probe", "--plan", "--grid", "repeat-smoke"]) == 0
    assert "the trial of deterministic mode: config accept, 10 steps" in capsys.readouterr().out


# Opening a store by its name


def test_a_store_is_opened_from_its_name(tmp_path: Path) -> None:
    for spec in (str(tmp_path / "a"), f"local:{tmp_path / 'a'}"):
        store = open_named_store(spec)
        assert isinstance(store, LocalFolderStorage)
        assert store.root == tmp_path / "a"
    with pytest.raises(StoreNameError, match="hf:<organisation>/<repository>"):
        open_named_store("hf:not-a-repository")
    with pytest.raises(StoreNameError, match="has no name"):
        open_named_store("")
