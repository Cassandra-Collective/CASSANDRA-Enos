"""Evaluating a run in the store (FR-EVL-01, FR-EVL-06, FR-EVL-07, FR-RLY-04).

On a CPU in fp32 with the tiny model and the synthetic validation split. No
validation loss here says anything about FineWeb or a GPU.
"""

from pathlib import Path
from typing import Any

import pytest

from cassandra_enos.clock import FakeClock
from cassandra_enos.config import Config
from cassandra_enos.eval.passline import PassLine
from cassandra_enos.eval.record import ResultRecord
from cassandra_enos.eval.run_eval import EvalError, evaluate_val_loss
from cassandra_enos.metrics import ListSink
from cassandra_enos.provenance import CodeState, ProvenanceError
from cassandra_enos.relay import turn as turn_module
from cassandra_enos.relay.acceptance import result_key
from cassandra_enos.relay.baton import SegmentStart, claim, read_baton, takeover
from cassandra_enos.relay.checkpoint import checkpoint_key, read_latest, results_prefix
from cassandra_enos.relay.local import LocalFolderStorage
from cassandra_enos.relay.storage import ReadOnlyError, ReadOnlyStorage
from cassandra_enos.relay.turn import TurnRequest, TurnResult, run_turn

from .conftest import CLEAN_CODE, TickingClock

RUN = "tiny-seed0"


@pytest.fixture(scope="module")
def quick(tiny_config: Config) -> Config:
    return tiny_config.with_overrides(
        {
            "train.total_steps": 24,
            "log.log_interval": 4,
            "eval.val_interval": 8,
            "eval.val_tokens": 2048,
        }
    )


@pytest.fixture
def storage(tmp_path: Path) -> LocalFolderStorage:
    return LocalFolderStorage(tmp_path / "store")


def turn(storage: Any, tmp_path: Path, config: Config, **changes: Any) -> TurnResult:
    fields: dict[str, Any] = {
        "config": config,
        "seed": 0,
        "account": "member-a",
        "burn_rate": 3.6,
        "hours": None,
        "max_steps": 6,
    }
    clock = changes.pop("clock", FakeClock())
    fields.update(changes)
    return run_turn(
        storage,
        TurnRequest(**fields),
        cache_dir=tmp_path / "cache",
        scratch=tmp_path / "scratch",
        clock=clock,
        code=CLEAN_CODE,
        metrics=ListSink(),
        torch_version="2.10.0",
        code_differs=lambda old, new: False,
        repository=tmp_path,
        say=lambda text: None,
    )


def evaluate(storage: Any, tmp_path: Path, config: Config, **changes: Any) -> ResultRecord:
    return evaluate_val_loss(
        storage,
        RUN,
        config,
        cache_dir=tmp_path / "eval-cache",
        scratch=tmp_path / "eval-scratch",
        clock=FakeClock(),
        **{"code": CLEAN_CODE, **changes},
    )


def snapshot_of(storage: LocalFolderStorage) -> dict[str, bytes]:
    return {key: storage.get(key) for key in storage.list_keys("")}


def test_the_record_holds_the_loss_and_where_its_figures_come_from(
    storage: LocalFolderStorage, tmp_path: Path, quick: Config
) -> None:
    # A clock that moves, so the segment has hours and compute units.
    result = turn(storage, tmp_path, quick, max_steps=None, clock=TickingClock(1.0))
    assert result.complete
    record = evaluate(storage, tmp_path, quick)

    latest = read_latest(storage, RUN)
    assert latest is not None
    newest = latest[0].checkpoints[0]
    assert (record.run, record.metric, record.checkpoint_step) == (RUN, "val_loss", 24)
    assert record.checkpoint_checksum == newest.checksum, "the checksum LATEST vouches for"
    # The run's last step was validated during training, on the same split.
    assert record.value == result.report.last_val_loss
    assert record.val_tokens == 2048
    assert record.val_split_checksum

    # Hours, units and tokens come from the run log (FR-EVL-06).
    line = result.record
    assert line.seconds > 0
    assert record.gpu_hours_by_type == {"cpu": line.seconds / 3600.0}
    assert record.compute_units == pytest.approx(line.compute_units)
    assert record.l4_hours == 0.0, "none of it was on an L4"
    assert record.tokens_trained == 24 * 8 * 64
    assert (record.seeds, record.single_seed) == ((0,), True)
    assert (record.code_commit, record.config_hash) == (CLEAN_CODE.commit, quick.canonical_hash())
    assert (record.eval_gpu_type, record.eval_precision) == ("cpu", "fp32")
    assert any("one seed" in note for note in record.not_tested)
    assert (record.pass_line, record.passed) == (None, None)

    stored = ResultRecord.from_json(storage.get(result_key(RUN, "val_loss", 24)).decode())
    assert stored == record


def test_evaluation_writes_one_result_record_and_changes_nothing_else(
    storage: LocalFolderStorage, tmp_path: Path, quick: Config
) -> None:
    """FR-EVL-07, while another member holds the baton and is training."""
    turn(storage, tmp_path, quick)
    found = read_baton(storage, RUN)
    assert found is not None
    claim(
        storage,
        RUN,
        start=SegmentStart("member-b", "L4", "bf16", 4.0, 512, "", "c" * 40, "2.10.0"),
        session="training-right-now",
        identity=found[0].identity,
        stale_after_seconds=4500.0,
        confirm_seconds=15.0,
        clock=FakeClock(),
    )
    before = snapshot_of(storage)

    record = evaluate(storage, tmp_path, quick)

    after = snapshot_of(storage)
    added = set(after) - set(before)
    assert added == {result_key(RUN, "val_loss", 6)}
    assert {key: after[key] for key in before} == before
    assert record.checkpoint_step == 6
    holder = read_baton(storage, RUN)
    assert holder is not None
    assert holder[0].holder == "member-b"


def test_a_read_only_view_can_write_nothing_but_result_records(
    storage: LocalFolderStorage, tmp_path: Path
) -> None:
    storage.put(f"runs/{RUN}/LATEST", b"latest")
    view = ReadOnlyStorage(storage, writable_prefix=results_prefix(RUN))
    source = tmp_path / "weights"
    source.write_bytes(b"w")

    assert view.get(f"runs/{RUN}/LATEST") == b"latest"
    assert view.list_keys("runs/") == [f"runs/{RUN}/LATEST"]
    found = view.get_versioned(f"runs/{RUN}/LATEST")
    assert found is not None
    assert view.atomic_conditional_put

    for attempt in (
        lambda: view.put(f"runs/{RUN}/LATEST", b"changed"),
        lambda: view.put(f"runs/{RUN}/runlog.jsonl", b"a line"),
        lambda: view.put("runs/another-run/results/x.json", b"{}"),
        lambda: view.put_file(f"runs/{RUN}/results/weights", source, sha256="0" * 64),
        lambda: view.delete(f"runs/{RUN}/LATEST"),
        lambda: view.conditional_put(f"runs/{RUN}/baton.json", b"{}", expected_version=None),
        lambda: view.conditional_put(
            f"runs/{RUN}/LATEST", b"changed", expected_version=found.version
        ),
    ):
        with pytest.raises(ReadOnlyError, match="writes only result records"):
            attempt()
    assert storage.list_keys("") == [f"runs/{RUN}/LATEST"]

    view.put(f"runs/{RUN}/results/val_loss.json", b"{}")
    assert storage.get(f"runs/{RUN}/results/val_loss.json") == b"{}"


def test_a_gate_result_keeps_its_checkpoint_and_a_plain_check_does_not(
    storage: LocalFolderStorage,
    tmp_path: Path,
    quick: Config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-RLY-04: only a record with a pass line protects a checkpoint."""
    # The gate-run guard has its own tests. Here it is set aside, so the tiny
    # model can stand in for a gate run.
    monkeypatch.setattr(turn_module, "require_acceptance_for_gate", lambda *a, **k: None)
    quick = quick.with_overrides({"meta.gate": "G1"})
    turn(storage, tmp_path, quick)
    line = PassLine(gate="G1", metric="val_loss", threshold=10.0, direction="<=")
    gate = evaluate(storage, tmp_path, quick, pass_line=line, pass_line_commit="a" * 40)
    assert gate.passed is True
    assert gate.pass_line is not None
    assert gate.pass_line.registered_commit == "a" * 40

    turn(storage, tmp_path, quick, account="member-b")
    check = evaluate(storage, tmp_path, quick)
    assert check.pass_line is None
    turn(storage, tmp_path, quick, account="member-c")
    turn(storage, tmp_path, quick, account="member-d")

    folders = {key.split("/")[3] for key in storage.list_keys(f"runs/{RUN}/checkpoints/")}
    assert folders == {
        "step-000000006-e0001",  # the gate result was measured on it
        "step-000000018-e0003",
        "step-000000024-e0004",
    }, "the checkpoint of the plain check at step 12 was deleted in its turn"

    too_strict = PassLine(gate="G1", metric="val_loss", threshold=0.001, direction="<=")
    failed = evaluate(storage, tmp_path, quick, pass_line=too_strict, pass_line_commit="a" * 40)
    assert failed.passed is False


def test_a_pass_line_judges_only_a_run_that_was_started_for_its_gate(
    storage: LocalFolderStorage, tmp_path: Path, quick: Config
) -> None:
    """A gate result comes only from a run that had to pass the gate-run guard."""
    turn(storage, tmp_path, quick)
    line = PassLine(gate="G1", metric="val_loss", threshold=10.0, direction="<=")
    with pytest.raises(EvalError, match=r"for gate G1.*started for gate \(none\)"):
        evaluate(storage, tmp_path, quick, pass_line=line, pass_line_commit="a" * 40)
    assert not storage.list_keys(results_prefix(RUN))

    # Renaming the gate in the config given to evaluation does not help: the
    # run remembers what it was started for.
    renamed = quick.with_overrides({"meta.gate": "G1"})
    with pytest.raises(EvalError, match=r"started for gate \(none\)"):
        evaluate(storage, tmp_path, renamed, pass_line=line, pass_line_commit="a" * 40)


def test_a_result_says_when_its_checkpoint_or_its_hours_are_not_what_they_seem(
    storage: LocalFolderStorage, tmp_path: Path, quick: Config
) -> None:
    turn(storage, tmp_path, quick)
    turn(storage, tmp_path, quick, account="member-b")
    clean = evaluate(storage, tmp_path, quick, not_tested=("Anything on a GPU",))
    assert clean.not_tested[0] == "Anything on a GPU"
    assert not any("lower bound" in note or "verification" in note for note in clean.not_tested)

    # A session is lost, and the newest checkpoint is damaged.
    found = read_baton(storage, RUN)
    assert found is not None
    clock = FakeClock()
    for how, account in ((claim, "member-c"), (takeover, "member-d")):
        how(
            storage,
            RUN,
            start=SegmentStart(account, "L4", "bf16", 4.0, 512, "", "c" * 40, "2.10.0"),
            session=f"session-of-{account}",
            identity=found[0].identity,
            stale_after_seconds=4500.0,
            confirm_seconds=15.0,
            clock=clock,
        )
        clock.advance(4501)
    latest = read_latest(storage, RUN)
    assert latest is not None
    path = storage.root.joinpath(
        *checkpoint_key(RUN, latest[0].checkpoints[0].directory, "weights").split("/")
    )
    path.write_bytes(path.read_bytes()[:-1] + b"\x00")

    record = evaluate(storage, tmp_path, quick)
    assert record.checkpoint_step == 6
    assert any("failed verification" in note for note in record.not_tested)
    assert any("1 segment(s) were lost sessions" in note for note in record.not_tested)


def test_evaluation_names_its_own_code_and_refuses_code_that_differs(
    storage: LocalFolderStorage, tmp_path: Path, quick: Config
) -> None:
    """The code that measures a loss can change it as much as the code that trains."""
    turn(storage, tmp_path, quick)
    other = CodeState(commit="d" * 40, dirty=False)

    same = evaluate(storage, tmp_path, quick)
    assert (same.code_commit, same.eval_code_commit) == (CLEAN_CODE.commit, CLEAN_CODE.commit)

    # Another commit that changed no code that affects results: a document, say.
    docs_only = evaluate(storage, tmp_path, quick, code=other, code_differs=lambda old, new: False)
    assert (docs_only.code_commit, docs_only.eval_code_commit) == (CLEAN_CODE.commit, "d" * 40)
    assert not any("differs" in note for note in docs_only.not_tested)
    assert docs_only.value == same.value

    storage.delete(result_key(RUN, "val_loss", 6))
    with pytest.raises(EvalError, match=r"Refusing to evaluate\. Check out cccccccccccc"):
        evaluate(storage, tmp_path, quick, code=other, code_differs=lambda old, new: True)

    def unknown(old: str, new: str) -> bool:
        raise ProvenanceError("bad object cccccccccccc")

    with pytest.raises(EvalError, match="could not be compared"):
        evaluate(storage, tmp_path, quick, code=other, code_differs=unknown)
    assert not storage.list_keys(results_prefix(RUN)), "a refusal writes no record"

    allowed = evaluate(
        storage,
        tmp_path,
        quick,
        code=other,
        code_differs=lambda old, new: True,
        allow_code_change=True,
    )
    assert allowed.eval_code_commit == "d" * 40
    assert any(
        "differs from the code it was trained on (cccccccccccc against dddddddddddd)" in note
        for note in allowed.not_tested
    )


def test_a_run_that_cannot_be_evaluated_is_refused(
    storage: LocalFolderStorage, tmp_path: Path, quick: Config
) -> None:
    with pytest.raises(EvalError, match="no checkpoint to evaluate"):
        evaluate(storage, tmp_path, quick)
    turn(storage, tmp_path, quick)
    other = quick.with_overrides({"optim.matrix_lr": 0.03})
    with pytest.raises(EvalError, match="trained with config hash"):
        evaluate(storage, tmp_path, other)
    assert not storage.list_keys(results_prefix(RUN))
