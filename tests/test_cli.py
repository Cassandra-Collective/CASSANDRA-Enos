"""The ``enos`` commands built so far: config, tokenizer, data, bench, train, relay and eval."""

import json
from pathlib import Path

import pytest

from cassandra_enos import cli
from cassandra_enos.clock import SystemClock
from cassandra_enos.config import Config
from cassandra_enos.relay.baton import BatonLostError, RunIdentity, SegmentStart, claim
from cassandra_enos.relay.local import LocalFolderStorage

from .conftest import CORPUS_MANIFEST


def run(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    code = cli.main(list(args))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_config_list_names_every_config(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, "config", "list")
    assert code == 0
    for name in ("tiny", "g1", "g2", "enos"):
        assert name in out
    assert "provisional" in out


def test_config_show_reports_hash_size_and_memory(
    capsys: pytest.CaptureFixture[str], tiny_config: Config
) -> None:
    code, out, _ = run(capsys, "config", "show", "tiny")
    assert code == 0
    assert tiny_config.canonical_hash() in out
    assert "parameters" in out
    assert "memory estimate" in out
    assert "not calibrated" in out


def test_config_show_marks_a_provisional_config(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, "config", "show", "enos")
    assert code == 0
    assert "provisional" in out
    assert "931,135,494" in out


def test_config_show_checks_the_estimate_against_stated_gpu_memory(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, _ = run(capsys, "config", "show", "g1", "--gpu-memory-gb", "22.5")
    assert code == 0
    assert "within 22.5 GB" in out
    code, out, _ = run(capsys, "config", "show", "g1", "--gpu-memory-gb", "4")
    assert code == 1
    assert "fit             NO" in out


def test_config_show_takes_a_path(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code, _, err = run(capsys, "config", "show", str(tmp_path / "absent.toml"))
    assert code == 2
    assert "config file not found" in err


def test_tokenizer_prints_the_vocabulary_hash(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, "tokenizer", "gpt2", "--encode", "hello world")
    assert code == 0
    assert "50257" in out
    assert Config.named("g1").tokenizer.vocab_hash in out
    assert "[31373, 995]" in out


def test_data_info_prints_the_hashes_a_config_records(
    capsys: pytest.CaptureFixture[str], tiny_config: Config
) -> None:
    code, out, _ = run(capsys, "data", "info", str(CORPUS_MANIFEST))
    assert code == 0
    assert tiny_config.data.manifest_hash in out
    assert "val split checksum" in out
    assert "language            en" in out


def test_data_prepare_verifies_and_tokenises(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    code, out, _ = run(
        capsys,
        "data", "prepare", str(CORPUS_MANIFEST),
        "--tokenizer", "byte", "--cache-dir", str(tmp_path), "--split", "val",
    )  # fmt: skip
    assert code == 0
    assert "val 0 val-000.jsonl: verified, 69,585 tokens" in out
    assert list(tmp_path.rglob("*.tok"))


def test_data_prepare_reports_a_bad_shard_index(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    code, _, err = run(
        capsys,
        "data", "prepare", str(CORPUS_MANIFEST),
        "--tokenizer", "byte", "--cache-dir", str(tmp_path), "--split", "val", "--shards", "5",
    )  # fmt: skip
    assert code == 2
    assert "no shard 5" in err


def test_bench_writes_a_record_and_prints_the_log_line(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    code, out, _ = run(
        capsys,
        "bench", "--account", "member-a", "--burn-rate", "1.71",
        "--config", "tiny", "--sizes", "2", "4", "--steps", "3", "--warmup", "1",
        "--allow-dirty", "--set", "model.logit_softcap=12",
        "--cache-dir", str(tmp_path / "cache"), "--output-dir", str(tmp_path / "bench"),
    )  # fmt: skip
    assert code == 0
    assert "tokens per compute unit" in out
    assert "registry/benchmark_log.jsonl" in out

    line = out.strip().splitlines()[-1]
    record = json.loads(line)
    assert record["account"] == "member-a"
    assert record["config"] == "tiny"
    assert record["config_hash"] != Config.named("tiny").canonical_hash(), "the override applied"

    log = tmp_path / "bench" / "benchmark_log.jsonl"
    assert log.read_text().strip() == line
    singles = list((tmp_path / "bench").glob("*.json"))
    assert len(singles) == 1
    assert "member-a-cpu" in singles[0].name


def test_bench_refuses_an_email_address_as_the_account(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    code, _, err = run(
        capsys,
        "bench", "--account", "someone@example.invalid", "--burn-rate", "1.71",
        "--config", "tiny", "--output-dir", str(tmp_path),
    )  # fmt: skip
    assert code == 2
    assert "never by an email address" in err
    assert list(tmp_path.iterdir()) == []


def test_bench_refuses_a_malformed_override(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    code, _, err = run(
        capsys,
        "bench", "--account", "member-a", "--burn-rate", "1.71",
        "--config", "tiny", "--set", "no-equals-sign", "--output-dir", str(tmp_path),
    )  # fmt: skip
    assert code == 2
    assert "section.field=value" in err


# The relay commands: train, relay and eval. Each runs the tiny model on a
# CPU against a local-folder store. --allow-dirty keeps these tests usable
# while the code they test is being edited; in CI the checkout is clean.

SHORT = [
    "--set", "train.total_steps=8",
    "--set", "log.log_interval=4",
    "--set", "eval.val_interval=0",
    "--set", "eval.val_tokens=2048",
]  # fmt: skip


def turn_args(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--config", "tiny",
        "--burn-rate", "0",
        "--hours", "1",
        "--allow-dirty",
        "--cache-dir", str(tmp_path / "cache"),
        "--scratch-dir", str(tmp_path / "scratch"),
        *SHORT,
        *extra,
    ]  # fmt: skip


def eval_args(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--config", "tiny",
        "--allow-dirty",
        "--cache-dir", str(tmp_path / "cache"),
        "--scratch-dir", str(tmp_path / "scratch"),
        "--out-dir", str(tmp_path / "results"),
        *SHORT,
        *extra,
    ]  # fmt: skip


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A store named the way a notebook names it: by the environment variable."""
    path = tmp_path / "store"
    monkeypatch.setenv("ENOS_STORE", str(path))
    return path


def test_train_takes_one_turn_and_relay_shows_what_happened(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, store: Path
) -> None:
    code, out, err = run(
        capsys, "train", "--account", "member-a", "--max-steps", "4", *turn_args(tmp_path)
    )
    assert code == 0, err
    assert "member-a holds the baton of run 'tiny-seed0', epoch 1" in out
    assert "segment   steps 0 to 4 of 8 (member-a, cpu, fp32)" in out
    assert "stopped   step_budget" in out
    assert "is not complete; the baton is free" in out

    code, out, err = run(capsys, "train", "--account", "member-b", *turn_args(tmp_path))
    assert code == 0, err
    assert "resumed from the checkpoint at step 4" in out
    assert "segment   steps 4 to 8 of 8 (member-b, cpu, fp32)" in out
    assert "tiny-seed0 is complete; its baton is closed" in out

    code, out, _ = run(capsys, "relay", "status", "--run", "tiny-seed0")
    assert code == 0
    assert "Run 'tiny-seed0' is complete" in out
    assert "checkpoint step 8, written in epoch 2" in out
    assert "run log    2 segment(s)" in out
    assert "member-a" in out
    assert "completed" in out

    code, out, _ = run(capsys, "relay", "usage")
    assert code == 0
    for heading in ("per run", "per gate", "per account"):
        assert heading in out
    assert "member-b" in out
    assert f"{8 * 8 * 64:,} tokens" in out

    code, _, err = run(capsys, "train", "--account", "member-c", *turn_args(tmp_path))
    assert code == 2
    assert "is complete and cannot be trained further" in err


def test_a_command_must_be_told_which_store(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ENOS_STORE", raising=False)
    code, _, err = run(capsys, "relay", "status", "--run", "tiny-seed0")
    assert code == 2
    assert "name the checkpoint store with --store or the ENOS_STORE variable" in err

    code, _, err = run(capsys, "relay", "status", "--run", "x", "--store", "hf:not-a-repository")
    assert code == 2
    assert "hf:<organisation>/<repository>" in err

    for spec in (str(tmp_path / "store"), f"local:{tmp_path / 'store'}"):
        code, out, _ = run(capsys, "relay", "status", "--run", "tiny-seed0", "--store", spec)
        assert code == 0
        assert "nobody has claimed it yet" in out
    code, out, _ = run(capsys, "relay", "usage", "--store", str(tmp_path / "store"))
    assert (code, out.strip()) == (0, "no run-log line found")


@pytest.mark.parametrize("missing", ["--account", "--burn-rate", "--hours"])
def test_train_needs_an_account_a_burn_rate_and_a_time_budget(
    capsys: pytest.CaptureFixture[str], missing: str
) -> None:
    arguments = {"--config": "tiny", "--account": "member-a", "--burn-rate": "0", "--hours": "1"}
    del arguments[missing]
    with pytest.raises(SystemExit) as stopped:
        cli.main(["train", *(part for item in arguments.items() for part in item)])
    assert stopped.value.code == 2
    assert missing in capsys.readouterr().err


def test_a_turn_that_was_taken_over_exits_with_its_own_code(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    store: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def taken_over(*args: object, **kwargs: object) -> object:
        raise BatonLostError("member-a no longer holds the baton of run 'tiny-seed0'")

    monkeypatch.setattr(cli, "run_turn", taken_over)
    code, _, err = run(capsys, "train", "--account", "member-a", *turn_args(tmp_path))
    assert code == cli.EXIT_TAKEN_OVER == 3
    assert "no longer holds the baton" in err


def test_relay_release_frees_only_the_callers_own_baton(
    capsys: pytest.CaptureFixture[str], store: Path
) -> None:
    claim(
        LocalFolderStorage(store),
        "g1-seed0",
        start=SegmentStart("member-a", "L4", "bf16", 4.0, 512, "G1", "c" * 40, "2.10.0"),
        session="a-session-that-died",
        identity=RunIdentity(config_hash="c" * 64, seed=0, total_steps=100),
        stale_after_seconds=4500.0,
        confirm_seconds=15.0,
        clock=SystemClock(),
    )
    code, out, _ = run(capsys, "relay", "status", "--run", "g1-seed0")
    assert code == 0
    assert "held by member-a" in out
    assert "checkpoint none yet" in out

    code, _, err = run(capsys, "relay", "release", "--run", "g1-seed0", "--account", "member-b")
    assert code == 2
    assert "held by member-a, not by member-b" in err
    code, _, err = run(capsys, "relay", "takeover", "--run", "g1-seed0", "--account", "member-b")
    assert code == 2
    assert "only member-a may take it over" in err

    code, out, err = run(capsys, "relay", "release", "--run", "g1-seed0", "--account", "member-a")
    assert code == 0, err
    assert "The baton of run 'g1-seed0' is free" in out
    assert "session_lost" in out
    assert "[takeover]" in out
    code, out, _ = run(capsys, "relay", "status", "--run", "g1-seed0")
    assert "is free" in out


def test_eval_writes_a_result_record_to_the_store_and_to_a_file(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, store: Path
) -> None:
    code, _, err = run(capsys, "eval", "val-loss", *eval_args(tmp_path))
    assert code == 2
    assert "no checkpoint to evaluate" in err

    assert run(capsys, "train", "--account", "member-a", *turn_args(tmp_path))[0] == 0
    code, out, err = run(
        capsys, "eval", "val-loss", "--not-tested", "Anything on a GPU", *eval_args(tmp_path)
    )
    assert code == 0, err
    assert "run         tiny-seed0, step 8" in out
    assert "measured on cpu in fp32" in out
    assert "Anything on a GPU" in out

    record = json.loads((tmp_path / "results" / "tiny-seed0-val_loss-step8.json").read_text())
    assert (record["metric"], record["checkpoint_step"]) == ("val_loss", 8)
    assert f"val loss    {record['value']:.6f}" in out
    stored = store / "runs" / "tiny-seed0" / "results" / "val_loss-step000000008.json"
    assert json.loads(stored.read_text()) == record


def test_relay_accept_compares_the_runs_and_writes_the_record(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, store: Path
) -> None:
    """The whole acceptance procedure, typed as a member will type it."""
    seeds = [f"accept-seed{seed}" for seed in range(5)]
    for seed, name in enumerate(seeds):
        arguments = turn_args(tmp_path, "--seed", str(seed), "--run", name)
        assert run(capsys, "train", "--account", "member-a", *arguments)[0] == 0
    arguments = turn_args(tmp_path, "--run", "accept-repeat")
    assert run(capsys, "train", "--account", "member-a", *arguments)[0] == 0
    for member in "abcd":
        arguments = turn_args(tmp_path, "--run", "accept-relay", "--max-steps", "2")
        assert run(capsys, "train", "--account", f"member-{member}", *arguments)[0] == 0
    for seed, name in [*enumerate(seeds), (0, "accept-repeat"), (0, "accept-relay")]:
        arguments = eval_args(tmp_path, "--seed", str(seed), "--run", name)
        assert run(capsys, "eval", "val-loss", *arguments)[0] == 0

    out_dir = tmp_path / "registry"
    code, out, err = run(
        capsys,
        "relay", "accept",
        "--seeds", *seeds,
        "--relay", "accept-relay",
        "--repeat", "accept-repeat",
        "--out-dir", str(out_dir),
    )  # fmt: skip
    assert code == 0, err
    assert "tolerance" in out
    assert "relay      differs by 0.000000: within" in out
    assert "repeat     differs by 0.000000" in out
    assert "mixed      not run (not required)" in out
    assert "compiled   not run" in out
    assert "comp relay not run" in out
    assert "does NOT let a gate run start" in out
    assert "Trained on a CPU" in out

    (written,) = out_dir.glob("*.json")
    record = json.loads(written.read_text())
    assert record["relay_within"] is True
    assert record["relay"]["training_segments"] == 4
    assert record["on_gpus"] is False
    assert (record["compiled"], record["compiled_relay"]) == (None, None)
    assert len(record["not_tested"]) == 3

    code, _, err = run(capsys, "relay", "accept", "--seeds", *seeds[:4], "--relay", "accept-relay")
    assert code == 2
    assert "needs 5 uninterrupted runs" in err
