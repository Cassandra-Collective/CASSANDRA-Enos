"""The ``enos`` commands built so far: config, tokenizer, data and bench."""

import json
from pathlib import Path

import pytest

from cassandra_enos import cli
from cassandra_enos.config import Config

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
