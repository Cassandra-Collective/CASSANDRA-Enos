"""The ``enos`` commands built so far: config, tokenizer and data."""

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
