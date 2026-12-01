"""Tokenizer loading and the vocabulary hash (FR-DAT-01, FR-DAT-04)."""

import hashlib
import shutil
from pathlib import Path

import pytest

from cassandra_enos.config import Config, ConfigError
from cassandra_enos.tokenizer import (
    ByteTokenizer,
    GPT2Tokenizer,
    TokenizerMismatchError,
    load_tokenizer,
    verify_tokenizer,
    vocabulary_hash,
)
from cassandra_enos.tokenizer import gpt2 as gpt2_module

SAMPLE = "The gardener's café opened at 7:30 — naïve, but 12345 people came.\n\n  Twice."


@pytest.fixture(scope="module")
def gpt2() -> GPT2Tokenizer:
    tokenizer = load_tokenizer("gpt2")
    assert isinstance(tokenizer, GPT2Tokenizer)
    return tokenizer


def test_gpt2_has_the_published_vocabulary_size(gpt2: GPT2Tokenizer) -> None:
    assert gpt2.vocab_size == 50257
    assert gpt2.eot_token == 50256
    assert len(gpt2.token_bytes()) == 50257
    assert len(set(gpt2.token_bytes())) == 50257


def test_gpt2_encodes_known_text_to_known_ids(gpt2: GPT2Tokenizer) -> None:
    assert gpt2.encode("hello world") == [31373, 995]
    assert gpt2.encode("Hello, world!") == [15496, 11, 995, 0]


def test_gpt2_round_trips_text(gpt2: GPT2Tokenizer) -> None:
    assert gpt2.decode(gpt2.encode(SAMPLE)) == SAMPLE


def test_gpt2_never_encodes_ordinary_text_to_the_end_of_text_token(gpt2: GPT2Tokenizer) -> None:
    assert gpt2.eot_token not in gpt2.encode("a document <|endoftext|> with the marker spelled out")


def test_vendored_gpt2_files_match_their_pinned_hashes() -> None:
    for name, expected in (
        ("vocab.bpe", gpt2_module.VOCAB_BPE_SHA256),
        ("encoder.json", gpt2_module.ENCODER_JSON_SHA256),
    ):
        digest = hashlib.sha256((gpt2_module.ASSET_DIR / name).read_bytes()).hexdigest()
        assert digest == expected
    assert "OpenAI" in (gpt2_module.ASSET_DIR / "LICENSE").read_text(encoding="utf-8")


def test_a_changed_gpt2_vocabulary_file_is_refused(tmp_path: Path) -> None:
    assets = tmp_path / "gpt2"
    shutil.copytree(gpt2_module.ASSET_DIR, assets)
    with (assets / "vocab.bpe").open("ab") as handle:
        handle.write(b"x y\n")
    with pytest.raises(ValueError, match="Hash mismatch"):
        GPT2Tokenizer(assets)


def test_the_gate_configs_record_the_gpt2_vocabulary_hash(gpt2: GPT2Tokenizer) -> None:
    for name in ("g1", "g2"):
        verify_tokenizer(Config.named(name).tokenizer, gpt2)


def test_byte_tokenizer_round_trips_text() -> None:
    tokenizer = ByteTokenizer()
    assert tokenizer.vocab_size == 257
    assert tokenizer.decode(tokenizer.encode(SAMPLE)) == SAMPLE
    assert tokenizer.eot_token not in tokenizer.encode(SAMPLE)


def test_vocabulary_hash_identifies_the_vocabulary(gpt2: GPT2Tokenizer) -> None:
    byte = ByteTokenizer()
    assert len(gpt2.vocab_hash) == 64
    assert gpt2.vocab_hash != byte.vocab_hash
    assert byte.vocab_hash == ByteTokenizer().vocab_hash

    tokens = [b"a", b"b", b"ab"]
    base = vocabulary_hash(tokens, [2])
    assert vocabulary_hash(tokens, [2]) == base
    assert vocabulary_hash([b"b", b"a", b"ab"], [2]) != base, "order matters"
    assert vocabulary_hash(tokens, [1]) != base, "which ids are special matters"
    assert vocabulary_hash([b"a", b"b", b"abc"], [2]) != base, "token bytes matter"
    # Token boundaries are part of the hash: these two tables concatenate the same.
    assert vocabulary_hash([b"ab", b"c"], []) != vocabulary_hash([b"a", b"bc"], [])


def test_a_tokenizer_other_than_the_configs_is_refused(tiny_config: Config) -> None:
    verify_tokenizer(tiny_config.tokenizer, load_tokenizer("byte"))
    with pytest.raises(TokenizerMismatchError, match="tokens"):
        verify_tokenizer(tiny_config.tokenizer, load_tokenizer("gpt2"))
    wrong_hash = tiny_config.with_overrides({"tokenizer.vocab_hash": "0" * 64}).tokenizer
    with pytest.raises(TokenizerMismatchError, match="vocabulary hash"):
        verify_tokenizer(wrong_hash, load_tokenizer("byte"))


def test_an_unknown_tokenizer_name_is_refused() -> None:
    with pytest.raises(ConfigError, match="unknown tokenizer"):
        load_tokenizer("enos")
