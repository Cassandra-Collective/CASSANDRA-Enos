"""Tokenizers: loading by name and checking against a config (FR-DAT-01, FR-DAT-04)."""

from functools import cache

from cassandra_enos.config import ConfigError, TokenizerConfig
from cassandra_enos.tokenizer.base import Tokenizer, vocabulary_hash
from cassandra_enos.tokenizer.byte import ByteTokenizer
from cassandra_enos.tokenizer.gpt2 import GPT2Tokenizer

__all__ = [
    "ByteTokenizer",
    "GPT2Tokenizer",
    "Tokenizer",
    "TokenizerMismatchError",
    "load_tokenizer",
    "tokenizer_names",
    "verify_tokenizer",
    "vocabulary_hash",
]

_FACTORIES: dict[str, type[Tokenizer]] = {
    "byte": ByteTokenizer,
    "gpt2": GPT2Tokenizer,
}


class TokenizerMismatchError(ConfigError):
    """The loaded tokenizer is not the one the config names."""


def tokenizer_names() -> list[str]:
    return sorted(_FACTORIES)


@cache
def load_tokenizer(name: str) -> Tokenizer:
    try:
        factory = _FACTORIES[name]
    except KeyError:
        known = ", ".join(tokenizer_names())
        raise ConfigError(f"unknown tokenizer {name!r}; known tokenizers: {known}") from None
    return factory()


def verify_tokenizer(config: TokenizerConfig, tokenizer: Tokenizer) -> None:
    """Refuse a tokenizer whose vocabulary is not the one the config recorded."""
    if tokenizer.vocab_size != config.vocab_size:
        raise TokenizerMismatchError(
            f"tokenizer {tokenizer.name!r} has {tokenizer.vocab_size} tokens, "
            f"but the config records {config.vocab_size}"
        )
    if tokenizer.vocab_hash != config.vocab_hash:
        raise TokenizerMismatchError(
            f"tokenizer {tokenizer.name!r} has vocabulary hash {tokenizer.vocab_hash}, "
            f"but the config records {config.vocab_hash or '(none)'}"
        )
