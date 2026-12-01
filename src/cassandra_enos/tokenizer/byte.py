"""A byte-level tokenizer: one token per UTF-8 byte, plus end-of-text.

It exists so tests and tiny CPU models have a 257-token vocabulary instead of
GPT-2's 50,257. It is not used for any gate.
"""

from collections.abc import Sequence

from cassandra_enos.tokenizer.base import Tokenizer

_EOT = 256


class ByteTokenizer(Tokenizer):
    name = "byte"

    @property
    def vocab_size(self) -> int:
        return 257

    @property
    def eot_token(self) -> int:
        return _EOT

    def token_bytes(self) -> list[bytes]:
        return [bytes([value]) for value in range(256)] + [b"<|endoftext|>"]

    def special_ids(self) -> list[int]:
        return [_EOT]

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, tokens: Sequence[int]) -> str:
        return bytes(token for token in tokens if token != _EOT).decode("utf-8", errors="replace")
