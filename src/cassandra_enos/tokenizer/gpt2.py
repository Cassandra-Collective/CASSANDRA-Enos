"""The GPT-2 tokenizer, loaded from the vocabulary files kept in this repository (FR-DAT-01).

The two files under ``assets/gpt2`` are OpenAI's published GPT-2 vocabulary
(see THIRD_PARTY_NOTICES.md). They are checked against pinned SHA-256 values
on every load, so no download happens and a changed file is refused. The
byte-pair encoding itself is done by the tiktoken library.
"""

from collections.abc import Sequence
from pathlib import Path

import tiktoken
from tiktoken.load import data_gym_to_mergeable_bpe_ranks

# How GPT-2 splits text into pieces before byte-pair merging. The pattern is
# taken from the tiktoken dependency at run time instead of being copied here.
from tiktoken_ext.openai_public import r50k_pat_str  # type: ignore[import-untyped]

from cassandra_enos.tokenizer.base import Tokenizer

ASSET_DIR = Path(__file__).resolve().parent / "assets" / "gpt2"

VOCAB_BPE_SHA256 = "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"
ENCODER_JSON_SHA256 = "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783"

_EOT_TEXT = "<|endoftext|>"
_EOT = 50256


class GPT2Tokenizer(Tokenizer):
    name = "gpt2"

    def __init__(self, asset_dir: Path = ASSET_DIR) -> None:
        # tiktoken raises ValueError if either file does not match its hash.
        self._ranks: dict[bytes, int] = data_gym_to_mergeable_bpe_ranks(
            vocab_bpe_file=str(asset_dir / "vocab.bpe"),
            encoder_json_file=str(asset_dir / "encoder.json"),
            vocab_bpe_hash=VOCAB_BPE_SHA256,
            encoder_json_hash=ENCODER_JSON_SHA256,
        )
        self._encoding = tiktoken.Encoding(
            name="gpt2",
            pat_str=r50k_pat_str,
            mergeable_ranks=self._ranks,
            special_tokens={_EOT_TEXT: _EOT},
        )

    @property
    def vocab_size(self) -> int:
        return int(self._encoding.n_vocab)

    @property
    def eot_token(self) -> int:
        return _EOT

    def token_bytes(self) -> list[bytes]:
        table = [b""] * self.vocab_size
        for token, rank in self._ranks.items():
            table[rank] = token
        table[_EOT] = _EOT_TEXT.encode("utf-8")
        return table

    def special_ids(self) -> list[int]:
        return [_EOT]

    def encode(self, text: str) -> list[int]:
        return list(self._encoding.encode_ordinary(text))

    def decode(self, tokens: Sequence[int]) -> str:
        return str(self._encoding.decode(list(tokens)))
