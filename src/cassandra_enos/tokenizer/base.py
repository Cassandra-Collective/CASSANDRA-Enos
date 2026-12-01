"""The tokenizer interface and the vocabulary hash (FR-DAT-04).

Every tokenizer the system uses implements ``Tokenizer``: the GPT-2 tokenizer
for gates G1 and G2 now, and the Enos byte-pair tokenizer later.
"""

import hashlib
import struct
from abc import ABC, abstractmethod
from collections.abc import Sequence
from functools import cached_property

_HASH_DOMAIN = b"cassandra-enos-vocabulary-v1\n"


def vocabulary_hash(token_bytes: Sequence[bytes], special_ids: Sequence[int]) -> str:
    """SHA-256 that identifies a vocabulary independently of its file format.

    It covers the byte string of every token in id order, and which ids are
    special tokens. Two tokenizers with the same hash map the same ids to the
    same bytes.
    """
    digest = hashlib.sha256(_HASH_DOMAIN)
    digest.update(struct.pack("<I", len(token_bytes)))
    for token in token_bytes:
        digest.update(struct.pack("<I", len(token)))
        digest.update(token)
    for special in sorted(special_ids):
        digest.update(b"S" + struct.pack("<I", special))
    return digest.hexdigest()


class Tokenizer(ABC):
    """Text to token ids and back."""

    name: str

    @property
    @abstractmethod
    def vocab_size(self) -> int: ...

    @property
    @abstractmethod
    def eot_token(self) -> int:
        """The end-of-text id. It separates documents in a tokenised shard."""

    @abstractmethod
    def token_bytes(self) -> list[bytes]:
        """The byte string of every token, indexed by id."""

    @abstractmethod
    def special_ids(self) -> list[int]:
        """Ids that never come from encoding ordinary text."""

    @abstractmethod
    def encode(self, text: str) -> list[int]:
        """Encode ordinary text. Special-token spellings in the text stay ordinary text."""

    @abstractmethod
    def decode(self, tokens: Sequence[int]) -> str: ...

    @cached_property
    def vocab_hash(self) -> str:
        return vocabulary_hash(self.token_bytes(), self.special_ids())
