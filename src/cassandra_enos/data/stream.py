"""Reading training sequences from a resumable cursor, and the validation set.

The training data is one long stream: the train shards in manifest order,
repeated pass after pass. A sequence is ``context_length + 1`` consecutive
tokens of one shard; the inputs are the first ``context_length`` and the
targets are the same tokens shifted by one. Consecutive sequences advance by
``context_length``. When a shard has too few tokens left for a sequence, the
stream moves to the next shard.

The position in that stream is a ``Cursor`` (FR-DAT-07). The stream is a pure
function of the cursor, so a run resumed from a saved cursor reads exactly
the tokens an uninterrupted run would, however batches were split.
"""

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from cassandra_enos.data.store import ShardStore

Batch = tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]


class DataError(RuntimeError):
    """The dataset cannot supply the sequences asked for."""


@dataclass(frozen=True)
class Cursor:
    shard: int = 0
    offset: int = 0
    pass_number: int = 0

    def to_dict(self) -> dict[str, int]:
        return {"shard": self.shard, "offset": self.offset, "pass_number": self.pass_number}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Cursor":
        values = {key: data[key] for key in ("shard", "offset", "pass_number")}
        if not all(isinstance(value, int) and value >= 0 for value in values.values()):
            raise DataError(f"invalid data cursor: {dict(data)!r}")
        return cls(**values)


class TokenStream(Protocol):
    """What the trainer reads training tokens through.

    A stream is a pure function of its cursor: one made from a saved cursor
    serves exactly what the first would have served next.
    """

    @property
    def cursor(self) -> Cursor: ...

    def next_batch(self, n_sequences: int) -> Batch:
        """The next ``n_sequences`` sequences as (inputs, targets), advancing the cursor."""
        ...


# Makes a stream at a cursor, or at the start when given None.
StreamFactory = Callable[[Cursor | None], TokenStream]


class SequenceStream:
    """The training stream. Never reads the validation split."""

    split = "train"

    def __init__(self, store: ShardStore, context_length: int, cursor: Cursor | None = None):
        self._store = store
        self._context = context_length
        self._n_shards = store.count(self.split)
        if self._n_shards == 0:
            raise DataError("the dataset has no train shard")
        cursor = cursor or Cursor()
        if cursor.shard >= self._n_shards:
            raise DataError(f"cursor points at shard {cursor.shard} of {self._n_shards}")
        self._shard = cursor.shard
        self._offset = cursor.offset
        self._pass = cursor.pass_number

    @property
    def cursor(self) -> Cursor:
        return Cursor(shard=self._shard, offset=self._offset, pass_number=self._pass)

    def _next_shard(self) -> None:
        self._shard += 1
        self._offset = 0
        if self._shard == self._n_shards:
            self._shard = 0
            self._pass += 1

    def _next_sequence(self) -> npt.NDArray[np.int64]:
        length = self._context + 1
        empty_in_a_row = 0
        while True:
            tokens = self._store.tokens(self.split, self._shard)
            if self._offset + length <= len(tokens):
                break
            if self._offset == 0:
                empty_in_a_row += 1
                if empty_in_a_row >= self._n_shards:
                    raise DataError(f"no train shard holds a full sequence of {length} tokens")
            # Let go of the shard being left before the store deletes it:
            # Windows cannot delete a file that is still memory-mapped.
            del tokens
            self._next_shard()
            # Only the shard being read stays on the session's disk (FR-DAT-09).
            self._store.retain(self.split, {self._shard})
        sequence = np.asarray(tokens[self._offset : self._offset + length], dtype=np.int64)
        self._offset += self._context
        return sequence

    def next_batch(self, n_sequences: int) -> Batch:
        """The next ``n_sequences`` sequences as (inputs, targets), advancing the cursor."""
        block = np.stack([self._next_sequence() for _ in range(n_sequences)])
        return block[:, :-1], block[:, 1:]


class ValidationSet:
    """The fixed, held-out validation split, read the same way every time (FR-DAT-08)."""

    split = "val"

    def __init__(self, store: ShardStore, context_length: int, max_tokens: int = 0) -> None:
        self._store = store
        self._context = context_length
        self._max_tokens = max_tokens
        if store.count(self.split) == 0:
            raise DataError("the dataset has no val shard")

    @property
    def checksum(self) -> str:
        return self._store.manifest.val_split_checksum()

    def _sequences(self) -> Iterator[npt.NDArray[np.int64]]:
        length = self._context + 1
        scored = 0
        for index in range(self._store.count(self.split)):
            tokens = self._store.tokens(self.split, index)
            offset = 0
            while offset + length <= len(tokens):
                if self._max_tokens and scored + self._context > self._max_tokens:
                    return
                yield np.asarray(tokens[offset : offset + length], dtype=np.int64)
                scored += self._context
                offset += self._context

    def batches(self, batch_size: int) -> Iterator[Batch]:
        """Every validation sequence, in order, in batches of up to ``batch_size``."""
        pending: list[npt.NDArray[np.int64]] = []
        for sequence in self._sequences():
            pending.append(sequence)
            if len(pending) == batch_size:
                block = np.stack(pending)
                yield block[:, :-1], block[:, 1:]
                pending = []
        if pending:
            block = np.stack(pending)
            yield block[:, :-1], block[:, 1:]
