"""Token streams that need no dataset: random tokens, and one fixed batch.

The shape probe (gate G0) measures memory and speed, which do not depend on
what the tokens say. It reads seeded random tokens, so a probe cell needs no
corpus, no tokenizer and no download. Its first-contact check trains on one
fixed batch, where a working model must drive the loss down.

Both are pure functions of a ``Cursor``, like the real stream: a stream made
from a saved cursor gives exactly the tokens the first one would have given
next. So a trainer restored from a snapshot continues on the same tokens.

Nothing here is used by a run. A run reads a dataset through
``SequenceStream``.
"""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from cassandra_enos.data.stream import Batch, Cursor, DataError, TokenStream


class RandomTokenStream:
    """Uniform random tokens from a seeded generator.

    Sequence ``k`` of the stream depends only on the seed and on ``k``, so the
    tokens do not depend on how they are split into batches. The cursor's
    ``offset`` is the number of sequences already served; its other fields
    stay zero.
    """

    def __init__(
        self, vocab_size: int, context_length: int, seed: int, cursor: Cursor | None = None
    ) -> None:
        if vocab_size < 2 or context_length < 1:
            raise DataError("random tokens need a vocabulary of at least 2 and a context")
        cursor = cursor or Cursor()
        if cursor.shard or cursor.pass_number:
            raise DataError(f"not a cursor of a random token stream: {cursor.to_dict()!r}")
        self._vocab = vocab_size
        self._context = context_length
        self._seed = seed
        self._served = cursor.offset

    @property
    def cursor(self) -> Cursor:
        return Cursor(shard=0, offset=self._served, pass_number=0)

    def _sequence(self, index: int) -> npt.NDArray[np.int64]:
        generator = np.random.default_rng((self._seed, index))
        return generator.integers(0, self._vocab, size=self._context + 1, dtype=np.int64)

    def next_batch(self, n_sequences: int) -> Batch:
        block = np.stack([self._sequence(self._served + i) for i in range(n_sequences)])
        self._served += n_sequences
        return block[:, :-1], block[:, 1:]


class FixedBatchStream:
    """The same ``period`` sequences, served again and again.

    The sequences are the first ``period`` of a source stream, read once.
    With ``period`` equal to the effective batch size, every optimizer step
    trains on the same batch, whatever the micro-batch split. The cursor's
    ``offset`` is the number of sequences already served.
    """

    def __init__(
        self,
        source: Callable[[Cursor | None], TokenStream],
        period: int,
        cursor: Cursor | None = None,
    ) -> None:
        if period < 1:
            raise DataError("a fixed batch holds at least one sequence")
        cursor = cursor or Cursor()
        if cursor.shard or cursor.pass_number:
            raise DataError(f"not a cursor of a fixed-batch stream: {cursor.to_dict()!r}")
        inputs, targets = source(None).next_batch(period)
        self._inputs = inputs.copy()
        self._targets = targets.copy()
        self._period = period
        self._served = cursor.offset

    @property
    def cursor(self) -> Cursor:
        return Cursor(shard=0, offset=self._served, pass_number=0)

    @property
    def batch(self) -> Batch:
        """The whole fixed batch, in order. Reading it does not move the cursor."""
        return self._inputs, self._targets

    def next_batch(self, n_sequences: int) -> Batch:
        rows = [(self._served + i) % self._period for i in range(n_sequences)]
        self._served += n_sequences
        return self._inputs[rows], self._targets[rows]
