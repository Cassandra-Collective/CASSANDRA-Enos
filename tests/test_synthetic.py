"""Token streams without a dataset: random tokens and one fixed batch (FR-BEN)."""

import numpy as np
import pytest

from cassandra_enos.data import Cursor, DataError, FixedBatchStream, RandomTokenStream


def random_stream(cursor: Cursor | None = None, *, seed: int = 0) -> RandomTokenStream:
    return RandomTokenStream(vocab_size=300, context_length=16, seed=seed, cursor=cursor)


def test_random_tokens_are_in_the_vocabulary_and_targets_are_the_next_tokens() -> None:
    inputs, targets = random_stream().next_batch(5)
    assert inputs.shape == targets.shape == (5, 16)
    assert inputs.dtype == np.int64
    assert inputs.min() >= 0
    assert max(inputs.max(), targets.max()) < 300
    assert np.array_equal(inputs[:, 1:], targets[:, :-1])


def test_random_tokens_depend_on_the_seed_and_on_nothing_else() -> None:
    first, second = random_stream().next_batch(4), random_stream().next_batch(4)
    assert np.array_equal(first[0], second[0])
    other = random_stream(seed=1).next_batch(4)
    assert not np.array_equal(first[0], other[0])


def test_random_tokens_do_not_depend_on_how_they_are_split_into_batches() -> None:
    whole = random_stream().next_batch(6)[0]
    stream = random_stream()
    parts = np.concatenate(
        [stream.next_batch(2)[0], stream.next_batch(1)[0], stream.next_batch(3)[0]]
    )
    assert np.array_equal(whole, parts)
    assert stream.cursor == Cursor(shard=0, offset=6, pass_number=0)


def test_a_random_stream_made_from_a_cursor_continues_where_the_first_stopped() -> None:
    stream = random_stream()
    stream.next_batch(3)
    resumed = random_stream(Cursor.from_dict(stream.cursor.to_dict()))
    assert np.array_equal(stream.next_batch(4)[0], resumed.next_batch(4)[0])


def test_a_fixed_batch_is_served_again_and_again_whatever_the_split() -> None:
    stream = FixedBatchStream(random_stream, period=4)
    inputs, targets = stream.batch
    assert np.array_equal(inputs, random_stream().next_batch(4)[0])
    # Two optimizer steps of four sequences, read two at a time.
    read = [stream.next_batch(2) for _ in range(4)]
    assert np.array_equal(np.concatenate([read[0][0], read[1][0]]), inputs)
    assert np.array_equal(np.concatenate([read[2][0], read[3][0]]), inputs)
    assert np.array_equal(np.concatenate([read[2][1], read[3][1]]), targets)
    assert stream.cursor.offset == 8


def test_a_fixed_batch_stream_made_from_a_cursor_continues_at_the_same_place() -> None:
    stream = FixedBatchStream(random_stream, period=4)
    stream.next_batch(3)
    resumed = FixedBatchStream(random_stream, period=4, cursor=stream.cursor)
    assert np.array_equal(stream.next_batch(3)[0], resumed.next_batch(3)[0])


def test_the_fixed_batch_cannot_be_changed_through_what_a_caller_was_given() -> None:
    stream = FixedBatchStream(random_stream, period=2)
    served = stream.next_batch(2)[0]
    served[:] = 0
    assert stream.batch[0].any(), "the stream's own copy is untouched"


@pytest.mark.parametrize("cursor", [Cursor(shard=1), Cursor(pass_number=2)])
def test_a_cursor_of_a_dataset_is_refused(cursor: Cursor) -> None:
    with pytest.raises(DataError, match="not a cursor"):
        random_stream(cursor)
    with pytest.raises(DataError, match="not a cursor"):
        FixedBatchStream(random_stream, period=2, cursor=cursor)


def test_impossible_shapes_are_refused() -> None:
    with pytest.raises(DataError):
        RandomTokenStream(vocab_size=1, context_length=16, seed=0)
    with pytest.raises(DataError):
        FixedBatchStream(random_stream, period=0)
