"""The data pipeline (FR-DAT-05 to FR-DAT-10)."""

import hashlib
import http.server
import importlib.util
import json
import threading
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from cassandra_enos.config import Config
from cassandra_enos.data import (
    ChecksumMismatchError,
    Cursor,
    DataError,
    FetchError,
    Manifest,
    ManifestError,
    SequenceStream,
    ShardFormatError,
    ShardStore,
    ValidationSet,
    fetch_shard,
    load_manifest,
    open_token_shard,
    sha256_file,
    tokenise_shard,
)
from cassandra_enos.data.shards import (
    HEADER_BYTES,
    TOKEN_BIN_MAGIC,
    TOKEN_BIN_VERSION,
    read_header,
    token_dtype,
)
from cassandra_enos.eval import load_pass_line
from cassandra_enos.tokenizer import load_tokenizer

from .conftest import CORPUS_MANIFEST, REPO

BYTE = load_tokenizer("byte")
FINEWEB_MANIFEST = REPO / "data" / "fineweb10b-gpt2" / "manifest.toml"
FINEWEB_REVISION = "889765ea1f903759787add96995d81171b632d0c"


def write_dataset(
    folder: Path,
    shards: list[tuple[str, str, list[str]]],
    *,
    language: str = "en",
    licence: str = "test data",
) -> Path:
    """Write a small jsonl dataset and its manifest. Returns the manifest path."""
    folder.mkdir(parents=True, exist_ok=True)
    lines = [
        'name = "scratch"',
        f'language = "{language}"',
        f'licence = "{licence}"',
        'format = "jsonl"',
    ]
    for name, split, documents in shards:
        payload = "".join(json.dumps({"text": text}) + "\n" for text in documents).encode()
        (folder / name).write_bytes(payload)
        lines += [
            "",
            "[[shards]]",
            f'name = "{name}"',
            f'split = "{split}"',
            f'url = "{name}"',
            f'sha256 = "{hashlib.sha256(payload).hexdigest()}"',
            f"size_bytes = {len(payload)}",
        ]
    manifest = folder / "manifest.toml"
    manifest.write_text("\n".join(lines) + "\n")
    return manifest


def letters(n: int, start: int = 0) -> str:
    """``n`` distinguishable characters, so every token position can be told apart."""
    return "".join(chr(ord("a") + (start + i) % 26) for i in range(n))


@pytest.fixture
def three_shards(tmp_path: Path) -> Manifest:
    """Train shards of 30, 11 and 21 tokens (a document is its end-of-text plus its bytes)."""
    return load_manifest(
        write_dataset(
            tmp_path / "data",
            [
                ("train-a", "train", [letters(29)]),
                ("train-b", "train", [letters(10, 3)]),
                ("train-c", "train", [letters(20, 7)]),
                ("val-a", "val", [letters(40, 11)]),
            ],
        )
    )


# Manifests (FR-DAT-05, FR-DAT-08, FR-DAT-10, NFR-11)


def test_the_committed_corpus_manifest_loads() -> None:
    manifest = load_manifest(CORPUS_MANIFEST)
    assert manifest.language == "en"
    assert manifest.licence
    assert len(manifest.split("train")) == 3
    assert len(manifest.split("val")) == 1
    for shard in manifest.shards:
        assert sha256_file(manifest.base_dir / shard.url) == shard.sha256


def test_the_committed_corpus_is_what_its_generator_writes(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "make_synthetic_corpus", REPO / "tools" / "make_synthetic_corpus.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.generate(tmp_path)
    for path in sorted(CORPUS_MANIFEST.parent.iterdir()):
        assert (tmp_path / path.name).read_bytes() == path.read_bytes(), path.name


def test_the_committed_corpus_is_plain_english_text() -> None:
    for path in CORPUS_MANIFEST.parent.glob("*.jsonl"):
        for line in path.read_text(encoding="ascii").splitlines():
            text = json.loads(line)["text"]
            assert all(char.isalpha() or char in " ,.\n" for char in text)


def test_a_dataset_that_is_not_english_is_refused(tmp_path: Path) -> None:
    path = write_dataset(tmp_path, [("t", "train", ["bonjour"])], language="fr")
    with pytest.raises(ManifestError, match="must be English"):
        load_manifest(path)


def test_a_dataset_without_a_recorded_licence_is_refused(tmp_path: Path) -> None:
    path = write_dataset(tmp_path, [("t", "train", ["hello"])], licence="")
    with pytest.raises(ManifestError, match="licence"):
        load_manifest(path)


def test_a_shard_in_both_train_and_val_is_refused(tmp_path: Path) -> None:
    path = write_dataset(tmp_path, [("t", "train", ["same"]), ("v", "val", ["same"])])
    with pytest.raises(ManifestError, match="both the train and the val"):
        load_manifest(path)


def test_manifest_hash_follows_content_and_order_not_location(tmp_path: Path) -> None:
    shards = [("a", "train", ["one"]), ("b", "train", ["two"]), ("v", "val", ["three"])]
    first = load_manifest(write_dataset(tmp_path / "x", shards))
    moved = load_manifest(write_dataset(tmp_path / "y", shards))
    reordered = load_manifest(write_dataset(tmp_path / "z", [shards[1], shards[0], shards[2]]))
    changed = load_manifest(
        write_dataset(tmp_path / "w", [("a", "train", ["ONE"]), shards[1], shards[2]])
    )
    assert first.identity_hash() == moved.identity_hash()
    assert first.identity_hash() != reordered.identity_hash()
    assert first.identity_hash() != changed.identity_hash()
    # The validation checksum depends on the validation shards only.
    assert first.val_split_checksum() == changed.val_split_checksum()
    assert len(first.val_split_checksum()) == 64


# Fetching and checksums (FR-DAT-05)


def test_fetch_returns_a_verified_copy(three_shards: Manifest, tmp_path: Path) -> None:
    entry = three_shards.shards[0]
    path = fetch_shard(three_shards, entry, tmp_path / "raw")
    assert sha256_file(path) == entry.sha256
    assert fetch_shard(three_shards, entry, tmp_path / "raw") == path


def test_a_shard_with_the_wrong_checksum_is_deleted_and_refused(
    three_shards: Manifest, tmp_path: Path
) -> None:
    entry = three_shards.shards[0]
    (three_shards.base_dir / entry.url).write_bytes(b'{"text": "tampered"}\n')
    raw = tmp_path / "raw"
    with pytest.raises(ChecksumMismatchError, match="expected sha256"):
        fetch_shard(three_shards, entry, raw)
    assert list(raw.iterdir()) == []


def test_a_corrupt_cached_copy_is_replaced(three_shards: Manifest, tmp_path: Path) -> None:
    entry = three_shards.shards[0]
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / entry.name).write_bytes(b"corrupt")
    assert sha256_file(fetch_shard(three_shards, entry, raw)) == entry.sha256


@pytest.fixture
def local_http(three_shards: Manifest) -> Iterator[str]:
    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, directory=str(three_shards.base_dir), **kwargs)  # type: ignore[arg-type]

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_fetch_over_http_verifies_the_download(
    three_shards: Manifest, tmp_path: Path, local_http: str
) -> None:
    entry = three_shards.shards[1]
    remote = entry.__class__(**{**entry.__dict__, "url": f"{local_http}/{entry.url}"})
    assert sha256_file(fetch_shard(three_shards, remote, tmp_path / "raw")) == entry.sha256
    wrong = entry.__class__(**{**remote.__dict__, "sha256": "0" * 64})
    with pytest.raises(ChecksumMismatchError):
        fetch_shard(three_shards, wrong, tmp_path / "other")
    missing = entry.__class__(**{**remote.__dict__, "url": f"{local_http}/absent"})
    with pytest.raises(FetchError):
        fetch_shard(three_shards, missing, tmp_path / "third")


def test_plain_http_to_another_host_is_refused(three_shards: Manifest, tmp_path: Path) -> None:
    entry = three_shards.shards[0]
    remote = entry.__class__(**{**entry.__dict__, "url": "http://example.com/shard"})
    with pytest.raises(FetchError, match="only https"):
        fetch_shard(three_shards, remote, tmp_path / "raw")


# Tokenising (FR-DAT-06)


@pytest.mark.parametrize("tokenizer_name", ["byte", "gpt2"])
def test_tokenising_is_byte_identical(tmp_path: Path, tokenizer_name: str) -> None:
    manifest = load_manifest(CORPUS_MANIFEST)
    entry = manifest.split("val")[0]
    tokenizer = load_tokenizer(tokenizer_name)
    outputs = []
    for attempt in ("first", "second"):
        out = tmp_path / attempt / "shard.tok"
        tokenise_shard(
            manifest.base_dir / entry.url, "jsonl", tokenizer, out, source_sha256=entry.sha256
        )
        outputs.append(out.read_bytes())
    assert outputs[0] == outputs[1]
    assert len(outputs[0]) > HEADER_BYTES


def test_a_token_shard_holds_end_of_text_then_each_document(tmp_path: Path) -> None:
    manifest = load_manifest(write_dataset(tmp_path / "d", [("t", "train", ["ab", "c"])]))
    entry = manifest.shards[0]
    out = tmp_path / "t.tok"
    header = tokenise_shard(
        manifest.base_dir / entry.url, "jsonl", BYTE, out, source_sha256=entry.sha256
    )
    tokens = open_token_shard(out, vocab_hash=BYTE.vocab_hash, source_sha256=entry.sha256)
    assert tokens.tolist() == [256, ord("a"), ord("b"), 256, ord("c")]
    assert header == read_header(out)
    assert (header.n_tokens, header.token_bytes) == (5, 2)


def test_token_width_follows_the_vocabulary_size() -> None:
    assert token_dtype(50257).itemsize == 2
    assert token_dtype(65536).itemsize == 2
    assert token_dtype(65537).itemsize == 4


def test_a_damaged_or_foreign_token_shard_is_refused(tmp_path: Path) -> None:
    manifest = load_manifest(write_dataset(tmp_path / "d", [("t", "train", ["abcdef"])]))
    entry = manifest.shards[0]
    out = tmp_path / "t.tok"
    tokenise_shard(manifest.base_dir / entry.url, "jsonl", BYTE, out, source_sha256=entry.sha256)
    with pytest.raises(ShardFormatError, match="different vocabulary"):
        open_token_shard(out, vocab_hash="0" * 64, source_sha256=entry.sha256)
    with pytest.raises(ShardFormatError, match="different raw shard"):
        open_token_shard(out, vocab_hash=BYTE.vocab_hash, source_sha256="0" * 64)
    out.write_bytes(out.read_bytes()[:-2])
    with pytest.raises(ShardFormatError, match="does not match its header"):
        open_token_shard(out, vocab_hash=BYTE.vocab_hash, source_sha256=entry.sha256)
    out.write_bytes(b"not a shard" * 20)
    with pytest.raises(ShardFormatError, match="not a token shard"):
        read_header(out)


# The cursor and the training stream (FR-DAT-07, FR-DAT-09)


def all_tokens(store: ShardStore, split: str) -> list[list[int]]:
    return [store.tokens(split, i).tolist() for i in range(store.count(split))]


def test_the_stream_reads_shards_in_order_and_wraps_into_a_new_pass(
    three_shards: Manifest, tmp_path: Path
) -> None:
    store = ShardStore(three_shards, BYTE, tmp_path / "cache")
    shard_a, _, shard_c = all_tokens(store, "train")
    stream = SequenceStream(store, context_length=12)

    # Shard a has 30 tokens: sequences of 13 start at 0 and 12. Shard b has 11
    # tokens, too few for one sequence, and is skipped. Shard c has 21: one.
    inputs, targets = stream.next_batch(3)
    assert inputs[0].tolist() == shard_a[0:12]
    assert targets[0].tolist() == shard_a[1:13]
    assert inputs[1].tolist() == shard_a[12:24]
    assert inputs[2].tolist() == shard_c[0:12]
    assert stream.cursor == Cursor(shard=2, offset=12, pass_number=0)

    inputs, _ = stream.next_batch(1)
    assert inputs[0].tolist() == shard_a[0:12]
    assert stream.cursor == Cursor(shard=0, offset=12, pass_number=1)


def test_the_cursor_survives_serialisation() -> None:
    cursor = Cursor(shard=2, offset=4096, pass_number=3)
    assert Cursor.from_dict(json.loads(json.dumps(cursor.to_dict()))) == cursor
    with pytest.raises(DataError):
        Cursor.from_dict({"shard": -1, "offset": 0, "pass_number": 0})


@pytest.mark.parametrize("stop_after", [1, 2, 3, 5, 8, 13])
def test_a_resumed_stream_reads_exactly_what_an_uninterrupted_one_would(
    three_shards: Manifest, tmp_path: Path, stop_after: int
) -> None:
    total = 20
    whole = SequenceStream(ShardStore(three_shards, BYTE, tmp_path / "a"), context_length=6)
    expected = np.concatenate([np.concatenate(whole.next_batch(1)) for _ in range(total)])

    first = SequenceStream(ShardStore(three_shards, BYTE, tmp_path / "b"), context_length=6)
    parts = [np.concatenate(first.next_batch(1)) for _ in range(stop_after)]
    saved = json.dumps(first.cursor.to_dict())

    # A new session: a fresh cache folder and nothing but the saved cursor.
    resumed = SequenceStream(
        ShardStore(three_shards, BYTE, tmp_path / "c"),
        context_length=6,
        cursor=Cursor.from_dict(json.loads(saved)),
    )
    parts += [np.concatenate(resumed.next_batch(1)) for _ in range(total - stop_after)]
    assert np.array_equal(np.concatenate(parts), expected)
    assert resumed.cursor == whole.cursor


def test_how_batches_are_split_does_not_change_the_stream(
    three_shards: Manifest, tmp_path: Path
) -> None:
    one = SequenceStream(ShardStore(three_shards, BYTE, tmp_path / "a"), context_length=6)
    two = SequenceStream(ShardStore(three_shards, BYTE, tmp_path / "b"), context_length=6)
    whole = one.next_batch(12)[0]
    pieces = np.concatenate([two.next_batch(size)[0] for size in (1, 4, 2, 5)])
    assert np.array_equal(whole, pieces)
    assert one.cursor == two.cursor


def test_a_dataset_too_small_for_one_sequence_is_reported(tmp_path: Path) -> None:
    manifest = load_manifest(write_dataset(tmp_path / "d", [("t", "train", ["abc"])]))
    stream = SequenceStream(ShardStore(manifest, BYTE, tmp_path / "cache"), context_length=64)
    with pytest.raises(DataError, match="no train shard holds a full sequence"):
        stream.next_batch(1)


def test_shards_are_prepared_on_demand_and_dropped_when_left(
    three_shards: Manifest, tmp_path: Path
) -> None:
    store = ShardStore(three_shards, BYTE, tmp_path / "cache")
    stream = SequenceStream(store, context_length=12)
    assert store.prepared == []

    stream.next_batch(1)
    assert store.prepared == ["train-a"], "only the shard being read is fetched"
    assert store.cached("train") == [0]

    stream.next_batch(2)
    assert store.prepared == ["train-a", "train-b", "train-c"]
    assert store.cached("train") == [2], "shards the cursor has left are deleted"
    assert not any((tmp_path / "cache" / "scratch" / "raw").iterdir()), "raw copies are not kept"


def test_a_cached_shard_is_reused_without_fetching_again(
    three_shards: Manifest, tmp_path: Path
) -> None:
    first = ShardStore(three_shards, BYTE, tmp_path / "cache")
    first.tokens("train", 0)
    second = ShardStore(three_shards, BYTE, tmp_path / "cache")
    second.tokens("train", 0)
    assert second.prepared == []


# The validation split (FR-DAT-08)


def test_the_validation_set_is_fixed_and_separate_from_training(
    three_shards: Manifest, tmp_path: Path
) -> None:
    store = ShardStore(three_shards, BYTE, tmp_path / "cache")
    val_tokens = store.tokens("val", 0).tolist()
    validation = ValidationSet(store, context_length=8)

    first = [inputs.tolist() for inputs, _ in validation.batches(2)]
    again = [inputs.tolist() for inputs, _ in validation.batches(2)]
    assert first == again
    flat = [row for batch in first for row in batch]
    assert flat == [val_tokens[i : i + 8] for i in range(0, 40, 8) if i + 9 <= len(val_tokens)]
    assert validation.checksum == three_shards.val_split_checksum()

    # Training never prepares a validation shard.
    train_only = ShardStore(three_shards, BYTE, tmp_path / "other")
    stream = SequenceStream(train_only, context_length=6)
    for _ in range(10):
        stream.next_batch(3)
    assert train_only.cached("val") == []
    assert not any(name.startswith("val") for name in train_only.prepared)


def test_the_validation_set_can_be_capped_in_tokens(three_shards: Manifest, tmp_path: Path) -> None:
    store = ShardStore(three_shards, BYTE, tmp_path / "cache")
    capped = ValidationSet(store, context_length=8, max_tokens=20)
    sequences = sum(len(inputs) for inputs, _ in capped.batches(4))
    assert sequences == 2, "two sequences of 8 tokens fit in 20"


def test_a_dataset_without_a_validation_split_is_reported(tmp_path: Path) -> None:
    manifest = load_manifest(write_dataset(tmp_path / "d", [("t", "train", ["abcdef"])]))
    with pytest.raises(DataError, match="no val shard"):
        ValidationSet(ShardStore(manifest, BYTE, tmp_path / "cache"), context_length=2)


# Shards that are already token ids (FR-DAT-04, FR-DAT-05, FR-DAT-06)


def token_bin(
    tokens: list[int],
    *,
    magic: int = TOKEN_BIN_MAGIC,
    version: int = TOKEN_BIN_VERSION,
    count: int | None = None,
) -> bytes:
    """A shard in the public speedrun layout: 256 int32, then the ids as uint16."""
    header = np.zeros(256, dtype="<i4")
    header[:3] = (magic, version, len(tokens) if count is None else count)
    return header.tobytes() + np.asarray(tokens, dtype="<u2").tobytes()


def write_token_dataset(
    folder: Path,
    shards: list[tuple[str, str, list[int]]],
    *,
    vocab_hash: str | None = BYTE.vocab_hash,
    fmt: str = "token-bin",
) -> Path:
    """Write a small dataset of token ids and its manifest. Returns the manifest path."""
    folder.mkdir(parents=True, exist_ok=True)
    lines = ['name = "ids"', 'language = "en"', 'licence = "test data"', f'format = "{fmt}"']
    if vocab_hash is not None:
        lines.append(f'vocab_hash = "{vocab_hash}"')
    for name, split, tokens in shards:
        payload = token_bin(tokens)
        (folder / name).write_bytes(payload)
        lines += [
            "",
            "[[shards]]",
            f'name = "{name}"',
            f'split = "{split}"',
            f'url = "{name}"',
            f'sha256 = "{hashlib.sha256(payload).hexdigest()}"',
            f"size_bytes = {len(payload)}",
        ]
    manifest = folder / "manifest.toml"
    manifest.write_text("\n".join(lines) + "\n")
    return manifest


def test_a_shard_of_token_ids_is_rewrapped_with_its_ids_unchanged(tmp_path: Path) -> None:
    ids = [256, 104, 105, 256, 0, 255, 33]
    manifest = load_manifest(write_token_dataset(tmp_path / "d", [("t.bin", "train", ids)]))
    entry = manifest.shards[0]
    outputs = []
    for attempt in ("first", "second"):
        out = tmp_path / attempt / "t.tok"
        header = tokenise_shard(
            manifest.base_dir / entry.url, "token-bin", BYTE, out, source_sha256=entry.sha256
        )
        tokens = open_token_shard(out, vocab_hash=BYTE.vocab_hash, source_sha256=entry.sha256)
        assert tokens.tolist() == ids
        assert header == read_header(out)
        assert (header.n_tokens, header.token_bytes) == (len(ids), 2)
        outputs.append(out.read_bytes())
    assert outputs[0] == outputs[1], "the same shard and vocabulary give the same bytes"


def test_token_ids_and_the_text_they_came_from_give_the_same_token_shard(tmp_path: Path) -> None:
    text = load_manifest(write_dataset(tmp_path / "text", [("t", "train", ["ab", "c"])]))
    from_text = tmp_path / "from-text.tok"
    tokenise_shard(
        text.base_dir / "t", "jsonl", BYTE, from_text, source_sha256=text.shards[0].sha256
    )
    ids = open_token_shard(
        from_text, vocab_hash=BYTE.vocab_hash, source_sha256=text.shards[0].sha256
    ).tolist()

    given = load_manifest(write_token_dataset(tmp_path / "ids", [("t.bin", "train", ids)]))
    from_ids = tmp_path / "from-ids.tok"
    tokenise_shard(
        given.base_dir / "t.bin",
        "token-bin",
        BYTE,
        from_ids,
        source_sha256=given.shards[0].sha256,
    )
    # Only the recorded source differs: the two files hold the same ids in the same layout.
    assert from_ids.read_bytes()[HEADER_BYTES:] == from_text.read_bytes()[HEADER_BYTES:]


def test_a_dataset_of_token_ids_is_read_like_any_other(tmp_path: Path) -> None:
    manifest = load_manifest(
        write_token_dataset(
            tmp_path / "d",
            [
                ("train-a.bin", "train", list(range(10))),
                ("train-b.bin", "train", list(range(100, 107))),
                ("val-a.bin", "val", list(range(200, 220))),
            ],
        )
    )
    store = ShardStore(manifest, BYTE, tmp_path / "cache")
    stream = SequenceStream(store, context_length=3)
    inputs, targets = stream.next_batch(4)
    # Two sequences from the first shard, then the second shard: 10 tokens hold
    # three windows of 4, and the third would need an eleventh.
    assert inputs.tolist() == [[0, 1, 2], [3, 4, 5], [6, 7, 8], [100, 101, 102]]
    assert targets.tolist() == [[1, 2, 3], [4, 5, 6], [7, 8, 9], [101, 102, 103]]
    assert not list((tmp_path / "cache").rglob("*.bin")), "the fetched copies are not kept"

    validation = ValidationSet(store, context_length=4, max_tokens=8)
    scored = [batch_inputs.tolist() for batch_inputs, _ in validation.batches(8)]
    assert scored == [[[200, 201, 202, 203], [204, 205, 206, 207]]]
    assert validation.checksum == manifest.val_split_checksum()


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (token_bin([1, 2, 3], magic=20240521), "not a token-bin shard"),
        (token_bin([1, 2, 3], version=2), "version 2 is not supported"),
        (token_bin([1, 2, 3])[:-2], "does not match its header"),
        (token_bin([1, 2, 3]) + b"\x00\x00", "does not match its header"),
        (token_bin([1, 2, 3], count=-1), "does not match its header"),
        (token_bin([1, 2, 3])[:100], "shorter than a token-bin header"),
        (token_bin([1, 257, 3]), "token id 257 is outside the vocabulary of 257"),
    ],
)
def test_a_damaged_shard_of_token_ids_is_refused_and_leaves_nothing(
    tmp_path: Path, payload: bytes, message: str
) -> None:
    raw = tmp_path / "t.bin"
    raw.write_bytes(payload)
    out = tmp_path / "out" / "t.tok"
    with pytest.raises(ShardFormatError, match=message):
        tokenise_shard(raw, "token-bin", BYTE, out, source_sha256="0" * 64)
    assert not out.exists()
    assert not list(tmp_path.rglob("*.partial"))


def test_a_dataset_of_token_ids_must_name_its_vocabulary(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="must name its vocabulary"):
        load_manifest(
            write_token_dataset(tmp_path / "a", [("t.bin", "train", [1])], vocab_hash=None)
        )
    with pytest.raises(ManifestError, match="must name its vocabulary"):
        load_manifest(
            write_token_dataset(tmp_path / "b", [("t.bin", "train", [1])], vocab_hash="abc")
        )
    # A text dataset is tokenised here, so it has no vocabulary of its own to name.
    with pytest.raises(ManifestError, match="a text dataset is tokenised here"):
        load_manifest(write_token_dataset(tmp_path / "c", [("t.bin", "train", [1])], fmt="jsonl"))


def test_token_ids_are_refused_under_another_tokenizer_before_anything_is_fetched(
    tmp_path: Path,
) -> None:
    manifest = load_manifest(write_token_dataset(tmp_path / "d", [("t.bin", "train", [1, 2, 3])]))
    with pytest.raises(ManifestError, match="holds token ids of the vocabulary"):
        ShardStore(manifest, load_tokenizer("gpt2"), tmp_path / "cache")
    assert not (tmp_path / "cache").exists()


def test_the_manifest_hash_of_token_ids_covers_their_vocabulary(tmp_path: Path) -> None:
    shards = [("t.bin", "train", [1, 2, 3])]
    ours = load_manifest(write_token_dataset(tmp_path / "a", shards))
    same = load_manifest(write_token_dataset(tmp_path / "b", shards))
    other = load_manifest(write_token_dataset(tmp_path / "c", shards, vocab_hash="1" * 64))
    assert ours.identity_hash() == same.identity_hash()
    assert ours.identity_hash() != other.identity_hash()


# The FineWeb shards of gates G1 and G2 (FR-DAT-05, FR-DAT-08, FR-EVL-01, FR-EVL-05, NFR-11)
#
# Nothing here uses the network: the manifest is read, and no shard is fetched.


def test_the_fineweb_manifest_names_the_public_shards_at_one_revision() -> None:
    manifest = load_manifest(FINEWEB_MANIFEST)
    assert manifest.format == "token-bin"
    assert manifest.vocab_hash == load_tokenizer("gpt2").vocab_hash
    assert "MIT" in manifest.licence
    assert "ODC-By" in manifest.licence
    assert "CommonCrawl" in manifest.licence

    train, val = manifest.split("train"), manifest.split("val")
    assert [shard.name for shard in train] == [
        f"fineweb_train_{index:06d}.bin" for index in range(1, 104)
    ]
    assert [shard.name for shard in val] == ["fineweb_val_000000.bin"]
    assert val[0].sha256 == "5b95c8e0966f0861685b307b23dc5ae42b228ef74b28cb499784ae021f201640"
    # A fixed revision, over https: a shard cannot change under the manifest.
    prefix = f"https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/resolve/{FINEWEB_REVISION}/"
    assert all(shard.url == prefix + shard.name for shard in manifest.shards)
    # 1,024 bytes of header, then two bytes a token.
    assert sum((shard.size_bytes - 1024) // 2 for shard in train) == 10_255_324_043
    assert (val[0].size_bytes - 1024) // 2 == 100_000_000


def test_the_fineweb_manifest_is_what_its_tool_writes() -> None:
    spec = importlib.util.spec_from_file_location(
        "make_fineweb_manifest", REPO / "tools" / "make_fineweb_manifest.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.REVISION == FINEWEB_REVISION
    assert load_tokenizer("gpt2").vocab_hash == module.GPT2_VOCAB_HASH
    manifest = load_manifest(FINEWEB_MANIFEST)
    rows = [(shard.name, shard.split, shard.sha256, shard.size_bytes) for shard in manifest.shards]
    assert module.render(rows) == FINEWEB_MANIFEST.read_text(encoding="utf-8")
    # The tool orders a listing the way the manifest is ordered, whatever order it comes in.
    listing = [
        {"path": name, "lfs": {"oid": sha256, "size": size}}
        for name, _, sha256, size in reversed(rows)
    ] + [{"path": "README.md"}]
    assert module.shards(listing) == rows


def test_the_g1_config_trains_on_the_fineweb_manifest() -> None:
    config = Config.named("g1")
    manifest = load_manifest(REPO / config.data.manifest)
    assert manifest.identity_hash() == config.data.manifest_hash
    assert manifest.vocab_hash == config.tokenizer.vocab_hash
    # The public line is scored on the first 10,485,760 tokens of the validation shard.
    assert config.eval.val_tokens == 10_485_760
    # 20,000 steps of 32 sequences of 1,024 tokens fit in the first seven training shards.
    tokens = config.train.total_steps * config.train.batch_size * config.model.context_length
    assert tokens == 655_360_000
    first_seven = sum((shard.size_bytes - 1024) // 2 for shard in manifest.split("train")[:7])
    assert first_seven == 700_000_000


def test_the_g1_pass_line_is_the_public_line_on_the_fineweb_validation_shard() -> None:
    line = load_pass_line(REPO / "registry" / "pass_lines" / "g1.toml")
    assert (line.gate, line.metric, line.threshold, line.direction) == (
        "G1",
        "val_loss",
        3.28,
        "<=",
    )
    assert line.val_split_checksum == load_manifest(FINEWEB_MANIFEST).val_split_checksum()
    assert line.passes(3.28)
    assert not line.passes(3.2801)
