"""Tokenised shards: the on-disk format and the tokenising step (FR-DAT-06).

A token shard is a fixed 128-byte header followed by the token ids as
little-endian unsigned integers. The header holds no timestamp, host name or
path, so the same raw shard and the same tokenizer always give byte-identical
output.

Each document is written as the end-of-text token followed by its tokens.
"""

import json
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from cassandra_enos.tokenizer.base import Tokenizer

MAGIC = b"ENOSTOK\x01"
HEADER_BYTES = 128
# magic, token width in bytes, token count, vocabulary hash, source shard hash
_HEADER = struct.Struct("<8sIQ32s32s")
_FLUSH_TOKENS = 1 << 20

TokenArray = npt.NDArray[np.unsignedinteger]


class ShardFormatError(RuntimeError):
    """A token shard is damaged or was made with another tokenizer."""


@dataclass(frozen=True)
class ShardHeader:
    token_bytes: int
    n_tokens: int
    vocab_hash: str
    source_sha256: str


def token_dtype(vocab_size: int) -> np.dtype[np.unsignedinteger]:
    """The narrowest unsigned type that holds every token id."""
    return np.dtype("<u2") if vocab_size <= 1 << 16 else np.dtype("<u4")


def read_documents(path: Path, fmt: str) -> Iterator[str]:
    """Yield the documents of a raw shard in file order."""
    if fmt != "jsonl":
        raise ShardFormatError(f"unknown raw shard format {fmt!r}")
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            text = record.get("text") if isinstance(record, dict) else None
            if not isinstance(text, str):
                raise ShardFormatError(f"{path.name} line {number}: expected an object with 'text'")
            yield text


def _pack_header(header: ShardHeader) -> bytes:
    packed = _HEADER.pack(
        MAGIC,
        header.token_bytes,
        header.n_tokens,
        bytes.fromhex(header.vocab_hash),
        bytes.fromhex(header.source_sha256),
    )
    return packed.ljust(HEADER_BYTES, b"\x00")


def tokenise_shard(
    raw_path: Path,
    fmt: str,
    tokenizer: Tokenizer,
    out_path: Path,
    *,
    source_sha256: str,
) -> ShardHeader:
    """Tokenise one raw shard into ``out_path``. Deterministic, byte for byte."""
    dtype = token_dtype(tokenizer.vocab_size)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_name(out_path.name + ".partial")
    n_tokens = 0
    pending: list[int] = []
    with partial.open("wb") as sink:
        sink.write(b"\x00" * HEADER_BYTES)
        for text in read_documents(raw_path, fmt):
            pending.append(tokenizer.eot_token)
            pending.extend(tokenizer.encode(text))
            if len(pending) >= _FLUSH_TOKENS:
                sink.write(np.asarray(pending, dtype=dtype).tobytes())
                n_tokens += len(pending)
                pending = []
        sink.write(np.asarray(pending, dtype=dtype).tobytes())
        n_tokens += len(pending)
        header = ShardHeader(
            token_bytes=dtype.itemsize,
            n_tokens=n_tokens,
            vocab_hash=tokenizer.vocab_hash,
            source_sha256=source_sha256,
        )
        sink.seek(0)
        sink.write(_pack_header(header))
    partial.replace(out_path)
    return header


def read_header(path: Path) -> ShardHeader:
    with path.open("rb") as handle:
        raw = handle.read(HEADER_BYTES)
    if len(raw) != HEADER_BYTES:
        raise ShardFormatError(f"{path.name}: file is shorter than a shard header")
    magic, token_bytes, n_tokens, vocab_hash, source = _HEADER.unpack(raw[: _HEADER.size])
    if magic != MAGIC:
        raise ShardFormatError(f"{path.name}: not a token shard")
    if token_bytes not in (2, 4):
        raise ShardFormatError(f"{path.name}: unsupported token width {token_bytes}")
    expected_size = HEADER_BYTES + token_bytes * n_tokens
    if path.stat().st_size != expected_size:
        raise ShardFormatError(
            f"{path.name}: size {path.stat().st_size} does not match its header ({expected_size})"
        )
    return ShardHeader(
        token_bytes=token_bytes,
        n_tokens=n_tokens,
        vocab_hash=vocab_hash.hex(),
        source_sha256=source.hex(),
    )


def open_token_shard(path: Path, *, vocab_hash: str, source_sha256: str) -> TokenArray:
    """Memory-map a token shard read-only, after checking it is the expected one."""
    header = read_header(path)
    if header.vocab_hash != vocab_hash:
        raise ShardFormatError(f"{path.name}: tokenised with a different vocabulary")
    if header.source_sha256 != source_sha256:
        raise ShardFormatError(f"{path.name}: tokenised from a different raw shard")
    dtype = np.dtype("<u2") if header.token_bytes == 2 else np.dtype("<u4")
    if header.n_tokens == 0:
        return np.zeros(0, dtype=dtype)
    return np.memmap(path, dtype=dtype, mode="r", offset=HEADER_BYTES, shape=(header.n_tokens,))
