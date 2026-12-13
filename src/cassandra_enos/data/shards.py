"""Tokenised shards: the on-disk format and the tokenising step (FR-DAT-06).

A token shard is a fixed 128-byte header followed by the token ids as
little-endian unsigned integers. The header holds no timestamp, host name or
path, so the same raw shard and the same tokenizer always give byte-identical
output.

Each document is written as the end-of-text token followed by its tokens.

A raw shard is either text, which is tokenised here, or token ids produced
elsewhere, which are checked and given this header (``rewrap_token_bin``).
Either way the result is the same kind of file, and nothing downstream knows
which it came from.
"""

import json
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from cassandra_enos.data.manifest import JSONL, TOKEN_BIN
from cassandra_enos.tokenizer.base import Tokenizer

MAGIC = b"ENOSTOK\x01"
HEADER_BYTES = 128
# magic, token width in bytes, token count, vocabulary hash, source shard hash
_HEADER = struct.Struct("<8sIQ32s32s")
_FLUSH_TOKENS = 1 << 20

# The layout of the public speedrun shards (llm.c's and modded-nanogpt's
# ``fineweb.py``): 256 little-endian 32-bit integers, of which the first three
# are a magic number, a version and the token count, then the token ids as
# little-endian unsigned 16-bit integers.
TOKEN_BIN_HEADER_BYTES = 256 * 4
TOKEN_BIN_MAGIC = 20240520
TOKEN_BIN_VERSION = 1
_TOKEN_BIN_HEADER = struct.Struct("<3i")
_TOKEN_BIN_DTYPE = np.dtype("<u2")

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
    """Yield the documents of a raw text shard in file order."""
    if fmt != JSONL:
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
    """Turn one raw shard into the token shard ``out_path``. Deterministic, byte for byte.

    A text shard is tokenised. A shard of token ids is checked and re-wrapped.
    """
    if fmt == TOKEN_BIN:
        return rewrap_token_bin(raw_path, tokenizer, out_path, source_sha256=source_sha256)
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


def read_token_bin_count(path: Path) -> int:
    """The token count a shard of token ids declares, after checking it against the file."""
    with path.open("rb") as handle:
        raw = handle.read(TOKEN_BIN_HEADER_BYTES)
    if len(raw) != TOKEN_BIN_HEADER_BYTES:
        raise ShardFormatError(f"{path.name}: file is shorter than a token-bin header")
    magic, version, n_tokens = _TOKEN_BIN_HEADER.unpack(raw[: _TOKEN_BIN_HEADER.size])
    if magic != TOKEN_BIN_MAGIC:
        raise ShardFormatError(f"{path.name}: not a token-bin shard (magic {magic})")
    if version != TOKEN_BIN_VERSION:
        raise ShardFormatError(f"{path.name}: token-bin version {version} is not supported")
    expected_size = TOKEN_BIN_HEADER_BYTES + _TOKEN_BIN_DTYPE.itemsize * n_tokens
    if n_tokens < 0 or path.stat().st_size != expected_size:
        raise ShardFormatError(
            f"{path.name}: size {path.stat().st_size} does not match its header ({expected_size})"
        )
    return int(n_tokens)


def rewrap_token_bin(
    raw_path: Path,
    tokenizer: Tokenizer,
    out_path: Path,
    *,
    source_sha256: str,
) -> ShardHeader:
    """Give a shard of token ids this project's header. The ids are copied unchanged.

    Contract: ``raw_path`` is a verified token-bin shard whose ids belong to
    ``tokenizer``'s vocabulary; the caller has checked that against the
    manifest. Every id must be below the vocabulary size, or the shard is
    refused and nothing is left at ``out_path``. The output depends only on
    the input bytes and the vocabulary, so it is the same on every machine.

    Nothing here can tell whether the ids are what the tokenizer would give
    for the original text, or whether documents are separated by the
    end-of-text token: that is the producer's, and is checked on a sample by
    decoding and encoding again, outside the pipeline.
    """
    n_tokens = read_token_bin_count(raw_path)
    dtype = token_dtype(tokenizer.vocab_size)
    header = ShardHeader(
        token_bytes=dtype.itemsize,
        n_tokens=n_tokens,
        vocab_hash=tokenizer.vocab_hash,
        source_sha256=source_sha256,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_name(out_path.name + ".partial")
    try:
        with raw_path.open("rb") as source, partial.open("wb") as sink:
            source.seek(TOKEN_BIN_HEADER_BYTES)
            sink.write(_pack_header(header))
            remaining = n_tokens
            while remaining:
                count = min(remaining, _FLUSH_TOKENS)
                chunk = np.fromfile(source, dtype=_TOKEN_BIN_DTYPE, count=count)
                if len(chunk) != count:
                    raise ShardFormatError(f"{raw_path.name}: ended before its last token")
                if int(chunk.max()) >= tokenizer.vocab_size:
                    raise ShardFormatError(
                        f"{raw_path.name}: token id {int(chunk.max())} is outside the "
                        f"vocabulary of {tokenizer.vocab_size:,}"
                    )
                sink.write(chunk.astype(dtype, copy=False).tobytes())
                remaining -= count
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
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
