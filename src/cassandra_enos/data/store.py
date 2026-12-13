"""The local shard cache: fetch, verify and tokenise on demand (FR-DAT-09).

Shards are prepared only when the data cursor reaches them, and shards the
cursor has left are deleted, so a segment holds only what it is reading. The
cache lives on the session's local disk. Losing it loses nothing: every file
in it can be rebuilt from the manifest.
"""

from pathlib import Path

from cassandra_enos.data.fetch import fetch_shard
from cassandra_enos.data.manifest import Manifest, ManifestError, ShardEntry
from cassandra_enos.data.shards import (
    ShardFormatError,
    TokenArray,
    open_token_shard,
    tokenise_shard,
)
from cassandra_enos.tokenizer.base import Tokenizer


class ShardStore:
    def __init__(
        self,
        manifest: Manifest,
        tokenizer: Tokenizer,
        cache_dir: Path,
        *,
        keep_raw: bool = False,
        evict: bool = True,
    ) -> None:
        # Token ids mean nothing under another vocabulary, so a dataset of
        # ids is refused before anything is fetched (FR-DAT-04).
        if manifest.vocab_hash and manifest.vocab_hash != tokenizer.vocab_hash:
            raise ManifestError(
                f"dataset {manifest.name!r} holds token ids of the vocabulary "
                f"{manifest.vocab_hash[:16]}, and the tokenizer {tokenizer.name!r} is "
                f"{tokenizer.vocab_hash[:16]}"
            )
        self.manifest = manifest
        self.tokenizer = tokenizer
        self._keep_raw = keep_raw
        # With evict off, shards the cursor has left stay on disk. Only for a
        # dataset small enough to keep whole, such as the synthetic corpus.
        self._evict = evict
        root = cache_dir / manifest.name
        self._raw_dir = root / "raw"
        self._token_dir = root / f"tokens-{tokenizer.name}-{tokenizer.vocab_hash[:16]}"
        self._open: dict[tuple[str, int], TokenArray] = {}
        # Names of shards fetched and tokenised by this object, in order.
        self.prepared: list[str] = []

    def count(self, split: str) -> int:
        return len(self.manifest.split(split))

    def _entry(self, split: str, index: int) -> ShardEntry:
        return self.manifest.split(split)[index]

    def _token_path(self, entry: ShardEntry) -> Path:
        return self._token_dir / f"{entry.name}.tok"

    def _prepare(self, entry: ShardEntry) -> TokenArray:
        path = self._token_path(entry)
        vocab_hash = self.tokenizer.vocab_hash
        if path.is_file():
            try:
                return open_token_shard(path, vocab_hash=vocab_hash, source_sha256=entry.sha256)
            except ShardFormatError:
                path.unlink()
        raw = fetch_shard(self.manifest, entry, self._raw_dir)
        tokenise_shard(raw, self.manifest.format, self.tokenizer, path, source_sha256=entry.sha256)
        if not self._keep_raw:
            raw.unlink()
        self.prepared.append(entry.name)
        return open_token_shard(path, vocab_hash=vocab_hash, source_sha256=entry.sha256)

    def tokens(self, split: str, index: int) -> TokenArray:
        """The tokens of one shard, fetched, verified and tokenised if needed."""
        key = (split, index)
        if key not in self._open:
            self._open[key] = self._prepare(self._entry(split, index))
        return self._open[key]

    def retain(self, split: str, keep: set[int]) -> None:
        """Delete the cached shards of ``split`` whose index is not in ``keep``."""
        if not self._evict:
            return
        for index, entry in enumerate(self.manifest.split(split)):
            if index in keep:
                continue
            self._open.pop((split, index), None)
            self._token_path(entry).unlink(missing_ok=True)
            (self._raw_dir / entry.name).unlink(missing_ok=True)

    def cached(self, split: str) -> list[int]:
        """Indices of the shards of ``split`` that are tokenised on disk."""
        return [
            index
            for index, entry in enumerate(self.manifest.split(split))
            if self._token_path(entry).is_file()
        ]
