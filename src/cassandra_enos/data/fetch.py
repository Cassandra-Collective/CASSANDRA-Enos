"""Fetching raw shards and verifying them against the manifest (FR-DAT-05).

A shard is only ever used after its SHA-256 matches the manifest. A download
that does not match is deleted and reported; it is never left where a later
step could pick it up.
"""

import hashlib
import shutil
import urllib.parse
import urllib.request
from pathlib import Path
from typing import BinaryIO

from cassandra_enos.data.manifest import Manifest, ShardEntry

_CHUNK = 1 << 20
_LOOPBACK = {"localhost", "127.0.0.1", "::1"}


class ChecksumMismatchError(RuntimeError):
    """A shard's content does not match the checksum recorded for it."""


class FetchError(RuntimeError):
    """A shard could not be fetched."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _open_source(url: str, base_dir: Path) -> BinaryIO:
    if "://" not in url:
        return (base_dir / url).open("rb")
    parsed = urllib.parse.urlparse(url)
    # Dataset hosts are reached over HTTPS only. Plain HTTP is accepted for
    # this machine alone, which is what the tests use.
    if parsed.scheme == "https" or (parsed.scheme == "http" and parsed.hostname in _LOOPBACK):
        response: BinaryIO = urllib.request.urlopen(url, timeout=60)
        return response
    raise FetchError(f"refusing to fetch {url}: only https URLs and local paths are allowed")


def fetch_shard(manifest: Manifest, entry: ShardEntry, raw_dir: Path) -> Path:
    """Return a local copy of the raw shard whose checksum has been verified.

    A verified copy already in ``raw_dir`` is reused. Anything else there
    under the shard's name is replaced.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    final = raw_dir / entry.name
    if final.is_file() and sha256_file(final) == entry.sha256:
        return final
    final.unlink(missing_ok=True)

    partial = raw_dir / f"{entry.name}.partial"
    digest = hashlib.sha256()
    try:
        with _open_source(entry.url, manifest.base_dir) as source, partial.open("wb") as sink:
            while chunk := source.read(_CHUNK):
                digest.update(chunk)
                sink.write(chunk)
    except OSError as error:
        partial.unlink(missing_ok=True)
        raise FetchError(f"could not fetch shard {entry.name} from {entry.url}: {error}") from error

    actual = digest.hexdigest()
    if actual != entry.sha256:
        partial.unlink(missing_ok=True)
        raise ChecksumMismatchError(
            f"shard {entry.name}: expected sha256 {entry.sha256}, got {actual}. "
            "The download was deleted."
        )
    shutil.move(partial, final)
    return final
