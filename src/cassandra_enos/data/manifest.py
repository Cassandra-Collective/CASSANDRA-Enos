"""Dataset manifests: which shards a dataset has and what each must hash to.

A manifest is a TOML file. It records, for each shard, its split, where to
fetch it and its SHA-256 (FR-DAT-05). It also records the dataset's language,
which must be English (FR-DAT-10), and its licence, which must be written
down before the dataset is used (NFR-11).
"""

import hashlib
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SPLITS = ("train", "val")
FORMATS = ("jsonl",)


class ManifestError(ValueError):
    """A manifest file is invalid."""


@dataclass(frozen=True)
class ShardEntry:
    name: str
    split: str
    # An https URL, or a path relative to the manifest file.
    url: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class Manifest:
    name: str
    language: str
    licence: str
    # How documents are stored in a raw shard. "jsonl": one JSON object per
    # line with a "text" field.
    format: str
    shards: tuple[ShardEntry, ...]
    # Folder that relative shard paths are resolved against.
    base_dir: Path

    def split(self, split: str) -> tuple[ShardEntry, ...]:
        if split not in SPLITS:
            raise ManifestError(f"unknown split {split!r}")
        return tuple(shard for shard in self.shards if shard.split == split)

    def identity_hash(self) -> str:
        """Hash of what the data is: format, and every shard's split and checksum in order.

        This is the value a config records as ``data.manifest_hash``. Shard
        names and URLs are left out, so moving a dataset to another host does
        not change it.
        """
        identity = {
            "format": self.format,
            "language": self.language,
            "shards": [[shard.split, shard.sha256] for shard in self.shards],
        }
        canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("ascii")).hexdigest()

    def val_split_checksum(self) -> str:
        """Identifies the fixed validation split in result records (FR-DAT-08)."""
        canonical = json.dumps([shard.sha256 for shard in self.split("val")])
        return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ManifestError(message)


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def parse_manifest(data: dict[str, Any], base_dir: Path) -> Manifest:
    known = {"name", "description", "language", "licence", "format", "shards"}
    unknown = sorted(set(data) - known)
    _require(not unknown, f"unknown manifest field(s): {', '.join(unknown)}")
    for key in ("name", "language", "licence", "format"):
        _require(isinstance(data.get(key), str) and bool(data[key]), f"manifest needs {key!r}")
    _require(
        data["language"] == "en",
        f"dataset language is {data['language']!r}; all training and evaluation text "
        "must be English (FR-DAT-10)",
    )
    _require(data["format"] in FORMATS, f"unknown shard format {data['format']!r}")

    raw_shards = data.get("shards")
    _require(isinstance(raw_shards, list) and bool(raw_shards), "manifest needs [[shards]]")
    assert isinstance(raw_shards, list)
    shards: list[ShardEntry] = []
    for index, raw in enumerate(raw_shards):
        where = f"shard {index}"
        _require(isinstance(raw, dict), f"{where} must be a table")
        extra = sorted(set(raw) - {"name", "split", "url", "sha256", "size_bytes"})
        _require(not extra, f"{where}: unknown field(s) {', '.join(extra)}")
        _require(isinstance(raw.get("name"), str) and bool(raw["name"]), f"{where} needs a name")
        _require(raw.get("split") in SPLITS, f"{where}: split must be one of {SPLITS}")
        _require(isinstance(raw.get("url"), str) and bool(raw["url"]), f"{where} needs a url")
        _require(_is_sha256(raw.get("sha256")), f"{where} needs a lowercase sha256")
        size = raw.get("size_bytes")
        _require(isinstance(size, int) and size > 0, f"{where} needs size_bytes")
        shards.append(
            ShardEntry(
                name=raw["name"],
                split=raw["split"],
                url=raw["url"],
                sha256=raw["sha256"],
                size_bytes=size,
            )
        )

    names = [shard.name for shard in shards]
    _require(len(set(names)) == len(names), "shard names must be unique")
    train = {shard.sha256 for shard in shards if shard.split == "train"}
    val = {shard.sha256 for shard in shards if shard.split == "val"}
    _require(bool(train), "manifest has no train shard")
    # The validation split is held out: no shard's content may be in both (FR-DAT-08).
    _require(not train & val, "a shard appears in both the train and the val split")

    return Manifest(
        name=data["name"],
        language=data["language"],
        licence=data["licence"],
        format=data["format"],
        shards=tuple(shards),
        base_dir=base_dir,
    )


def load_manifest(path: Path) -> Manifest:
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except FileNotFoundError as error:
        raise ManifestError(f"manifest not found: {path}") from error
    except tomllib.TOMLDecodeError as error:
        raise ManifestError(f"{path} is not valid TOML: {error}") from error
    return parse_manifest(data, path.resolve().parent)
