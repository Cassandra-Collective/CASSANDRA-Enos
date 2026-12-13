"""Write the manifest of the FineWeb shards that gates G1 and G2 train on.

The public records behind the 3.28 and 2.92 lines read one token stream: the
GPT-2 token ids of FineWeb's 10-billion-token sample, as published in the
Hugging Face dataset ``kjj0/fineweb10B-gpt2``. The raw text that stream was
made from has since been replaced on its host, so tokenising it again would
give other tokens. The manifest therefore names those shards themselves, at
one fixed revision, each with the SHA-256 the host reports for it.

This script reads the host's file listing and nothing else: no shard is
downloaded. A shard's bytes are checked against the manifest when the data
pipeline fetches it (FR-DAT-05). Running it again writes the same file for as
long as the revision below is unchanged:

    uv run python tools/make_fineweb_manifest.py

It needs the network, so no test runs it. A test reads the manifest it wrote.
"""

import json
import re
import urllib.request
from pathlib import Path

REPOSITORY = "kjj0/fineweb10B-gpt2"
# The dataset's only commit on its main branch, of 28 September 2024.
REVISION = "889765ea1f903759787add96995d81171b632d0c"
OUT = Path(__file__).resolve().parents[1] / "data" / "fineweb10b-gpt2" / "manifest.toml"

# The hash of the GPT-2 vocabulary, as `enos tokenizer gpt2` prints it and as
# the g1 and g2 configs record it.
GPT2_VOCAB_HASH = "3a4b6223002dad579b85d80ae409ecb3fc2519c7a5e1072261eb26dde9b0b5a0"

LICENCE = (
    "The shards: MIT, by the card of the Hugging Face dataset kjj0/fineweb10B-gpt2. "
    "The text they were tokenised from: HuggingFaceFW/fineweb, Open Data Commons "
    "Attribution License (ODC-By) 1.0, and its use is also subject to the CommonCrawl "
    "Terms of Use."
)

_SHARD = re.compile(r"fineweb_(train|val)_(\d{6})\.bin")


def listing() -> list[dict[str, object]]:
    url = f"https://huggingface.co/api/datasets/{REPOSITORY}/tree/{REVISION}"
    with urllib.request.urlopen(url, timeout=60) as response:
        entries: list[dict[str, object]] = json.load(response)
    return entries


def shards(entries: list[dict[str, object]]) -> list[tuple[str, str, str, int]]:
    """(name, split, sha256, size) of every shard: training in order, then validation."""
    found: list[tuple[str, int, str, str, int]] = []
    for entry in entries:
        match = _SHARD.fullmatch(str(entry["path"]))
        if not match:
            continue
        lfs = entry.get("lfs")
        if not isinstance(lfs, dict) or len(str(lfs.get("oid", ""))) != 64:
            raise SystemExit(f"{entry['path']}: the listing gives no SHA-256")
        found.append(
            (match[1], int(match[2]), str(entry["path"]), str(lfs["oid"]), int(lfs["size"]))
        )
    found.sort()
    return [(name, split, sha256, size) for split, _, name, sha256, size in found]


def render(rows: list[tuple[str, str, str, int]]) -> str:
    lines = [
        "# Written by tools/make_fineweb_manifest.py. Do not edit by hand.",
        'name = "fineweb10b-gpt2"',
        'description = "FineWeb, the 10-billion-token sample, as GPT-2 token ids: '
        'the token stream of the public GPT-2 Small and Medium lines"',
        'language = "en"',
        f'licence = "{LICENCE}"',
        'format = "token-bin"',
        f'vocab_hash = "{GPT2_VOCAB_HASH}"',
    ]
    for name, split, sha256, size in rows:
        lines += [
            "",
            "[[shards]]",
            f'name = "{name}"',
            f'split = "{split}"',
            f'url = "https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{name}"',
            f'sha256 = "{sha256}"',
            f"size_bytes = {size}",
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    rows = shards(listing())
    splits = [split for _, split, _, _ in rows]
    if splits.count("val") != 1 or splits.count("train") < 1:
        raise SystemExit(
            f"unexpected listing: {splits.count('train')} train, {splits.count('val')} val"
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(rows), encoding="utf-8", newline="\n")
    total = sum(size for _, _, _, size in rows)
    print(f"{OUT}: {len(rows)} shards, {total:,} bytes")


if __name__ == "__main__":
    main()
