"""Check shards of token ids against this project's tokenizer.

A dataset published as token ids is taken on trust in one respect: that its
ids are what the tokenizer gives for the text, with the end-of-text token
before each document. The data pipeline cannot check that, because it never
sees the text. This script checks it on shards already in the local cache:
it splits the ids into documents at the end-of-text token, decodes each
whole document, encodes it again, and counts the documents whose ids come
back unchanged.

It reads the cache and writes nothing. It fetches nothing: prepare the shards
first, and give the same cache folder here.

    uv run enos data prepare data/fineweb10b-gpt2/manifest.toml --tokenizer gpt2 \\
        --cache-dir ../enos-data --split val --shards 0
    uv run python tools/check_token_shards.py data/fineweb10b-gpt2/manifest.toml \\
        --tokenizer gpt2 --cache-dir ../enos-data --split val --shards 0

The exit status is 1 if any document differs.
"""

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

from cassandra_enos.data import ShardStore, load_manifest
from cassandra_enos.tokenizer import load_tokenizer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifest", help="path of a dataset manifest")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--split", required=True, choices=("train", "val"))
    parser.add_argument("--shards", type=int, nargs="+", required=True, metavar="INDEX")
    parser.add_argument(
        "--tokens",
        type=int,
        default=0,
        help="check only this many tokens from the start of each shard (default: all)",
    )
    args = parser.parse_args()

    manifest = load_manifest(Path(args.manifest))
    tokenizer = load_tokenizer(args.tokenizer)
    store = ShardStore(manifest, tokenizer, Path(args.cache_dir), evict=False)
    cached = set(store.cached(args.split))
    different = 0
    for index in args.shards:
        name = manifest.split(args.split)[index].name
        if index not in cached:
            print(f"{name}: not in the cache; prepare it first")
            return 2
        ids = store.tokens(args.split, index)
        head = np.asarray(ids[: args.tokens] if args.tokens else ids)
        starts = np.flatnonzero(head == tokenizer.eot_token)
        same = 0
        differ = 0
        # Whole documents only: from one end-of-text token to the next.
        for start, end in itertools.pairwise(starts.tolist()):
            document = head[start + 1 : end].tolist()
            if tokenizer.encode(tokenizer.decode(document)) == document:
                same += 1
            else:
                differ += 1
        different += differ
        print(
            f"{name}: {len(head):,} tokens checked, highest id {int(head.max())}, "
            f"starts with end-of-text: {int(head[0]) == tokenizer.eot_token}; "
            f"{same + differ:,} whole documents, {same:,} identical, {differ:,} different"
        )
    return 1 if different else 0


if __name__ == "__main__":
    sys.exit(main())
