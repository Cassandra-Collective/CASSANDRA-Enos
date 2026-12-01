"""Generate the small synthetic English corpus kept in the repository.

Tests and the benchmark train on this corpus, so that no test downloads a
dataset. The text is produced from a few sentence patterns and a fixed seed.
It is English, has enough structure for a tiny model to learn, and belongs to
this project, so it carries no outside licence.

Running the script again writes byte-identical files:

    uv run python tools/make_synthetic_corpus.py
"""

import hashlib
import json
import random
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "synthetic-english"
SEED = 20261201

# (file name, split, number of documents)
SHARDS = (
    ("train-000.jsonl", "train", 260),
    ("train-001.jsonl", "train", 260),
    ("train-002.jsonl", "train", 260),
    ("val-000.jsonl", "val", 130),
)

PEOPLE = (
    "the baker",
    "the pilot",
    "a young doctor",
    "the old sailor",
    "my neighbour",
    "the teacher",
    "a quiet farmer",
    "the engineer",
    "her brother",
    "the librarian",
    "a tired nurse",
    "the gardener",
    "the painter",
    "a clever student",
    "the driver",
)
VERBS = (
    ("opens", "opened"),
    ("carries", "carried"),
    ("repairs", "repaired"),
    ("watches", "watched"),
    ("paints", "painted"),
    ("cleans", "cleaned"),
    ("moves", "moved"),
    ("counts", "counted"),
    ("finds", "found"),
    ("builds", "built"),
)
THINGS = (
    "the wooden door",
    "a heavy box",
    "the small boat",
    "an old clock",
    "the red bicycle",
    "a long ladder",
    "the kitchen table",
    "a broken radio",
    "the garden gate",
    "a stack of books",
    "the iron bridge",
    "a paper map",
)
PLACES = (
    "near the river",
    "behind the station",
    "in the market",
    "at the harbour",
    "on the hill",
    "beside the school",
    "under the bridge",
    "in the workshop",
    "at the edge of town",
    "by the old mill",
)
TIMES = (
    "every morning",
    "before sunrise",
    "late in the evening",
    "on Sundays",
    "after the rain",
    "in early spring",
    "during the winter",
    "at noon",
)
REASONS = (
    "because the weather is fine",
    "so that the work is done on time",
    "although nobody asks for it",
    "while the others rest",
    "since the road is closed",
    "when the bell rings",
)
NUMBERS = ("two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "twelve")
OPENERS = ("Yesterday", "Last week", "Two days ago", "That afternoon", "A year ago")


def sentence(rng: random.Random) -> str:
    person = rng.choice(PEOPLE)
    present, past = rng.choice(VERBS)
    thing = rng.choice(THINGS)
    place = rng.choice(PLACES)
    pattern = rng.randrange(6)
    if pattern == 0:
        text = f"{person} {present} {thing} {place} {rng.choice(TIMES)}"
    elif pattern == 1:
        text = f"{rng.choice(OPENERS)}, {person} {past} {thing} {place}"
    elif pattern == 2:
        text = f"{person} {present} {thing} {rng.choice(REASONS)}"
    elif pattern == 3:
        count = rng.choice(NUMBERS)
        text = f"there are {count} people {place}, and {person} {present} {thing}"
    elif pattern == 4:
        other = rng.choice(PEOPLE)
        text = f"{person} and {other} {past} {thing} {rng.choice(TIMES)}"
    else:
        text = f"{rng.choice(TIMES)}, {person} {present} {thing} {place} {rng.choice(REASONS)}"
    return text[0].upper() + text[1:] + "."


def document(rng: random.Random) -> str:
    paragraphs = []
    for _ in range(rng.randint(1, 3)):
        paragraphs.append(" ".join(sentence(rng) for _ in range(rng.randint(2, 6))))
    return "\n\n".join(paragraphs)


def generate(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    entries = []
    for name, split, n_documents in SHARDS:
        lines = [json.dumps({"text": document(rng)}, ensure_ascii=True) for _ in range(n_documents)]
        payload = ("\n".join(lines) + "\n").encode("ascii")
        (out_dir / name).write_bytes(payload)
        entries.append((name, split, hashlib.sha256(payload).hexdigest(), len(payload)))

    manifest = [
        "# Written by tools/make_synthetic_corpus.py. Do not edit by hand.",
        'name = "synthetic-english"',
        'description = "Generated English sentences for CPU tests and the benchmark"',
        'language = "en"',
        'licence = "Apache-2.0, generated for this repository by tools/make_synthetic_corpus.py"',
        'format = "jsonl"',
    ]
    for name, split, digest, size in entries:
        manifest += [
            "",
            "[[shards]]",
            f'name = "{name}"',
            f'split = "{split}"',
            f'url = "{name}"',
            f'sha256 = "{digest}"',
            f"size_bytes = {size}",
        ]
    # newline="\n": the same bytes on every platform, so the checksums hold.
    (out_dir / "manifest.toml").write_text(
        "\n".join(manifest) + "\n", encoding="ascii", newline="\n"
    )


if __name__ == "__main__":
    generate(OUT_DIR)
