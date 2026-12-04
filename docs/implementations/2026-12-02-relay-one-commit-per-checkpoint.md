# Relay piece 5, addition: one commit per checkpoint

2 December 2026 · FR-RLY-01, 03, 04, 13 · milestone 4, an addition to piece 5

**Everything here ran on a laptop CPU, against a stand-in for Hugging Face.**
Nothing has touched the real repository.

## Problem / Motivation

On the Hugging Face store every write is a commit. As piece 5 was first
built, a turn made about eleven commits for each checkpoint: one for each of
the four objects, one each for LATEST, the heartbeat and the metrics, and one
for each of the four objects of the checkpoint that retention removes. That
is about 26 commits an hour at a checkpoint every 25 minutes and about 130 an
hour in the acceptance test.

The Hub's documentation says limits on commits exist and does not publish
them. It advises several files per commit. A limit met for the first time on
Colab would cost GPU time. The owner decided on 2 December 2026 to put a
checkpoint's objects into one commit now, before the milestone is merged.

## What Changed

| File | Change |
| --- | --- |
| `src/cassandra_enos/relay/storage.py` | `Batched`, a second capability beside the five operations: `put_files` and `delete_many`. `FileToPut` names one file for it |
| `src/cassandra_enos/relay/hf.py` | `HubStorage` has the capability: each is one commit. `_verify` is split so that several files can be checked before any is removed |
| `src/cassandra_enos/relay/checkpoint.py` | Two helpers, `_store_objects` and `_remove_objects`, use the capability where a store has it. Publishing hands over all four objects together; retention hands over everything it removes together |
| `src/cassandra_enos/relay/storecheck.py` | Two more lines on a store with the capability: three files stored in one step and read back, and several objects removed in one step |
| `tests/fake_hub.py` | `corrupt` and `forget`: damage inside the service, with no commit |
| `tests/test_checkpoint.py` | Every test now runs against both stores: 80 tests, 40 on each |
| `tests/test_hf.py` | 12 more tests: the capability itself, a checkpoint as one commit, and the commit count of a relay |
| `tests/test_storecheck.py` | 4 more tests: the new lines, and three stores that fail them |
| `docs/SRS.md`, `docs/CHECKPOINT_STORE.md`, `docs/RELAY_ACCEPTANCE.md`, `docs/TRACEABILITY.md`, `CLAUDE.md` | The capability, the new commit figures, the two new lines of the report, the status of FR-RLY-01, 03, 04 and 13 |

## Implementation Approach

### The capability (`storage.Batched`)

```python
class Batched(Protocol):
    def put_files(self, files: Sequence[FileToPut]) -> None: ...
    def delete_many(self, keys: Sequence[str]) -> None: ...
```

It is not part of `Storage`, in the same way as `Reclaimable`. A caller asks
`isinstance(storage, Batched)` and otherwise uses `put_file` and `delete`
one object at a time. The local-folder backend does not have it: a folder
gains nothing. `ReadOnlyStorage` does not have it, so evaluation still cannot
write a checkpoint.

Contract of `put_files`: every file is stored under its key and verified as
`put_file` verifies. All or none: if one does not match, every one is removed
and `StorageChecksumError` is raised. Contract of `delete_many`: the objects
are gone afterwards; one that did not exist is not an error.

### On the Hugging Face store (`relay/hf.py`)

`put_files` is one commit that adds every file. Afterwards the Hub is asked
about each file, exactly as after a single put: the SHA-256 it records for a
large file, the git blob id for a small one. **"All or none" does not rest on
a commit being all or nothing**, which is in no documentation that was read
and which no command can try. If the Hub lists only some of the files, or
records a wrong checksum for one, all of them are removed again and the put
is refused.

`delete_many` first lists what is there, with one listing per folder, and
names only those objects in its commit. So it does not depend on how the Hub
treats a commit that removes a missing file, which is also unknown. Nothing
to remove is no commit. If the commit is refused, it looks again and tries
with what is left, three times, because another session's retention may have
removed some of them in the same moment. If objects are still there after
that, it is a `StorageError`.

### Publishing and retention (`relay/checkpoint.py`)

The difference between the stores is held in two helpers of a few lines.
Everything around them is the same on every store.

- **Publishing.** The manifest is now written to the scratch folder beside
  the three files, and its SHA-256 is computed from the same bytes. All four
  are handed to `_store_objects`, manifest last. LATEST is switched
  afterwards by a conditional put, as before.
- **Retention.** Every object of every folder to be removed is collected,
  each folder's manifest first, and handed to `_remove_objects` once.

Where objects go one at a time, the order still matters: the manifest is
stored last and removed first, so a folder never looks whole when it is not.
Where they go together there is no order. On both, what keeps a half-written
or half-removed folder harmless is that LATEST does not list it (FR-RLY-03).

### The store check (`relay/storecheck.py`)

On a store with the capability, `enos relay check-store` stores three files
in one step, lists them, reads each back against its checksum, and removes
them in one step together with a name that was never stored. It runs before
the clean-up, so a failure leaves nothing behind. The second line is skipped
when the first fails.

The rehearsal of the acceptance test uses a folder on Colab's disk, which
stores one object at a time. It no longer takes the path the real test
takes. These two lines are what tries that path on the real store.

## Mathematical / Statistical Details

Commits per checkpoint, counted from the stand-in's log. The relay test in
`tests/test_hf.py` pins every commit of one turn that saves a checkpoint and
removes one: eleven, of which these five belong to the checkpoint.

| | Before | After |
| --- | --- | --- |
| The checkpoint's four objects | 4 | 1 |
| LATEST | 1 | 1 |
| The heartbeat in the baton | 1 | 1 |
| The segment's metrics | 1 | 1 |
| Removing the checkpoint no longer kept | 4 | 1 |
| **Total** | **11** | **5** |

At a checkpoint every 25 minutes that is 2.4 × 5 = 12 commits an hour, and at
every 5 minutes, as in the acceptance test, 12 × 5 = 60. A turn makes six
more for the baton, the epoch in LATEST and the run log, and one for the
run's settings on its first turn. The metrics are a commit only when the
segment has logged something. The Hub's limit is not published, so whether
60 an hour is within it is not known.

## Design Decisions

- One commit per checkpoint, now and not after a failure on Colab: **the
  owner**, 2 December 2026.
- A second capability beside the five operations, and not a sixth operation:
  the engineer, following the owner's decision for reclaiming. The
  alternative, a batch operation on every backend, would have changed the
  interface FR-RLY-13 fixes at five.
- The local-folder backend does not have it: the engineer. The cost is two
  paths in `checkpoint.py`. It is met by keeping the difference to two
  helpers and by running every checkpoint test against both stores.
- Verifying each file after the commit, and removing all of them if one
  fails: the engineer. It is what a single put already did.
- The metrics, LATEST and the heartbeat stay commits of their own: the
  engineer. LATEST and the heartbeat are conditional writes and must be.

**A sentence added to the SRS:** the fourth point of "The Hugging Face
store", *A checkpoint is one commit*. The decision is the owner's and the
wording the engineer's. The owner accepted the wording on 2 December 2026.

## Verification

All on Windows 11, on a CPU, with the tiny model, in fp32, on 2 December
2026.

```bash
scripts/check.sh
uv run pytest tests/test_checkpoint.py tests/test_hf.py tests/test_storecheck.py
```

- `scripts/check.sh` from Git Bash: 696 passed, 1 skipped (the
  `torch.compile` test, which needs the C++ compiler on PATH).
- `tests/test_checkpoint.py`, 80 tests: the 39 tests that were there, on each
  store, and one that shows the two stores take the two paths. Among them: a
  publish that dies at any of five stages, a session that was taken over,
  the same step published twice, damaged and missing objects, retention and
  gate checkpoints. On the Hugging Face store the first four of the five
  stages are one case, because the four objects are one commit; what can go
  wrong with that commit is in `tests/test_hf.py`.
- `tests/test_hub.py`, 13 tests. New: the adapter hands four files from disk
  to the library in one call, and four removals in one call.
- `tests/test_hf.py`, 41 tests. New: several files are one commit; one file
  damaged, not listed, or with no checksum reported removes all four; a
  commit the Hub refuses stores none; a removal is one commit and quiet about
  what is missing; a removal another session made first is no error; a
  checkpoint is two commits and the third checkpoint three; a checkpoint the
  Hub stored wrongly is not published, leaves no folder, and the same step
  is published once the Hub behaves; in the whole relay nothing of a
  checkpoint went up or was removed one object at a time.
- `tests/test_storecheck.py`, 15 tests. New: the two lines on the stand-in; a
  store that loses one of three files, one that damages a file after
  checking it, and one that does not remove, each caught, with nothing left
  behind.
- **Deliberate faults:** 15 changes to the new code, one at a time (objects
  going up one at a time after all, files not verified, failed files left in
  the store, a removal that names what is not there, the check not reading
  back, and so on). The first run caught 14; the fifteenth showed a missing
  test, which was added; the second run caught 15 of 15. The 19 faults of
  piece 5 were run again on this code: 19 of 19.

**Not verified:**

- Anything against the real repository.
- That the Hub accepts a commit of two files of more than a gibibyte each
  with two small ones, and how long it takes. The check's three files are
  far smaller: with `--size-mb 256`, as in the notebook, the largest is
  64 MB. The first real checkpoint is the first time a commit of that size
  is made.
- The rehearsal of the acceptance test, on a folder, no longer takes the
  path the real store takes when a checkpoint is published.
- What the Hub does with a commit that removes several files, or a file
  that is not there. The code avoids the second by listing first.
- Whether five commits per checkpoint is within the Hub's limit.
- Anything on a GPU or on Colab.

## Related Docs

- [Relay piece 5](2026-12-02-relay-hugging-face-store.md): the store this
  adds to.
- [The checkpoint store](../CHECKPOINT_STORE.md): the report's two new lines
  and the commit figures.
- [SRS](../SRS.md): Data and interfaces, "The Hugging Face store".
- [Traceability](../TRACEABILITY.md): FR-RLY-01, 03, 04, 13.
- [Relay piece 1](2026-12-02-relay-storage-and-checkpoints.md): publishing
  and retention.
