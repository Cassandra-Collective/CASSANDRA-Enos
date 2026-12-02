# Relay piece 1: the storage interface, the local-folder backend and checkpoints

2 December 2026 · FR-RLY-01, 03, 04, 10, 13 and NFR-09 · milestone 4, piece 1 of 5

## Problem / Motivation

The trainer can hand over a snapshot and resume from one exactly, but a
snapshot lives in one session's memory. A Colab session can end at any moment,
so a run survives only if its checkpoints reach a store every member can read,
whole or not at all. This piece builds where checkpoints live and how they are
written, verified, kept and recovered. The baton, the run log and the commands
come in the next pieces and build on it.

Three failures it must rule out:

- **A half-written checkpoint is used.** A session dies during an upload and
  the next session resumes from a mixture of old and new files.
- **A damaged checkpoint is used, or ends the run.** One flipped byte in the
  store either corrupts training silently or leaves the run with nothing.
- **A session that was taken over overwrites the new holder's work.** A slow
  session wakes up after a takeover and publishes an older state as the latest.

## What Changed

| File | Change |
| --- | --- |
| `src/cassandra_enos/relay/__init__.py` | New package. Imports nothing, so the storage modules load without PyTorch |
| `src/cassandra_enos/relay/storage.py` | New. The storage interface: the five operations, the errors, key validation |
| `src/cassandra_enos/relay/local.py` | New. The local-folder backend, with and without an atomic conditional write |
| `src/cassandra_enos/relay/checkpoint.py` | New. Publish, load with fallback, retention, and raising LATEST's epoch |
| `src/cassandra_enos/state.py` | `tensors_to_file` and `file_to_tensors`: safetensors to and from a file |
| `src/cassandra_enos/config.py` | A `[relay]` section with `retain_checkpoints = 2`, not hashed |
| `tests/test_storage.py` | New. 54 tests of the interface and the backend |
| `tests/test_checkpoint.py` | New. 39 tests of checkpoints in the store |
| `tests/test_config.py` | `relay.retain_checkpoints` joins the agreed list of unhashed fields |
| `docs/SRS.md` | Store layout, the storage operations, the LATEST record, FR-RLY-04 and FR-RLY-10 |
| `docs/TRACEABILITY.md` | Rows for FR-RLY-01, 03, 04, 06, 10, 13 and NFR-09 |
| `CLAUDE.md` | The layout, two more decisions, and the state of piece 1 |

`trainer.py` did not change.

## Implementation Approach

### The storage interface (`relay/storage.py`)

A `Protocol` with the five operations of the SRS. Each backend implements it.

| Operation | Methods | Contract |
| --- | --- | --- |
| Put | `put(key, data) -> sha256`, `put_file(key, path, sha256=)` | Written under a temporary name, verified by checksum, then made visible in one step. A put that fails leaves the previous object, or none |
| Get | `get(key, sha256=)`, `get_file(key, path, sha256=)`, `get_versioned(key)` | A checksum the caller expects is verified before anything is returned; `get_file` leaves the destination only if it matched. `get_versioned` returns the bytes with a version token, or `None` |
| List | `list_keys(prefix)` | The visible keys that start with the prefix, sorted |
| Delete | `delete(key)` | Removes an object; removing a missing one is not an error |
| Conditional put | `conditional_put(key, data, expected_version=) -> version` | Writes only if the object is at that version; `None` means it must not exist yet. Raises `VersionConflictError`, and then changed nothing |

Two rules of the contract matter to every caller:

- **A version is opaque.** It may be compared and handed back, nothing else.
  In the local backend it is the content's SHA-256; in the Hugging Face
  backend it will be whatever that service offers.
- **A refusal may be spurious.** A backend may version the whole store and
  not one object, so a conditional put can be refused although the object did
  not change. A caller that is refused reads the object again and decides
  from its content. `atomic_conditional_put` says whether two simultaneous
  conditional puts can both succeed.

A key is a relative path of parts joined by `/`. Each part must start with a
letter or digit, which rules out `..`, absolute paths, backslashes and the
backend's own hidden folders in one check.

### The local-folder backend (`relay/local.py`)

One file per object under a root folder. A put writes to `.enos-tmp/<random>`,
flushes it to disk, hashes the file that is now on disk, compares, and renames
it into place. The rename is the single step that makes the object visible.

Atomic mode: a conditional put holds an operating-system file lock on
`.enos-locks/<hash of the key>.lock` while it compares and writes. The lock is
`fcntl.flock` on Linux and `msvcrt.locking` on Windows. Both belong to the
open file, so two threads of one process exclude each other just as two
processes do, and both are released by the system if the process dies, so a
crash cannot leave the store locked.

Non-atomic mode (`atomic=False`): the same comparison and the same write with
nothing held in between, as a folder behaves that cannot lock, such as a
shared mounted Drive. `before_conditional_write` is a hook called in that gap.
A test puts a rival write there, so the race is reproduced exactly, without
sleeping. This mode exists so that piece 2 can test the read-back claim of
FR-RLY-06.

On Windows, replacing, reading or deleting a file that another handle has
open fails with `PermissionError`. That was measured on the laptop. Such a
clash lasts as long as a small read, so those three operations are retried
for up to two seconds on Windows only.

### Checkpoints (`relay/checkpoint.py`)

```
runs/<run>/LATEST
runs/<run>/checkpoints/step-<n>-e<epoch>/weights         safetensors
runs/<run>/checkpoints/step-<n>-e<epoch>/optimizer       safetensors
runs/<run>/checkpoints/step-<n>-e<epoch>/state.json      step, cursor, random state, config hash, seed, commit
runs/<run>/checkpoints/step-<n>-e<epoch>/manifest.json   SHA-256 and size of the three files
runs/<run>/results/                                      result records (written by evaluation, piece 3)
```

**The chain.** LATEST lists the verified checkpoints, newest first, each with
the SHA-256 of its manifest. The manifest holds the SHA-256 and size of each
file. So one small object vouches for everything, and "Get verifies against a
checksum" has a meaning for every object of a checkpoint. The SHA-256 of the
manifest is the checkpoint's checksum: `CheckpointRef.checksum`, and the value
a result record's `checkpoint_checksum` holds. The manifest also copies the
config hash, seed, commit, precision and PyTorch version out of the state, so
piece 3 can run the resume checks before it fetches gigabytes of weights.

**`publish_checkpoint(storage, run, snapshot, *, epoch, scratch, now, retain=2, drop=())`**

1. Read LATEST. If it carries a higher epoch than this session's, raise
   `PublishConflictError` before anything is uploaded. If it already lists
   this step and epoch, return that checkpoint and write nothing: one session
   holds an epoch and cannot be at one step in two states.
2. Write the three files to local scratch. The safetensors library writes
   tensors from their own memory. Hash each file by reading it back in chunks.
3. `put_file` each one. The backend verifies what it stored against that hash.
4. `put` the manifest.
5. Switch LATEST with a conditional put on the version read in step 1. The
   new list is this checkpoint followed by the earlier ones, cut to `retain`.
6. Run retention. A failure here is reported in the result and does not undo
   the publish.

Until step 5 succeeds LATEST names the previous checkpoint, whose files
nothing has touched, because every checkpoint has a folder of its own. That
is what makes the write atomic (FR-RLY-03). If step 5 is refused, the store
decides what happened: LATEST is read again. A higher epoch means this session
was taken over. LATEST already being what was wanted means the write landed
and only the answer was lost. Otherwise the switch is tried again, three times
in all.

**`load_checkpoint(storage, run, *, scratch)`** walks LATEST's list from the
newest. For each checkpoint it fetches the manifest against the hash LATEST
gives, then each file against the hash the manifest gives, and only then
parses anything (NFR-09). A missing object, a checksum mismatch or objects
that disagree reject that checkpoint and the next one is tried (FR-RLY-10).
The result lists what was rejected and why, so the caller can record the
fallback and pass the rejected checksums as `drop` to its next publish. If
every checkpoint is rejected it raises `NoUsableCheckpointError`. It returns
`None` only for a run that has no checkpoint at all, so a damaged store can
never look like a new run. Any other storage error, such as the store being
unreachable, is raised as it is: it says nothing about the checkpoint and is
no reason to fall back.

**Retention** (`apply_retention`) runs only after LATEST has switched. It
keeps every folder LATEST lists and every folder whose manifest hash a result
record under `runs/<run>/results/` names. It deletes the rest: superseded
checkpoints and folders left by an upload that never finished. Two guards:

- If any result record cannot be read, nothing is deleted. It might be the
  record that protects a gate checkpoint.
- A session never deletes a folder of a higher epoch than its own. That
  folder belongs to a session that took the run over and may still be
  uploading.

**The publish guard** (`fence`). The epoch is the baton's counter, which
piece 2 raises on every claim and takeover. A takeover calls
`fence(storage, run, epoch=new)`, which rewrites LATEST with the new epoch
and the same checkpoints. That closes both ways a taken-over session could
still publish:

- Its next publish reads LATEST, sees a higher epoch and stops (step 1).
- If the takeover lands after that check, during the upload, the rewrite has
  changed LATEST's version, so the conditional put of step 5 is refused, the
  re-read shows the higher epoch, and the publish fails.

There is no time window in between, as long as the backend's conditional put
is atomic.

## Mathematical / Statistical Details

No training arithmetic changed. Two facts carry the correctness argument:

- **Bit-identical resume through the store.** With the tiny model on a CPU in
  fp32, a run trained as four sessions of 6 steps, each a new trainer that
  restores from `load_checkpoint`, ends with weights, optimizer state and
  validation loss exactly equal (`torch.equal`, not a tolerance) to an
  uninterrupted run of 24 steps. The stored files are also byte-for-byte what
  `Snapshot.to_files()` gives in memory.
- **Checksums.** SHA-256 throughout. A manifest hash in LATEST plus file
  hashes in the manifest means any change to any object of a listed
  checkpoint changes a hash that something else has already fixed.

The canonical config hash did not move: `relay.retain_checkpoints` is declared
`unhashed`, and the pinned hashes in `configs/` still load.

## Design Decisions

Decided by the owner on 2 December 2026, each from a multiple-choice question:

- **Chained checksums**, over a checksum file per object (an object and its
  checksum file cannot be replaced in one step) and over verifying only the
  three files (nothing would verify the manifest).
- **The epoch guard on LATEST**, over re-reading the baton before a publish
  (which leaves a window of seconds) and over the heartbeat alone.
- **Folders carry the epoch**, `step-<n>-e<epoch>`, over keeping `step-<n>`
  and relying on fallback when two sessions collide in one folder.
- **The safetensors library writes the files**, over a hand-written writer
  that streams tensor by tensor. Measured on the laptop with safetensors
  0.8.0: `save_file` used 1 MiB of extra memory for 256 MiB of tensors, so it
  holds no serialised copy. Each file is then hashed by reading it back in
  chunks, which costs one extra read per file and no extra memory. The copy
  that remains is the trainer's snapshot. The earlier estimate of 17 GB of host memory for a flagship checkpoint
  therefore halves; whether the remaining copy fits Colab's host memory is to
  be measured on Colab.
- **Retention reads result records in the store**, over records in the
  repository (a record not yet committed protects nothing) and over a pin
  command (it depends on someone remembering).
- **A second backend mode without an atomic conditional write.**
- **A branch and a pull request**, so CI gives the Linux result of each piece
  before the owner reviews it.

Added by the engineer and accepted by the owner on 2 December 2026, after the
code was written. Each adds a sentence to a requirement in `docs/SRS.md`:

- **FR-RLY-04: if a result record cannot be read, nothing is deleted.** The
  record that cannot be read may be the one that protects a gate checkpoint.
- **FR-RLY-10: if no retained checkpoint passes verification, training is
  refused and the run is never started again from nothing.** Without it, a
  damaged store would look like a new run and silently discard weeks of work.

Decided by the engineer within those answers:

- **Only verification failures cause a fallback.** Treating an unreachable
  store as damage would throw away a checkpoint interval on every network
  error.
- **Retention fails closed and never fails a publish.** The new checkpoint is
  safe before retention starts, so a retention problem is reported, not
  raised.
- **`list_keys`, not `list`**, so the method does not shadow the built-in
  type inside the class.
- **`sha256_file` is repeated in `relay/storage.py`** (six lines), so the
  storage modules do not import the data pipeline.

## Verification

All on the owner's laptop: Windows 11, CPU only, the tiny model (depth 2,
width 64), fp32, PyTorch 2.10.0 CPU build, Python 3.12.10, from Git Bash, on
the local-folder backend.

```bash
scripts/check.sh
```

Result: lock check, formatter, linter, type checker and secret scan pass;
410 tests passed and 1 skipped (the `torch.compile` test, no compiler on
PATH). 94 of the tests are new: 54 for storage, 39 for checkpoints and one
config case. The whole suite took 45 seconds.

What the new tests show:

- Each of the five operations, in both backend modes; ten invalid keys and
  four invalid prefixes refused.
- Conditional put under contention: sixteen threads, creating and replacing,
  and four separate processes. Exactly one writer succeeds each time. These
  three tests were repeated 25 times with no failure.
- Without the atomic write, two writers both succeed, and a read-back shows
  the loser that it lost.
- A publish killed before each of its five writes leaves LATEST on the
  previous checkpoint, which still loads whole.
- Each of the four objects damaged in turn, and one missing: caught, and the
  previous checkpoint used. Both checkpoints damaged: refused.
- A pickle swapped in for the weights is rejected by checksum and never
  reaches a parser.
- Retention keeps two, keeps a checkpoint a result record names, and deletes
  nothing when a record cannot be read (four kinds of bad record).
- Publishing again at a step and epoch LATEST already lists writes nothing.
- The canonical hash of each of the five named configs is the same on `main`
  and on this branch.
- A session at a lower epoch cannot publish, whether the takeover came before
  its publish or during its upload.

The tests were also checked against deliberate faults. Seven were put into the
code one at a time (the epoch check removed, `get_file` not verifying, the
manifest hash not checked on load, retention ignoring result records,
retention deleting later epochs, the lock not taken, `put` not verifying). A
test failed for each.

Not verified:

- **Linux**, until CI has run on the pull request. `fcntl.flock` and the
  Linux branch of the type check cannot run on this laptop.
- **Any real store.** No Hugging Face repository, no Drive, no network. Upload
  speed, quota and the real conditional write are unknown.
- **Real checkpoint sizes.** The largest file in these tests is under 1 MB.
  Nothing here says how long a flagship checkpoint takes to write, hash or
  upload, or whether its snapshot fits Colab's host memory.
- **Two machines on one network folder.** The file lock is tested on one
  machine only.
- **Anything on a T4, an L4 or an A100, in bf16 or fp16, or on Colab.**

Known limits:

- After a fallback, the caller must pass the rejected checksums as `drop` to
  its next publish. If it does not, the damaged checkpoint stays in LATEST and
  retention removes the good one behind it. Piece 3 wires this and must test it.

- LATEST itself has no checksum. If it cannot be parsed, loading is refused
  with a clear error and a member must look at the store.
- A crash during a put can leave a file in `.enos-tmp/`. It is never listed
  and never used, and nothing removes it yet.
- Retention reads every leftover folder's manifest when result records
  exist. That is a few small reads per publish.

## Related Docs

- [SRS](../SRS.md): Relay requirements; Data and interfaces.
- [Traceability](../TRACEABILITY.md).
- [The checks pass on a Windows laptop](2026-12-02-windows-portability.md).
