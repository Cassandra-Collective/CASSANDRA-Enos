# Relay piece 5: the Hugging Face checkpoint store

2 December 2026 · FR-RLY-03, 06, 13, NFR-07, OI-2, and towards NFR-06 · milestone 4, piece 5 of 5

**Everything here ran on a laptop CPU, against a stand-in for Hugging Face.**
No AI session has a token, and none may have one, so nothing in this piece
has touched the real repository. Whether the store works there is for a
member to find out, with one command, before any run depends on it.

## Problem / Motivation

Four members in four Colab sessions need one store they can all reach. The
owner chose a private Hugging Face repository (OI-2). Pieces 1 to 4 run on a
local folder, which only one machine can see.

The backend could not be tried against the service it is written for. Two
things follow. It is split so that almost all of its logic is tested against
a stand-in whose assumptions are written down. And a member gets one command,
`enos relay check-store`, that tries those assumptions on the real repository
and reports what it finds.

## What was learned first

From the Hugging Face documentation (read on 2 December 2026) and from the
source of `huggingface_hub` 2.5.0, the version now locked:

- **A conditional write exists.** `create_commit(parent_commit=...)`: "the
  commit will fail if `revision` does not point to `parent_commit`". Neither
  the documentation nor the source says which error a refusal raises, or that
  the check is atomic on the server. The client only sends the parent.
- **It versions the whole repository**, not one object. Any commit by anyone
  moves the head.
- **Large files are uploaded before the commit is made**, so an interrupted
  upload leaves no commit.
- **Deleting a file does not free its storage.** Old stored versions keep
  counting until the history is squashed (`super_squash_history`), and the
  quota can take up to 36 hours to show it.
- **A free organisation has 100 GB of private storage**, described as
  best-effort. The organisation is on the free plan.
- **A token is read from the `HF_TOKEN` environment variable.** In a Colab
  kernel the secret of that name can be read, but a command started with `!`
  is a separate process and sees only the environment variable.

## What Changed

| File | Change |
| --- | --- |
| `src/cassandra_enos/relay/hub.py` | New. `Hub`, the small port the store needs, and `HuggingFaceHub`, the only code that talks to Hugging Face |
| `src/cassandra_enos/relay/hf.py` | New. `HubStorage`: the storage interface on top of a `Hub` |
| `src/cassandra_enos/relay/storecheck.py` | New. `check_store`: tries a store in a scratch folder and reports, one line per check |
| `src/cassandra_enos/relay/storage.py` | `Reclaimable`: a capability beside the five operations, for a store in which deleting does not free space |
| `src/cassandra_enos/relay/turn.py` | `compact_store`, called after the baton is released when `relay.compact_after_turn` is true |
| `src/cassandra_enos/config.py` | `relay.compact_after_turn` (true) and `relay.hub_conditional_write_atomic` (false); neither is in the config hash |
| `src/cassandra_enos/cli.py` | `--store hf:<organisation>/<repository>`; `enos relay check-store`; `enos relay compact`; `status` shows what the store holds |
| `configs/accept.toml` | A checkpoint every 5 minutes, not every 25 |
| `notebooks/relay_turn.ipynb`, `notebooks/relay_acceptance.ipynb` | The store is filled in; the `HF_TOKEN` secret is copied to the environment without being printed; a `check` part |
| `pyproject.toml`, `uv.lock` | `huggingface-hub` 2.5.0 and what it brings (`hf-xet` 1.8.0 among them) |
| `tests/fake_hub.py` | New. The stand-in for a Hugging Face repository, with its nine assumptions listed |
| `tests/test_hf.py`, `tests/test_hub.py`, `tests/test_storecheck.py` | New. 29, 12 and 11 tests |
| `tests/conftest.py` | Forces the client library offline before anything is imported |
| `tests/test_cli.py`, `tests/test_colab.py`, `tests/test_config.py` | The new commands, the notebooks' token cell and `check` part, the two new settings |
| `docs/CHECKPOINT_STORE.md` | New. Setting the repository up, reading the report of `check-store`, the quota, what is assumed and what is unknown |
| `docs/SRS.md`, `docs/TRACEABILITY.md`, `docs/RELAY_TURN.md`, `docs/RELAY_ACCEPTANCE.md`, `CLAUDE.md`, `README.md` | The store as built, the status of each requirement, the decisions |

## Implementation Approach

### Two layers (`relay/hub.py`, `relay/hf.py`)

The pattern is ports and adapters. `Hub` is a port with exactly what the
store needs: the head commit, read a small file at a revision, download a
file, list a folder with each file's checksums, commit additions and
deletions with an optional parent, squash the history, report stored bytes,
say whether the repository is private.

`HuggingFaceHub(repo_id)` implements it with `HfApi`. It translates calls and
errors and holds no other logic. It never takes, reads or passes a token: the
library finds `HF_TOKEN` itself.

One thing in it is a decision and not a translation. **A refused commit is
classified by reading the head again, not by its status code.** If a commit
that named a parent fails and the head is no longer that parent, it is a
`HubConflictError`. Anything else is a `HubError`. So the code does not
depend on which error the service raises for a refusal, which nobody has
seen.

`HubStorage(hub, atomic=False, clock=None, retry_seconds=300)` is the storage
interface on top of a `Hub`. All of the logic is here, and all of it runs
against the stand-in.

| Operation | On Hugging Face |
| --- | --- |
| Put | One commit that adds the object under its final name. Then the Hub's own record of the object is compared with the expected checksum. An object that fails is deleted and `StorageChecksumError` is raised |
| Get | Read at the head, verified against the checksum the caller expects |
| List | The files under a prefix at the head. Files that are not objects of the store, such as the `.gitattributes` the Hub creates, are left out |
| Delete | One commit that removes the object. Quiet when it is already gone |
| Conditional put | See below |

An object's version is the SHA-256 of its content, as in the local backend,
so the layers above see one object's versions and not the repository's.

**Put writes in place.** The local backend writes a temporary file, verifies
it and renames it. A Hub commit cannot rename cheaply, so the object is
visible for a moment before it is verified. That harms nothing: a
checkpoint's objects go into a folder that nothing refers to until LATEST is
switched, and that folder is the temporary name FR-RLY-03 asks for.

**Conditional put: per object, on a per-repository check.** Contract:
`conditional_put(key, data, expected_version=)` returns the new version, or
raises `VersionConflictError` if the object is not the version expected, or
`StorageError` if the write could not be made in `retry_seconds`.

1. Read the head, and the object at that head.
2. If the object is not the version expected, it is a conflict.
3. If it already holds exactly these bytes, return.
4. Commit with that head as the parent.
5. If the commit was refused or failed, wait and go back to 1. The wait
   doubles from 1 second to 30.

Step 5 is the point. A commit to another run moves the head, so a refusal
alone says nothing about this object. Only step 2, on a fresh reading, can
call a conflict. On a later round, an object that holds our bytes means a
write that was reported as failed did land, and it is returned as a success.

Running out of time is a `StorageError` and not a conflict, because the
layers above read a conflict on LATEST as "this session was taken over" and
would stop a healthy session.

**Reads survive a squash.** Every read names the head commit, so that the
head and the object belong together. A squash changes every commit id. A
read that finds its commit gone starts again from the new head, up to four
times.

**`atomic` is false.** A baton claim on a store whose conditional put is not
known to be atomic is confirmed by reading the baton back after
`relay.claim_confirm_seconds` (FR-RLY-06, built in piece 2). The Hugging Face
store is treated that way until the team has seen `check-store` pass and sets
`relay.hub_conditional_write_atomic = true`.

### Reclaiming storage (`storage.Reclaimable`, `turn.compact_store`)

`Reclaimable` is a protocol with `compact()` and `stored_bytes()`. It is not
part of `Storage`: the five operations stay five, and the local backend does
not have it. `compact_store(storage, say=)` does nothing for a store that is
not `Reclaimable`. For one that is, it reads the stored bytes, squashes, and
says what the store held. A failure is said and not raised: the turn is over,
the baton is free, and the next turn tries again. A measurement that fails
does not stop the squash: the figure is only for the message.

`run_turn` calls it after `release` and `settle`, so a squash never happens
under the session's own saves. `enos relay compact` calls it by hand.

### Trying the real store (`relay/storecheck.py`)

`check_store(storage, scratch=, clock=, size_bytes=, races=, compact=)`
returns a `StoreReport`: a list of `Check(name, passed, detail)`, where
`passed` is `None` for a measurement. It uses only the storage interface, so
it runs on the local backend, which is how it is tested. It works under
`checks/<random>/` and removes that folder. It touches nothing under `runs/`,
except that `compact=True` squashes the whole repository, which a member must
ask for with `--compact`.

It checks: the repository is private; a small object is written and read
straight afterwards; a read with the wrong checksum is refused; listing; a
conditional write creates only once; a stale version is refused; of two
writers released at the same moment exactly one wins, several times over; a
small and a large file are stored from disk and verified; upload and download
speed; deletion; the bytes the store holds.

`enos relay check-store` exits 1 if any check failed.

### The token (NFR-07)

No command takes a token and no code of this project reads one. The notebooks
have one cell that copies the Colab secret into the session's environment,
for the commands started with `!`, and prints nothing:

```python
if STORE.startswith("hf:"):
    from google.colab import userdata

    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
```

### The stand-in (`tests/fake_hub.py`)

`FakeHub` is one branch of one repository in memory, with commits, parents,
squashes, a large-file threshold and a hook that runs before every commit,
which a test uses to make the Hub fail or to make another session commit at
that moment. Each thing it does is an assumption about the real service. The
nine are listed at the top of the file, with which of them `check-store`
tries on the real repository and which nothing tries.
`docs/CHECKPOINT_STORE.md` says the same for a member.

## Mathematical / Statistical Details

**The git blob id** of content `c` of `n` bytes is
`SHA-1("blob " + decimal(n) + NUL + c)`. The Hub reports it for every file,
and a SHA-256 only for a file in large-file storage. A small object is
verified by its blob id. SHA-1 is used here to detect damage, not to resist
an attacker. A large object for which the Hub reports no SHA-256 is compared
by blob id as well, which cannot match the blob id of a pointer file, so it
is refused.

**Storage.** A checkpoint of the depth-12 model is 2.79 GiB (measured on a
CPU in piece 4). 100 GB is 93.1 GiB.

- At a checkpoint every 25 minutes, 2.4 an hour: 2.79 × 2.4 = 6.7 GiB an
  hour. 93.1 / 6.7 = about 14 hours of training fill the quota if nothing is
  reclaimed.
- The flagship at an estimated 7 to 9 GB: 17 to 22 GB an hour, about 5 hours.
- The acceptance test, eight runs of about ten minutes: at the checkpoint
  interval of 3 minutes that piece 4 gave the `accept` config it would upload
  about 32 checkpoints, 89 GiB. At 5 minutes it uploads about 20, 56 GiB, and
  retains 16, 45 GiB.

With a squash after every turn the store should hold only what is retained.
Whether the quota follows quickly enough is not known.

**Upload time.** `2,996 MB / upload speed in MB per second` seconds for one
depth-12 checkpoint. The speed is what `check-store` measures.

## Design Decisions

Decided by the owner on 2 December 2026, each from a multiple-choice
question:

- The repository is `cassandra-collective/enos-checkpoints`, a private model
  repository.
- The token's secret and environment variable are both named `HF_TOKEN`.
- `huggingface_hub` is a normal dependency, not an optional one. No test uses
  the network.
- `enos relay check-store` exists.
- Storage is reclaimed automatically after each turn, by squashing history.
  The alternative was a command a member must remember to run.
- Put on Hugging Face writes in place and then verifies. The alternative,
  a temporary name and a second commit, doubles the commits and uploads
  nothing safer.
- The organisation stays on the free plan: 100 GB.
- The `accept` config checkpoints every 5 minutes.
- A claim reads back until the conditional write is proven on the real
  repository.
- Reclaiming is a capability beside the five storage operations, not a sixth.

Decided by the engineer within the working rules, for the owner to review:

- Classifying a refused commit by reading the head again, not by status code.
- A conditional put retries for five minutes and then fails as a store
  failure. The five minutes are a constant, not a setting.
- `HubStorage` and the port are separate, so the logic never needs the
  network.
- The store check uses only the storage interface.
- `tests/conftest.py` sets `HF_HUB_OFFLINE=1`, so that a test that reached
  for the network by mistake would fail and not succeed.

**Sentences added to the SRS, accepted by the owner on 2 December 2026.**
The section "The Hugging Face store" under the storage interface is new. Its
first and third points are the owner's decisions above. Its second, that a
conditional put is per object and that a write which cannot get through in
five minutes is a store failure, was the engineer's. NFR-07 now also says
the token is read under the name `HF_TOKEN` "by the client library and never
by the project's own code". NFR-06 now says the plan's quota, that a deleted
object counts until a squash, and that the software squashes after every
turn. The owner read all three in the report of this piece and accepted them
as written.

## Verification

All on Windows 11, on a CPU, with the tiny model, on 2 December 2026.

```bash
scripts/check.sh            # lock, format, lint, types, secret scan, tests
uv run pytest tests/test_hf.py tests/test_hub.py tests/test_storecheck.py
```

- `scripts/check.sh` from Git Bash: 638 passed, 1 skipped (the
  `torch.compile` test, which needs the C++ compiler on PATH).
- `tests/test_hf.py`, 29 tests: the five operations on the stand-in; an
  object the Hub stored wrongly is removed; a commit to another run is not a
  conflict and a change to the object is; running out of time is a store
  failure; a write that landed is recognised; of many sessions writing at
  once exactly one succeeds; a squash under a read or a write is survived;
  a squash the Hub refuses is said and ends no turn in an error;
  and a whole four-segment relay on the Hub store ends bit-identical to an
  uninterrupted run and leaves only the retained checkpoints counted after
  its squashes.
- `tests/test_hub.py`, 12 tests: what `HuggingFaceHub` sends to a stand-in
  for `HfApi` (the parent commit, the pinned revision) and how it maps
  errors; it never handles a token.
- `tests/test_storecheck.py`, 11 tests: the report on a good store, and that
  it catches a store that does not enforce the parent commit, a public
  repository, a store that reports no checksum.
- **Deliberate faults:** 19 changes were made to the code and the notebooks
  one at a time, each a way this piece could be wrong (a put not verified, a
  conflict reported at once when the head moved, the parent commit not sent,
  the token printed by a notebook, and so on). The tests caught 19 of 19.

**Not verified:**

- Anything against the real repository. Not one request has been sent to
  Hugging Face.
- That the service refuses a commit whose parent is not the head, with any
  error, and that two such commits cannot both be accepted.
- That it reports a SHA-256 for a large file, including under Xet storage.
- Upload and download speed from Colab, and the download allowance.
- **Rate limits on commits.** As this piece was first built, a turn made
  about eleven commits per checkpoint: about 26 an hour at the default
  interval, about 130 an hour in the acceptance test. The Hub's
  documentation says limits on commits exist and does not publish them, and
  it advises several files per commit. The owner decided on 2 December 2026
  to put a checkpoint's objects into one commit. That is built: see
  [one commit per checkpoint](2026-12-02-relay-one-commit-per-checkpoint.md).
  A turn now makes five commits per checkpoint. Whether a limit is met is
  still unknown.
- That a member's token may squash the history, how long the quota takes to
  follow, and what happens when the quota is reached.
- Whether a squash can remove a large file another member has uploaded but
  not yet committed. The check after a put compares the checksum the Hub
  records and does not read the file back, so such damage would show only at
  the next resume, as a failed download and a fallback.
- The race of two writers in `check-store` is five rounds. The store
  refuses a stale write from what it reads before it sends a commit, so a
  round in which one writer was slower passes without the service refusing
  anything, and the report cannot tell such a round from one in which both
  read before either wrote. A failure is proof that the service does not
  enforce the parent commit. A pass is evidence, not proof. Whether a pass
  is enough to set `relay.hub_conditional_write_atomic` is the owner's
  decision.
- The notebooks' token cell, and `huggingface_hub` 2.5.0 beside the
  libraries a Colab runtime comes with.
- Anything on a GPU.

How a member finds out: `docs/CHECKPOINT_STORE.md`, starting with
`PART = "check"` in `notebooks/relay_acceptance.ipynb`.

## Related Docs

- [The checkpoint store](../CHECKPOINT_STORE.md): setup, the report, the
  quota, the assumptions.
- [SRS](../SRS.md): Data and interfaces, "The Hugging Face store"; OI-2;
  NFR-06; NFR-07; FR-RLY-03, 06, 13.
- [Traceability](../TRACEABILITY.md): FR-RLY-06, FR-RLY-13, NFR-07.
- [Relay piece 1](2026-12-02-relay-storage-and-checkpoints.md): the storage
  interface and the local backend.
- [Relay piece 2](2026-12-02-relay-baton-and-run-log.md): the read-back
  claim.
- [Running the relay acceptance test](../RELAY_ACCEPTANCE.md).
