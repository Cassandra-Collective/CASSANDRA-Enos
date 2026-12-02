# The checkpoint store

The team's checkpoint store is a private Hugging Face repository,
`cassandra-collective/enos-checkpoints`. Every checkpoint, baton and run log of
every run lives in it, under `runs/<run>/`.

**Nothing in this guide has been run against the real repository.** The
software was written and tested against a stand-in for Hugging Face, because
an AI session has no token and must not have one. What the stand-in assumes
about the real service is listed below, and one command, `enos relay
check-store`, tries each assumption on the real repository. Run it before
anything else.

## Set up, once

1. **Create the repository.** On Hugging Face, in the `cassandra-collective`
   organisation, create a *model* repository named `enos-checkpoints`. Set it
   to **private**.
2. **Give the four members write access** to it through the organisation.
3. **Each member makes a token** for themselves under *Settings → Access
   Tokens*: a fine-grained token with write access to this one repository is
   enough.
4. **Each member stores it as a Colab secret** named `HF_TOKEN`: the key icon
   in Colab's left bar, *Add new secret*. Colab asks once per notebook
   whether the notebook may read it.

Never paste a token into a notebook cell, a chat, an issue or a commit. The
software never asks for one: the Hugging Face library reads `HF_TOKEN` from
the session's environment, and the notebooks copy the secret there without
printing it.

## Try the store, before anything else

One member, once, in `notebooks/relay_acceptance.ipynb` with `PART = "check"`.
It works in a folder of its own, `checks/<random>/`, and removes it. It
touches nothing under `runs/`. Paste the whole report to the team.

| Line | What it shows | If it fails |
| --- | --- | --- |
| the repository is private | Nobody outside the team can read the checkpoints | Make it private before storing anything |
| a small object is written, and read straight afterwards | A read sees a write at once | Stop. Baton and LATEST depend on it |
| a read with the wrong checksum is refused | Damage would be noticed | Stop |
| an object is listed under its prefix | Listing works | Stop |
| a conditional write creates an object only once | A second writer is refused | Stop. The baton depends on it |
| a conditional write that names a stale version is refused | An old view of the baton cannot overwrite a new one | Stop |
| of two writers at the same moment exactly one wins | The service enforces the parent commit: this is the check nobody has seen pass | Leave `relay.hub_conditional_write_atomic` false, and tell the team |
| a small file is stored from disk and verified | A file kept as a plain git file is verified by its blob id | Stop |
| a large file is stored from disk and verified | The service reports a SHA-256 for a file in large-file storage | Stop. Checkpoints could not be verified |
| upload speed, download speed | How long a checkpoint takes | See "Is it fast enough" |
| objects are deleted, and the scratch folder is left empty | Delete works | Remove `checks/` by hand |
| the store holds | Bytes held, old versions included | See "Storage" |

With `--compact` it also squashes the repository's history. That is not in
the notebook, because it cannot be undone and it is repository-wide. Run it
by hand once, on the new and still empty repository:

```bash
enos relay check-store --compact --size-mb 256
```

| Line | What it shows | If it fails |
| --- | --- | --- |
| the history is squashed and every object is kept | A member's token may squash, and a squash loses no file | Storage cannot be reclaimed: see "Storage" |
| after the squash the store holds | What the squash freed | The figure can take 36 hours to change |

**When every line has passed**, the team may set
`relay.hub_conditional_write_atomic = true`, in one commit to the configs.
Until then every claim of a baton is also confirmed by reading it back after
15 seconds, as for a store that cannot lock.

## Is it fast enough

A checkpoint of the G1-sized model is 2.79 GiB (measured). Training stops
`relay.final_save_minutes`, 15 by default, before the session time a member
states, to write and upload the last one.

```
seconds to upload a checkpoint = 2,996 MB / upload speed in MB per second
```

If that is more than a few minutes, raise `final_save_minutes`. If it is more
than the checkpoint interval, raise the interval too: a save that takes
longer than the interval means the run does little but save. The flagship's
checkpoints are estimated at 7 to 9 GB, about three times this.

## Storage

The organisation is on the free plan. The Hugging Face documentation gives a
free organisation **100 GB of private storage**, and calls it best-effort.

**Deleting a file does not free its space.** Hugging Face keeps old versions
until the repository's history is squashed, and says the freed space can take
up to 36 hours to show. So:

- After every turn, once the baton is released, `enos train` squashes the
  history. It says so, and how much the store held.
- `enos relay compact` does the same by hand.
- `enos relay status` shows what the store holds.
- A squash cannot be undone. It removes the list of past commits. It keeps
  every current file: checkpoints, batons, run logs, result records.

How fast the quota fills, from the measured checkpoint size:

| Run | Uploaded per hour of training | 100 GB lasts, if nothing were reclaimed |
| --- | --- | --- |
| G1-sized, a checkpoint every 25 minutes | 6.7 GiB | about 14 hours |
| Flagship at 7 to 9 GB, every 25 minutes | 17 to 22 GB | about 5 hours |
| The acceptance test, all eight runs | 56 GiB in total | once |

With a squash after every turn the store should hold only what is retained:
two checkpoints per run, and gate checkpoints. Whether the quota follows
quickly enough is not known. **If the free quota is enforced and updates
slowly, the flagship run will not fit**, and the team will have to choose: a
paid plan (the documentation gives 1 TB per seat), a longer checkpoint
interval, or another store. Watch the organisation's storage page during the
acceptance test. That is the first real measurement.

## What the software assumes about Hugging Face

Each of these is how the stand-in used in the tests behaves. `check-store`
tries 1, 2, 5 and 6, and with `--compact` 7 and 8. Nothing tries 3 and 4:
they are read from the documentation and the library's source.

1. A commit that names a parent is refused unless the head is that parent.
   The documentation says the commit "will fail". It does not say with which
   error, and the software does not rely on one: it asks for the head again.
2. That check is atomic: two commits naming the same parent cannot both be
   accepted. **Not stated anywhere.** The race line tests it.
3. A commit is all or nothing.
4. A large file is uploaded before the commit is made, so an interrupted
   upload leaves no commit. This is in the library's source.
5. The service reports a SHA-256 for a file in large-file storage, including
   under its newer Xet storage, and a git blob id for a small file.
6. A read straight after a commit sees that commit.
7. A squash keeps the current files and changes every commit id.
8. A member's write token may squash the history.

Not tested by any command, and unknown:

- Whether a commit that names a parent that was squashed away is refused
  cleanly. The software treats any failure there as "read again".
- **Rate limits on commits.** A turn makes about eleven commits per
  checkpoint: one for each of its four objects, one each for LATEST, the
  heartbeat and the metrics, and one for each object of the checkpoint
  retention removes. That is about 26 commits an hour at a checkpoint every
  25 minutes, and about 130 an hour in the acceptance test, at every 5. The
  Hub's documentation (read on 2 December 2026) publishes no limit for
  commits: "We don't currently document the rate limits for those specific
  actions". It does advise several files per commit. A limit that is hit
  answers with HTTP 429, which the store treats like any failure: it waits
  and tries again, and a save that cannot be made in
  `relay.save_retry_minutes` fails. If the acceptance test's rehearsal on
  the real store shows 429 errors, tell the team: the fix is to put a
  checkpoint's objects into one commit, which is a change for the owner to
  decide.
- The download allowance of the free plan. A turn downloads one checkpoint.
- Whether a squash by one member can remove a large file that another
  member has uploaded but not yet committed. A turn squashes only after it
  has released the baton, and the next member may already be saving. If
  the Hub refused that commit, the save would be tried again. If it
  accepted it, nothing would notice at once: the check after a put compares
  the checksum the Hub records and does not read the file back. The damage
  would show at the next resume, where the download fails its checksum and
  the previous checkpoint is used (FR-RLY-10).
- How the service behaves when the quota is reached.

## Colab

`tools/colab_install.py` installs the locked versions of the project's
dependencies. That now includes `huggingface_hub` 2.5.0, which replaces
whatever version the Colab runtime came with. Other libraries in that
runtime that depend on an older version may complain. The project does not
use them.

## Using a folder instead

Any command takes a folder as the store: `--store /content/enos-store`, or
`ENOS_STORE`. A folder on Colab's own disk is lost with the session, and no
other member can see it. It is for the rehearsal of the acceptance test and
for trying things on a laptop.
