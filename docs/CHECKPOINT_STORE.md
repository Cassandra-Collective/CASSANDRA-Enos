# The checkpoint store

The team's checkpoint store is a private Hugging Face repository,
`cassandra-collective/enos-checkpoints`. Every checkpoint, baton and run log of
every run lives in it, under `runs/<run>/`.

The software was written and tested against a stand-in for Hugging Face,
because an AI session has no token and must not have one. What the stand-in
assumes about the real service is listed below, and one command, `enos relay
check-store`, tries each assumption on the real repository.

**Only the store check has been run against the real repository**, twice,
on 5 December 2026, in the owner's Colab session with the owner's token:
once as the notebook runs it and once with `--compact`. Every line passed
both times; the reports are in
[the record of those runs](implementations/2026-12-05-store-check-on-colab.md).
The squash was allowed, on a repository that held none of the project's
objects, and the figure for what the store holds had not fallen straight
afterwards. Nothing else in this guide has been run there: not a
checkpoint, not a turn. The checks ran on Python 3.13, which the project's
tests do not cover.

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
| of two writers at the same moment exactly one wins | Evidence that the service enforces the parent commit. See "What the two-writer line can show" | Leave `relay.hub_conditional_write_atomic` false, and tell the team |
| a small file is stored from disk and verified | A file kept as a plain git file is verified by its blob id | Stop |
| a large file is stored from disk and verified | The service reports a SHA-256 for a file in large-file storage | Stop. Checkpoints could not be verified |
| upload speed, download speed | How long a checkpoint takes | See "Is it fast enough" |
| three files are stored in one step and verified | Several files go in one commit, which is how a checkpoint is stored, and each is read back. The largest is a quarter of `--size-mb`, far smaller than a checkpoint | Stop. Checkpoints could not be stored |
| several objects are removed in one step | Several files leave in one commit, which is how an old checkpoint is removed | Tell the team. Old checkpoints would pile up |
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

### What the two-writer line can show

The store refuses a stale write in two places. It reads the object first and
refuses at once if the object has changed. Only then does it send a commit
that names the head it read, which the service must refuse if the head has
moved. The lines "creates an object only once" and "names a stale version"
pass by the first of these alone. They show nothing about the service.

Only the two-writer line can reach the second. Two writers are released at
the same moment, five times. In a round where both read before either wrote,
the service itself must refuse one, and two winners would be reported. In a
round where one writer was slower, it sees the other's write and is refused
by the first check. The report cannot tell the two kinds of round apart.

So a failure of this line is proof that the service does not enforce the
parent commit. A pass is evidence, not proof.

Until the team sets `relay.hub_conditional_write_atomic = true`, every claim
of a baton is also confirmed by reading it back after 15 seconds, as for a
store that cannot lock. That costs 15 seconds a turn. Every line passing is
necessary before setting it. Whether it is enough is the owner's decision.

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
tries 5 and 6, and with `--compact` 7 and 8. It tries 1 and 2 only as far as
the two-writer line can: see above. Nothing tries 3 and 4: they are read from
the documentation and the library's source.

1. A commit that names a parent is refused unless the head is that parent.
   The documentation says the commit "will fail". It does not say with which
   error, and the software does not rely on one: it asks for the head again.
2. That check is atomic: two commits naming the same parent cannot both be
   accepted. **Not stated anywhere.** The race line tests it.
3. A commit is all or nothing. The store does not rely on it for a
   checkpoint: after the one commit that holds a checkpoint's four objects,
   it asks the Hub about each of them, and removes all four if one is wrong.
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
- **Rate limits on commits.** A turn makes five commits per checkpoint: one
  for its four objects together, one each for LATEST, the heartbeat and the
  metrics, and one that removes the checkpoint retention no longer keeps.
  That is about 12 commits an hour at a checkpoint every 25 minutes, and
  about 60 an hour in the acceptance test, at every 5. A turn makes six or
  seven more for the baton and the run log. The Hub's documentation (read on
  2 December 2026) says that limits on commits exist and that it does not
  publish them. It advises several files per commit, which is why a
  checkpoint is one commit. For its general request limits it documents an
  HTTP 429 answer; what a commit limit answers with is not documented. The
  store treats any failure alike: it waits and tries again, and a save that
  cannot be made in `relay.save_retry_minutes` fails. If saves fail on the
  real store with errors about quotas or too many requests, tell the team.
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

`tools/colab_install.py` builds the project's own Python 3.12 environment,
with the locked versions of its dependencies. That includes
`huggingface_hub` 2.5.0. The Colab runtime's own packages are left as they
came. Until 5 December 2026 the script installed into the runtime's own
Python and replaced its `huggingface_hub`; the store checks of that day ran
that way, on Python 3.13.

## Using a folder instead

Any command takes a folder as the store: `--store /content/enos-store`, or
`ENOS_STORE`. A folder on Colab's own disk is lost with the session, and no
other member can see it. It is for the rehearsal of the acceptance test and
for trying things on a laptop.
