# The store check on the real repository, from Colab

5 December 2026 · OI-2, OI-10, FR-RLY-13, NFR-06, NFR-07 · code commit
`045ba790c7e3cb4f329e3647729293c49b1d278f`, no code changed

**This is a store check, not a gate and not the relay acceptance test.**
Nothing was trained. It ran twice, the second time with `--compact`, in the
owner's Colab session, on a T4, on Python 3.13.16, which no test of the
project covers.

## Problem / Motivation

The Hugging Face store was written against a stand-in. What it assumes about
the real service had never been tried. `enos relay check-store` exists to try
those assumptions on the real repository, and it is the first thing the
written steps ask a member to run. It was also the first time any part of the
project ran on Colab, so it was the first look at what a Colab runtime really
is.

## What Changed

| File | Change |
| --- | --- |
| `docs/implementations/2026-12-05-store-check-on-colab.md` | This record |
| `docs/CHECKPOINT_STORE.md` | No longer says that nothing has run against the real repository. Says what has, and what has not |
| `docs/TRACEABILITY.md` | FR-RLY-13 and NFR-03 say what has now run on the real repository and on Colab. Their status is unchanged |
| `docs/SRS.md` | OI-2 says the check ran and what is still to be measured. A statement of where things stand, not a requirement. The owner accepted the sentence on 5 December 2026 |
| `tools/colab_install.py` | Its docstring no longer says it has never run on Colab. No statement changed |
| `CLAUDE.md` | Where the work stands, and the questions for the owner, after the check |

No code under `src/`, test, config or notebook was changed. No traceability status was
changed: a store check moves no requirement from "tested on a CPU" to
anything else.

## Implementation Approach

### Who did what

- **The owner** created the private repository
  `cassandra-collective/enos-checkpoints`, made a token, stored it as a Colab
  secret, and signed in to Google and to Colab.
- **An AI session** drove the browser pane on the owner's laptop: it opened
  the notebook, set the settings, pressed run and read the output. It never
  saw, typed, copied or stored the token. The notebook copies the secret into
  the session's environment and prints nothing, and that is what happened.

So the check ran with the owner's token in the owner's Colab session. An AI
session still has no token and no Colab access of its own.

### How it was run

1. `notebooks/relay_acceptance.ipynb` was opened in Colab straight from
   GitHub, at `main`.
2. In the settings cell, in Colab only and not saved: `PART = "check"`,
   `ACCOUNT_LABEL = "member-a"`, `BURN_RATE = 0.01`,
   `REVISION = "045ba790c7e3cb4f329e3647729293c49b1d278f"`. `STORE` was left
   at `hf:cassandra-collective/enos-checkpoints`.
3. The settings cell, the install cell, the token cell and the check cell
   were run in that order. The check cell is
   `enos relay check-store --size-mb 256`.
4. After the owner had read the first report and said yes to the squash,
   ` --compact` was added to that command, in Colab only and not saved,
   and the cell was run again.

The label and the burn rate are placeholders. The check part uses neither,
but the settings cell refuses to run without them.

### What the Colab runtime was

| | What Colab gave | What the project asks for |
| --- | --- | --- |
| Python | 3.13.16 | 3.12 only (OI-10) |
| PyTorch | 2.14.1+cu130 | 2.10.0, pinned (OI-10) |
| `huggingface_hub` | 1.33.0 | 2.5.0, locked |
| GPU | Tesla T4 | Mostly L4; L4 and A100 for the mixed relay |

- **Python.** The install was not refused. `pyproject.toml` says
  `requires-python = ">=3.12,<3.13"`, but uv ignores an upper bound on the
  Python version when it installs with `uv pip install` (its documentation
  says so under "Requires-Python upper bounds"). So the install script gives
  no protection against a newer interpreter, and everything after it ran on a
  Python that the tests and CI have never run.
- **PyTorch.** `tools/colab_install.py` saw the difference and installed the
  pin. It reported `torch 2.10.0+cu128` and `GPU Tesla T4`. Preparing PyTorch
  and its CUDA libraries took 1 minute 17 seconds; the whole install cell
  took about two minutes. That is paid at the start of every session.
- **Other libraries.** Eleven locked dependencies replaced the runtime's own
  versions, among them `huggingface_hub`, `numpy` and `requests`.
- **GPU.** The owner's Colab account offers a CPU or a T4. A100, L4 and the
  others are shown as premium and cannot be chosen. The notebook is marked
  for a GPU, so the check ran on a T4 runtime. It does not use the GPU.
  The `accept` config refuses a T4, because it is bf16 only.
- **Compute units.** Colab's Resources panel says the account is not
  subscribed and has zero compute units, and that the runtime "may last up
  to 3 hours 10 minutes". It shows no usage rate. So there is no burn rate
  to enter on this account, and the project requires one greater than zero
  on a GPU.
- **Runtime versions.** The same dialog offers "Latest", which was used,
  and 2026.10, 2026.07, 2026.04 and 2026.01. It does not say which Python
  each has, and that was not looked up.

### What went wrong on the way

- **The secret's name.** The token cell failed with `SecretNotFoundError`.
  The secret had been saved under the repository's name, not `HF_TOKEN`.
  Colab does not let an existing secret be renamed, so a second secret named
  `HF_TOKEN` was added and the owner pasted the value into it.
- **A lost runtime.** While the session waited for the owner, Colab showed
  "Reconnect"; its status bar read 12:36 AM before and 9:59 AM after. The
  runtime that came back had nothing installed and no settings, so the
  settings and install cells were run again. It is recorded because it
  cost a second install.
- **A warning.** Before the first cell, Colab warns that the notebook was not
  written by Google and asks whether to run it anyway.
- **A commit nobody planned.** While the owner was in Colab, a commit
  "Created using Colab" (`045ba79`) appeared on `main`. It changes the
  notebook's layout metadata only: no source line, no output, no token, no
  email address. The check was run at that commit.

## Mathematical / Statistical Details

The guide gives the time to upload a checkpoint as its size over the upload
speed. With the measured 2,996 MB checkpoint of the G1-sized model:

```
upload:   2,996 MB / 53.2 MB per second = 56 seconds
download: 2,996 MB / 29.6 MB per second = 101 seconds
```

The second run measured 50.4 MB per second up and 80.3 down, which gives 59
and 37 seconds. So upload agreed within a tenth and download differed by
almost three times.

All four are extrapolations from one 256 MB file, sent twice. They are not
measurements of a checkpoint. A checkpoint is one commit of four files, two
of them larger than a gibibyte; the largest file the check stored in a commit
of several was 64 MB.

## Design Decisions

Made during the run:

- To run the check at all: **the owner**, who asked to do the next steps
  together on their own computer.
- The placeholder label `member-a` and burn rate 0.01, so the settings cell
  would run: the engineer. Neither reaches the check.
- "Run anyway" on Colab's warning about a notebook not written by Google:
  the engineer. It is the project's own notebook.
- To go on after the install was not refused on Python 3.13: the engineer.
  The check tries the store and the client library, not the trainer. The
  cost is that the result holds for Python 3.13, not for the tested 3.12.
- A second secret named `HF_TOKEN`, instead of the rename **the owner** had
  approved: the engineer, once the rename proved impossible. The owner
  pasted the value. The old secret still holds a copy of the token.

The first report raised these for the owner. **The owner answered the first
four on 5 December 2026**, in two rounds of questions; the answers follow
each.

1. **Python 3.13 on Colab.** The recorded decision is 3.12 only. Training on
   Colab as it is today would run on an interpreter no test covers.
   *The owner: 3.12 only stands. On Colab the project brings its own: uv
   creates a Python 3.12 environment from `uv.lock` in the session. The
   alternatives were to allow 3.13 as well, or to choose an older Colab
   runtime version. The environment goes in `.venv` inside the checkout and
   the install cell puts it first on PATH. `enos` itself refuses any other
   Python, for every command, with no override. Not built yet.*
2. **`relay.hub_conditional_write_atomic`.** Every line passed, which the
   guide calls necessary. Whether it is enough is the owner's decision. The
   command's own last line says the setting "may now be set to true"; the
   guide is the more careful of the two.
   *The owner: keep it false. It costs 15 seconds a turn. To be looked at
   again after the acceptance test on the real store.*
3. **The squash.** `check-store --compact` cannot be undone and is
   repository-wide, so it needed the owner's word.
   *The owner: run it now, while the repository holds nothing. See "The
   second run" below.*
4. **The GPU.** The owner's account has no L4. The `accept` config, the
   acceptance test and the mixed relay are written for L4 and A100 in bf16.
   *The owner: the G0 benchmark on the T4 comes next, once Colab runs
   Python 3.12. Who has an L4 is still open.* The `bench` config allows
   mixed precision, so a T4 computes in fp16 with loss scaling. That path
   has never run. *The owner, on the burn rate: the T4 run is a trial
   only, with a placeholder rate, and its line is not committed to the
   benchmark log.*
5. **The notebook.** Two changes to propose: the check part should not need
   a label and a burn rate, and the upload progress bars bury the report
   under several hundred lines. Not yet put to the owner.

## Verification

Run on 5 December 2026 in a Colab notebook, T4 runtime, Python 3.13.16,
`torch 2.10.0+cu128`, `cassandra-enos 0.1.0` at commit `045ba79`. No model
was built. The cell took 40 seconds. The whole of its output apart from the
progress bars:

```
PASS  the repository is private
PASS  a small object is written, and read straight afterwards
PASS  a read with the wrong checksum is refused
PASS  an object is listed under its prefix
PASS  a conditional write creates an object only once
PASS  a conditional write that names a stale version is refused
PASS  of two writers at the same moment exactly one wins (5 rounds)
PASS  a small file (4,096 bytes) is stored from disk and verified
PASS  a large file (256 MB) is stored from disk and verified
INFO  upload speed: 4.8 seconds, 53.2 MB per second
INFO  download speed: 8.7 seconds, 29.6 MB per second
PASS  three files (64.0 MB) are stored in one step and verified
PASS  several objects are removed in one step
PASS  objects are deleted, and the scratch folder is left empty
INFO  the store holds: 0.30 GiB, old versions included
Every check passed. Paste this report to the team.
If this was the team's repository, relay.hub_conditional_write_atomic may now be set to true, in one commit.
```

The output was read in full for anything between the progress bars: there
was no warning, no retry and no message about quotas or too many requests.

What the lines show, by the assumptions listed in
[the guide](../CHECKPOINT_STORE.md):

- **5 and 6 held:** the Hub reported a SHA-256 for the large file and a blob
  id for the small one, and a read straight after a write saw it.
- **1 and 2:** in five rounds of two writers exactly one won each time. A
  failure would have been proof that the service does not enforce the parent
  commit. This pass is evidence, not proof, because the report cannot tell a
  round the service refused from a round the store's own first check
  refused.
- **Several files in one commit, and several removals in one commit,** work
  on the real service with files of 4 KB and 64 MB.
- **The token** can write to and delete from the repository, and the
  repository is private.
- **0.30 GiB was held** after this run by a repository with nothing in it:
  the check's deleted files, which count until a squash frees them.

### The second run, with the squash

Same session, about twenty minutes later. The lines above passed again.
The lines that differ or are new:

```
INFO  upload speed: 5.1 seconds, 50.4 MB per second
INFO  download speed: 3.2 seconds, 80.3 MB per second
INFO  the store holds: 0.60 GiB, old versions included
PASS  the history is squashed and every object is kept
INFO  after the squash the store holds: 0.60 GiB, old versions included
```

- **The owner's token may squash** (assumption 8, for this one token). What
  was seen is that the Hub accepted the call and the listing was the same
  afterwards. The repository's history was not looked at.
- **"Every object is kept" shows little here.** The check compares the
  listing before and after, and its own scratch folder was already empty.
  The repository held no checkpoint, baton or run log. That a squash keeps
  those (assumption 7) is still unshown.
- **Nothing was freed yet.** Each run leaves about 0.30 GiB of deleted
  files, so 0.60 GiB after two. The figure was the same straight after the
  squash. Hugging Face says it can take up to 36 hours to fall, so this is
  not a failure, and not yet an answer either.

**Not verified:**

- That a squash keeps a checkpoint, that another member's token may
  squash, and whether and how soon the quota follows. The figure should be
  read again from 7 December 2026 on.
- A commit the size of a checkpoint.
- The Hub's limit on commits. The check makes about twenty commits in 40
  seconds, counted from `relay/storecheck.py` and not from the Hub's
  history, and met no limit; a turn in the acceptance test makes about 60
  an hour for hours.
- Assumptions 3 and 4, which no command tries.
- The other three members' tokens and access.
- Anything on Python 3.12, which is what the project is tested on.
- Anything that trains: the trainer, bf16 or fp16, memory, tokens per second,
  on any GPU. The G0 notebook has still not been run by anyone.
- The rehearsal and the acceptance test. Neither has been started.

## Related Docs

- [The checkpoint store](../CHECKPOINT_STORE.md): what each line means, and
  the assumptions by number.
- [Relay piece 5](2026-12-02-relay-hugging-face-store.md) and
  [one commit per checkpoint](2026-12-02-relay-one-commit-per-checkpoint.md):
  the store that was checked.
- [The acceptance test's written steps](../RELAY_ACCEPTANCE.md): the check is
  their first part.
- [SRS](../SRS.md): OI-2 and OI-10, FR-RLY-13, NFR-06, NFR-07.
