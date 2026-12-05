# Taking a relay turn

One training run is too long for one Colab session and too costly for one
account. It is trained as a chain of segments, each by one member in one
session. Checkpoints in the team's store carry the run from one segment to the
next, and a baton says who may train right now.

**Nothing in this guide has been run on Colab.** The software was built and
tested on a CPU with a tiny model, with a folder as the store and with a
stand-in for the team's store. The first turn on a GPU is yours. Before the
first turn of all, one member tries the store: see
[CHECKPOINT_STORE.md](CHECKPOINT_STORE.md). If a step fails, the
message and the cell it came from are what to report.

## What you do

1. Agree with the team which run you are continuing: its config and seed.
2. Open `notebooks/relay_turn.ipynb` in Colab. From GitHub, use
   *File → Open notebook → GitHub* and paste the repository address.
3. *Runtime → Change runtime type*: pick the GPU the team agreed for the run.
4. In the first code cell, set:
   - `ACCOUNT_LABEL`: a short label for your account, such as `member-a`.
     Never an email address; the command refuses one.
   - `BURN_RATE`: the compute units per hour Colab shows for this runtime,
     under *Resources* in the top-right menu.
   - `HOURS`: the session time you expect to have. Training stops 15 minutes
     before it, to save the last checkpoint and release the baton.
   - `CONFIG` and `SEED`: the run.
   - `STORE`: the team's checkpoint store. It is already filled in.
5. Make sure your Hugging Face token is a secret of this notebook, named
   `HF_TOKEN` (the key icon in the left bar). Never paste it into a cell.
6. *Runtime → Run all*, and leave the tab open.
7. When it ends, read the last cell and tell the next member.

To stop early, press the stop button once and wait. The segment is meant to
save and release the baton. Nobody has confirmed yet that Colab's stop button
does this: if the cell ends without the line `the baton is free`, the baton
is still held by you. Free it with `enos relay release`, below. Pressing stop
twice aborts without saving.

Before you save a copy of the notebook anywhere, clear its outputs: a
committed notebook must carry none.

## What the notebook does

1. Clones the repository and checks out the revision you named.
2. Runs `tools/colab_install.py`. A Colab runtime's own Python is 3.13 and
   the project runs on 3.12 only, so the script has uv build a Python 3.12
   environment in `.venv` inside the checkout, with the pinned PyTorch, and
   prints that environment's Python and PyTorch versions and the GPU. The
   cell then puts the environment first on PATH, so `enos` runs from it.
   `enos` refuses to run on any other Python.
3. Prints the state of the checkout. It prints nothing when the checkout is
   clean; training refuses uncommitted code.
4. Shows who holds the baton.
5. Runs one command, `enos train`, which does the whole turn:
   - checks the config, the data, the GPU's precision mode, the memory
     estimate, and that the code and PyTorch version fit the run;
   - claims the baton;
   - fetches and verifies the newest checkpoint;
   - trains, writing a checkpoint and a heartbeat every few minutes;
   - writes the last checkpoint and releases the baton.
6. Shows the baton and the run log again.

After it has released the baton, the command squashes the store's history,
so that deleted checkpoints stop counting against the storage quota. It says
how much the store held. This cannot be undone and loses no file.

A refusal at the first step changes nothing in the store.

## While it trains

Every few steps a line shows the step, the loss, the learning-rate
multiplier, tokens per second, GPU memory, the time to the next checkpoint
and the time left in your budget. A line `checkpoint at step N is in the
store` follows each save.

## When something goes wrong

| What you see | What happened | What to do |
| --- | --- | --- |
| `held by member-x ... Training is refused` | Another member holds the baton | Wait for them. Nothing was changed |
| `It is stale: a member may take it over` | The holder's session has sent no heartbeat for three checkpoint intervals | Ask the holder. If their session is dead, set `TAKEOVER = True` and run again |
| Your own session died | The baton is still held under your label | Set `TAKEOVER = True` and run again. You do not have to wait |
| `this session was taken over and has stopped` | Another session took your baton while yours was silent | Stop. Your unsaved steps are lost; the run continues from the last checkpoint |
| `Refusing to train` with a commit, config, seed or PyTorch named | Your checkout or runtime does not fit the run | Read the message. Usually: check out the run's revision |
| `stopped on a non-finite loss` | The previous segment's loss was not a number | Do not just retry. Tell the team |
| `the checkpoint at step N could not be stored` | The store failed during a save | Training goes on and tries again. Two failures in a row end the segment at the last stored checkpoint |
| `the baton ... could not be released ... still held` | The release failed | Run `!enos relay release --run RUN --account LABEL` |

Three commands look without changing anything, and one frees your baton:

```bash
enos relay status --run g1-seed0
```

```bash
enos relay usage
```

```bash
enos eval val-loss --config g1
```

```bash
enos relay release --run g1-seed0 --account member-a
```

`status` shows the baton and one line per segment. `usage` sums compute
units, hours by GPU type and tokens per run, per gate and per account.
`eval val-loss` measures a run's newest checkpoint and writes a result record;
it can run while someone else trains. `release` frees your own baton after
your session died, without training. `enos relay takeover` does the same for
another member's baton once it is stale.

## Rules the software keeps for you

- Only the baton holder trains. A dead session never hands over by itself.
- A run keeps its config, seed, length and gate. A session with others is
  refused.
- A checkpoint is used only after its checksums match. A damaged one is
  skipped for the one before it, and the run log says so.
- A session that was taken over cannot publish a checkpoint.
- No gate run starts until the relay acceptance test has passed for the code
  in use. See [RELAY_ACCEPTANCE.md](RELAY_ACCEPTANCE.md).

## Known limits

- Nothing here has run on a GPU, on Colab, or against the team's store.
- Until the team has seen `check-store` pass, every claim of the baton waits
  15 seconds and reads it back.
- Whether the stop button stops a segment cleanly in Colab is not known.
- Whether 15 minutes is enough to upload a real checkpoint is not known.
- An account label is not proof of who is typing it.
