# Running the relay acceptance test

The relay acceptance test shows that a run handed between accounts ends where
an uninterrupted run would (FR-RLY-16, FR-RLY-17). No gate run may start until
it has passed for the code in use, and the software enforces that with no
override (FR-RLY-18).

**Nothing in this guide has been run on Colab.** The same procedure runs in CI
on a CPU with a tiny model, where the relayed run is bit-identical to the
uninterrupted one. That says the software is right where exactness is
possible. It says nothing about a GPU, bf16, a real store, or two GPU types.
This test is how the team finds that out.

## What the test is

Eight runs of one small config, `accept`: the gate G1 model shape trained on
the synthetic corpus in the repository. Nothing is downloaded.

| Run | Seed | How | Who and where |
| --- | --- | --- | --- |
| `accept-seed0` to `accept-seed4` | 0 to 4 | Uninterrupted | One member, L4 |
| `accept-repeat` | 0 | Uninterrupted, a second time | The same member, L4 |
| `accept-relay` | 0 | Four segments | Four members in turn, L4 |
| `accept-mixed` | 0 | Four segments | Four members in turn: L4, A100, L4, A100 |

The first part of each name is the notebook's `TEST` setting, `accept` unless
the team chose another. Every member uses the same one.

The comparison, on each run's final validation loss:

- **Tolerance**: the highest loss among the five seeds minus the lowest.
- **The relay passes** if its loss differs from `accept-seed0`'s by no more
  than the tolerance. The same for the mixed relay.
- **The repeat** is reported and not judged. It shows how much two runs of
  one seed differ on a GPU.

The acceptance record lets gate runs start only if both relays pass, every
run trained on a GPU, and the mixed relay really ran on two GPU types.

## Before you start

- [ ] **The team's checkpoint store exists**, every member can write to it,
      and `PART = "check"` has passed on it. See
      [CHECKPOINT_STORE.md](CHECKPOINT_STORE.md).
- [ ] **At least one member can get an A100.** The mixed relay needs an L4 and
      an A100, and the guard has no override.
- [ ] **The store has room.** A checkpoint of this model is 2.79 GiB (measured
      on a CPU). The test uploads about 20 of them, 56 GiB, and keeps two per
      run, 45 GiB, at the end. The free plan gives 100 GB, and deleted
      checkpoints count until the history is squashed, which each turn does
      when it ends. Do not start the test with other runs in the store, and
      watch the organisation's storage page while it runs.
- [ ] **The rehearsal has been done** and its three numbers are known (below).
- [ ] **The step count is set.** `configs/accept.toml` has `total_steps =
      1200`, which is a guess. See "Set the step count".
- [ ] **One commit is agreed.** Every run of the test must be trained on the
      same commit. Write down its full 40-character hash. The notebook refuses
      a branch name.

## The rehearsal: one account, one session

The rehearsal is not the test and its record lets no gate run start. It costs
one member about two hours of one L4 and answers what nobody knows yet.

1. Open `notebooks/relay_acceptance.ipynb` in Colab on an **L4**.
2. Set `ACCOUNT_LABEL`, `BURN_RATE`, `REVISION` (the full commit hash),
   `TEST = "rehearsal"`, `STORE = "/content/enos-store"` and
   `REHEARSAL = True`.
3. In a new cell, run `!df -h /content`. The rehearsal writes about 40 GiB.
   If less is free, stop here and tell the team.
4. Run the first three code cells. Write down what the install prints:
   - the **Python and PyTorch versions** of the environment the install
     built. They must be 3.12 and 2.10.0;
   - the **GPU** as the software names it. It must say `L4`;
   - whether `git status --porcelain` printed anything. It must print nothing.
5. Set `PART = "seeds"` and run the first three cells and the seeds cell.
   **Do not interrupt it.** From the first run's log lines, write down:
   - **tokens per second**, and the minutes one run took;
   - **GPU memory**. If the run stops for lack of memory, the config's batch
     size must come down before the test.
6. Set `PART = "relay"` and run the relay cell until the last status says the
   run is complete: four times, or five with the stop test below.
   - During one segment, press the **stop button once** and wait. Note
     whether the cell ends with `the baton is free`. This is the place to
     try it: a relay may have more than four segments, an uninterrupted run
     may not have more than one.
   - If the cell ended without that line, run
     `!enos relay release --run rehearsal-relay --account LABEL`, and tell
     the team: the stop button does not stop a segment cleanly on Colab.
7. Set `PART = "compare"` and run the compare cell. The line for
   `rehearsal-mixed` reports no checkpoint; that is expected here.
8. Read what it prints:
   - the **tolerance** and the **relay's difference**;
   - the **repeat's difference**. If the same seed twice differs by more than
     the five seeds do, the command prints a warning. The comparison then
     cannot tell a broken relay from ordinary noise. Stop and tell the team
     before running the real test: its design has to change first.
9. Check the disk: `!du -sh /content/enos-store` shows what seven runs take.

Colab's own disk is lost with the session, so the rehearsal has to finish in
one session, or be started again.

The rehearsal stores its checkpoints in a folder, one object at a time. On
the team's store a checkpoint goes up as one commit, which the rehearsal
does not try. `PART = "check"` does: its line "three files are stored in one
step and verified" takes that path on the real store.

## Set the step count

A run should take about ten minutes on an L4. From the rehearsal:

```
total_steps = tokens per second × 600 / 8192, rounded to a multiple of 4
```

A step trains 8 sequences of 1,024 tokens, which is 8,192 tokens. If the value
differs from 1,200, change three things in **one commit**, before any run of
the real test:

- `total_steps` in `configs/accept.toml`;
- `eval.val_interval` there, to a divisor of the new value;
- `SEGMENT_STEPS` in `notebooks/relay_acceptance.ipynb`, to a quarter of it.

The repository's tests fail if the notebook and the config disagree. That
commit, or a later one, is then the one commit of the test.

## The test

Every member sets `STORE` to the team's store, `REVISION` to the agreed
commit hash, and `REHEARSAL = False`. Each runs the first three code cells,
then only the cell of their part.

| Step | `PART` | Who | GPU | What |
| --- | --- | --- | --- | --- |
| 0 | `check` | One member | Any | Tries the store; a few minutes. Paste the report |
| 1 | `seeds` | Member A | L4 | Six runs, about an hour |
| 2 | `relay` | A, then B, then C, then D | L4 | One segment each |
| 3 | `mixed` | A, then B, then C, then D | L4, A100, L4, A100 | One segment each |
| 4 | `compare` | One member | L4 | Eight evaluations and the comparison |

- Do step 1 first and alone. Steps 2 and 3 are different runs and can
  overlap with each other.
- Within step 2 and step 3 the order is strict. The software enforces it:
  a member who starts while another holds the baton is refused.
- **A relay is finished when its status says the run is complete**, not after
  four commands. If a segment stopped early, one more turn finishes it.
- If a session dies during a **relay** segment, the member frees their own
  baton with `!enos relay release --run accept-relay --account LABEL` and
  runs the cell again. A relay may have more than four segments.
- If a session dies during one of the **six uninterrupted runs**, that run
  can no longer be used: continued, it would be a relay, and the comparison
  refuses it. Nothing deletes a run from the store. Start the test again
  under a new name: every member sets `TEST = "accept2"` and all eight runs
  are trained again. The six uninterrupted runs are the first step for that
  reason: do them first, and start the relays only when all six are complete.
- Step 4 must be done by one member on one GPU type, so that all eight losses
  are measured the same way. The comparison refuses otherwise.

## Commit the record

The compare cell ends by printing the acceptance record, a JSON file.

1. On GitHub, in `registry/relay_acceptance/`, choose *Add file → Create new
   file*.
2. Name it as the cell printed it, for example `20270115-0123456789ab.json`.
3. Paste the JSON exactly as printed.
4. Commit, with a message such as `Record the relay acceptance test`.

The repository's tests read every file in that folder, so a broken paste is
caught. Copy the run logs too if the team wants them in the repository:
`enos relay status --run accept-relay` prints each run's segments.

## Reading the result

| The compare cell says | Meaning |
| --- | --- |
| `relay ... within` and `mixed ... within`, and "lets gate runs start" | The test passed for this commit. Gate runs may start on it, and on later commits that change nothing under `src/`, in `uv.lock`, or in the parts of `pyproject.toml` that decide what is installed and built |
| `OUTSIDE` for either relay | The test failed. No gate run starts. The relay is fixed first (FR-RLY-18) |
| `WARNING the same seed run twice differs by more than the five seeds do` | The comparison is not informative. Tell the team whatever the relay's result |
| "does NOT let a gate run start" with reasons | A part is missing: a run on a CPU, no mixed relay, or the mixed relay on one GPU type |

A pass means: on these GPUs, with this store, a relayed run of this small
config ended within the spread between seeds of an uninterrupted one. It does
not mean any gate is passed.

## A session that dies (NFR-05)

This is a separate demonstration, on a run of its own, so that it cannot
disturb the test. It shows that an unplanned end loses at most one checkpoint
interval, which for `accept` is three minutes.

1. Member A starts a ninth run with `relay_turn.ipynb`: `CONFIG = "accept"`,
   `SEED = 7`. Wait for the second `checkpoint at step N is in the store`.
2. *Runtime → Disconnect and delete runtime*. Note the last step the log
   showed.
3. Member A opens a new session, sets `TAKEOVER = True`, and runs all.
4. The log must say `resumed from the checkpoint at step N`, with N no more
   than three minutes of training behind the step noted. `enos relay status`
   must show a line for the dead session marked `session_lost` and the new
   segment marked as a takeover.

## What the test does not show

- Anything about a T4, or fp16. The config refuses a GPU without native bf16.
- That a flagship checkpoint, several times larger, uploads in time.
- That the store's conditional write holds when two members claim at the same
  second. Nobody is asked to try that here.
- That the model learns anything. The corpus is about 97,000 tokens and the
  model sees it about a hundred times. Its loss means nothing about language.
- That a longer run relays as well. This one is about ten minutes.
