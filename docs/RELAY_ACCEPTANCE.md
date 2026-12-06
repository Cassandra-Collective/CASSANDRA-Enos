# Running the relay acceptance test

The relay acceptance test shows that a run resumed across sessions ends where
an uninterrupted run would (FR-RLY-16). No gate run may start until it has
passed for the code in use, and the software enforces that with no override
(FR-RLY-18). It also shows whether a run trained with `torch.compile` ends
where a plain one does: a gate run may use `torch.compile` only if it did.

**Do not start the test as it is written here.** A first try at the
rehearsal, on 6 December 2026, was lost before its relay, and its seven
uninterrupted runs showed the same seed twice ending further apart than
the five seeds: step 9 of the rehearsal below says to stop there. What the
test compares is with the owner. See
[the record of that try](implementations/2026-12-06-relay-rehearsal-first-try.md),
which also lists the estimates on this page that it shows to be stale.

**The test itself has not been run on Colab.** The same procedure runs in CI
on a CPU with a tiny model, where the relayed run is bit-identical to the
uninterrupted one. That says the software is right where exactness is
possible. It says nothing about a GPU, bf16, a real store or `torch.compile`.
This test is how the team finds that out. What has run on Colab is the shape
probe, on 5 December 2026, on an L4: this model shape trained 50 steps there,
and its checkpoint, reloaded in a new process, gave the same loss bit for bit
while the next trained step differed by 6.5e-5. So on a GPU the test compares
runs that are close, not equal.

Since 5 December 2026 the test needs one card type only. A relay across two
card types is no longer required: Colab gave no A100, and a run is expected
to stay on one card type (FR-RLY-17).

## What the test is

Nine runs of one small config, `accept`: the gate G1 model shape trained on
the synthetic corpus in the repository. Nothing is downloaded. All on one
card type, the L4.

| Run | Seed | How | `torch.compile` |
| --- | --- | --- | --- |
| `accept-seed0` to `accept-seed4` | 0 to 4 | Uninterrupted | No |
| `accept-repeat` | 0 | Uninterrupted, a second time | No |
| `accept-compiled` | 0 | Uninterrupted | Yes |
| `accept-relay` | 0 | Four segments, each in a session of its own | No |
| `accept-compiled-relay` | 0 | Four segments, each in a session of its own | Yes, in every segment |

A tenth run is optional: `accept-mixed`, seed 0, four segments on two card
types in turn. It is the check for the day a run is to move to another card
type, and is not part of the test otherwise.

The first part of each name is the notebook's `TEST` setting, `accept` unless
the team chose another. Every member uses the same one.

The comparison, on each run's final validation loss:

- **Tolerance**: the highest loss among the five seeds minus the lowest.
- **The relay passes** if its loss differs from `accept-seed0`'s by no more
  than the tolerance.
- **The compiled run and the compiled relay** are judged the same way, each
  against the plain `accept-seed0`.
- **The repeat** is reported and not judged. It shows how much two runs of
  one seed differ on a GPU.
- **The mixed relay,** if it was run, is judged like the relay.

The acceptance record has two verdicts:

- **Gate runs may start** if the relay passed and every run trained on a GPU.
  A mixed relay that was run and failed fails the record too.
- **Gate runs may use `torch.compile`** if, besides that, the compiled run and
  the compiled relay both passed. The software asks for this at every
  compiled segment of a gate run, not only at the first.

The comparison refuses runs that are not what they are given as: a seed run,
the relay or the repeat with a compiled segment, or a compiled run with a
plain one. The tolerance must be measured on plain runs.

## Before you start

- [ ] **The team's checkpoint store exists**, every member can write to it,
      and `PART = "check"` has passed on it. See
      [CHECKPOINT_STORE.md](CHECKPOINT_STORE.md).
- [ ] **The card you chose is the card you got.** Colab connects an L4 when
      the chosen card is not available, and another card would change the
      test. Set `EXPECT_GPU = "L4"` in the notebook: its first cell stops at
      once if the runtime has another card.
- [ ] **The store has room.** A checkpoint of this model is 2.79 GiB (measured
      on a CPU, and again on an L4 on 5 December 2026). With nine runs the
      test uploads about 23 of them, 63 GiB, and keeps two per run, 50 GiB,
      at the end (estimates). The free plan gives 100 GB, and deleted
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
about two hours of one L4 (plan; at the 2.73 units an hour Colab showed for
an L4 on 5 December 2026, about 5.5 units) and answers what nobody knows yet.

1. Open `notebooks/relay_acceptance.ipynb` in Colab on an **L4**.
2. Set `EXPECT_GPU = "L4"`, `ACCOUNT_LABEL`, `BURN_RATE`, `REVISION` (the
   full commit hash), `TEST = "rehearsal"` and
   `STORE = "/content/enos-store"`. Leave `MIXED = False`.
3. In a new cell, run `!df -h /content`. The rehearsal writes about 50 GiB
   (estimate). If less is free, stop here and tell the team. An L4 runtime
   had 113 GB free on 5 December 2026.
4. Run the first three code cells. Write down what the install prints:
   - the **Python and PyTorch versions** of the environment the install
     built. They must be 3.12 and 2.10.0;
   - the **GPU** as the software names it. It must say `L4`;
   - whether `git status --porcelain` printed anything. It must print nothing.
5. Set `PART = "seeds"` and run the first three cells and the seeds cell.
   **Do not interrupt it.** It is seven runs: the last is seed 0 with
   `torch.compile`. From the first run's log lines, write down:
   - **tokens per second**, and the minutes one run took;
   - **GPU memory**. If the run stops for lack of memory, the config's batch
     size must come down before the test;
   - for the last run, **whether it compiled at all**, how long its first
     step took, and its tokens per second. If it fails, the rest of the
     rehearsal still stands: set `COMPILED = False` for the compare part
     and tell the team.
6. Set `PART = "relay"` and run the relay cell until the last status says the
   run is complete: four times, or five with the stop test below.
   - During one segment, press the **stop button once** and wait. Note
     whether the cell ends with `the baton is free`. This is the place to
     try it: a relay may have more than four segments, an uninterrupted run
     may not have more than one.
   - If the cell ended without that line, run
     `!enos relay release --run rehearsal-relay --account LABEL`, and tell
     the team: the stop button does not stop a segment cleanly on Colab.
7. Set `PART = "compiled"` and run the compiled cell the same way, until its
   last status says the run is complete. Every segment compiles again.
8. Set `PART = "compare"` and run the compare cell. The line for
   `rehearsal-mixed` reports that the run does not exist; that is expected.
9. Read what it prints:
   - the **tolerance** and the **relay's difference**;
   - the **compiled run's** and the **compiled relay's** differences, and
     whether the record lets gate runs train with `torch.compile`;
   - the **repeat's difference**. If the same seed twice differs by more than
     the five seeds do, the command prints a warning. The comparison then
     cannot tell a broken relay from ordinary noise. Stop and tell the team
     before running the real test: its design has to change first.
10. Check the disk: `!du -sh /content/enos-store` shows what nine runs take.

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

Set `STORE` to the team's store, `REVISION` to the agreed commit hash and
`EXPECT_GPU = "L4"`. Run the first three code cells, then only the cell of
the part. Since 5 December 2026 one account runs every session, so "in turn"
below means one session after another, each a new runtime.

| Step | `PART` | GPU | What |
| --- | --- | --- | --- |
| 0 | `check` | Any | Tries the store; a few minutes. Paste the report |
| 1 | `seeds` | L4 | Seven runs in one session, about 70 minutes (plan) |
| 2 | `relay` | L4 | Four sessions in turn, one segment each |
| 3 | `compiled` | L4 | Four sessions in turn, one segment each, with `torch.compile` |
| 4 | `compare` | L4 | Nine evaluations and the comparison |

The optional `mixed` part, four segments on two card types in turn, comes
before step 4 if it is run at all. Set `MIXED = True` for step 4 then.

- Do step 1 first and alone. Steps 2 and 3 are different runs.
- Within step 2 and step 3 the order is strict. The software enforces it:
  a session that starts while another holds the baton is refused.
- **A relay is finished when its status says the run is complete**, not after
  four commands. If a segment stopped early, one more turn finishes it.
- If a session dies during a **relay** segment, the member frees their own
  baton with `!enos relay release --run accept-relay --account LABEL` and
  runs the cell again. A relay may have more than four segments.
- If a session dies during one of the **seven uninterrupted runs**, that run
  can no longer be used: continued, it would be a relay, and the comparison
  refuses it. Nothing deletes a run from the store. Start the test again
  under a new name: set `TEST = "accept2"` and train every run again. The
  uninterrupted runs are the first step for that reason: do them first, and
  start the relays only when all seven are complete.
- Every segment of the compiled relay must be started with `torch.compile`,
  which the `compiled` cell does. A segment started from another cell would
  be plain, and the comparison then refuses the run.
- Step 4 must be done in one session on one GPU type, so that all the losses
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
| `relay ... within`, and "lets gate runs start" | The test passed for this commit. Gate runs may start on it, and on later commits that change nothing under `src/`, in `uv.lock`, or in the parts of `pyproject.toml` that decide what is installed and built |
| `compiled ... within` and `comp relay ... within`, and "lets them train with torch.compile too" | Gate runs may also use `--compile`, on the same commits |
| "does NOT let them train with torch.compile" | Gate runs start, plain. A compiled run was outside the tolerance or was not made. Tell the team which: a compiled run that is outside is a finding, not a formality |
| `OUTSIDE` for the relay, or for a mixed relay that was run | The test failed. No gate run starts. The relay is fixed first (FR-RLY-18) |
| `WARNING the same seed run twice differs by more than the five seeds do` | The comparison is not informative. Tell the team whatever the relay's result |
| "does NOT let a gate run start" with reasons | A run trained on a CPU, or a relay is outside the tolerance |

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
- That a run can move between card types. Only the optional mixed relay
  shows that, and before a run is moved it has to be run (FR-RLY-17).
- That `torch.compile` is safe for a model of another shape. The compiled
  runs are of the G1 shape.
- That a flagship checkpoint, several times larger, uploads in time.
- That the store's conditional write holds when two members claim at the same
  second. Nobody is asked to try that here.
- That the model learns anything. The corpus is about 97,000 tokens and the
  model sees it about a hundred times. Its loss means nothing about language.
- That a longer run relays as well. This one is about ten minutes.
