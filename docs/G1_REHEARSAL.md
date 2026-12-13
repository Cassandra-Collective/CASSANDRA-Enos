# Running the rehearsal of G1

The rehearsal trains the real G1 model on the real FineWeb data, under the
config `rehearse`, which names no gate. It answers four things before G1
itself may run:

1. Does the model train on a GPU at all, on real data?
2. How fast, and what does validation cost?
3. Does the loss head towards 3.28?
4. Does a run resume in a new session from the store?

**It is not G1.** Its result is never a gate result and no pass line judges
it. G1 trains again from nothing, after the relay acceptance test. See
`docs/implementations/2026-12-13-g1-rehearsal.md`.

**Nothing here has run on a GPU.** The config was tried on a CPU with a batch
of two sequences. Every time and every unit below is an estimate until a
session has run.

## One session

Use `notebooks/relay_turn.ipynb`, from `main`. Never use *Save in GitHub*.

| Setting | Value |
| --- | --- |
| `EXPECT_GPU` | `"L4"` |
| `ACCOUNT_LABEL` | `"owner"` |
| `BURN_RATE` | What the Resources panel shows: 2.73 on an L4 on 13 December 2026 |
| `HOURS` | `1.25` for the first session: about one hour of training |
| `CONFIG` | `"rehearse"` |
| `SEED` | `0` |
| `TAKEOVER` | `False`. `True` only if the session before this one died |
| `REVISION` | `"2296906a3f75481ebef2614f1f82febf1d519a40"`, the same in every session of the rehearsal |

1. *Runtime → Change runtime type*: L4. Connect, and read the Resources
   panel before anything runs: 22.5 GB of GPU memory and the usage rate. If
   Colab connected a T4, do not run: *Runtime → Disconnect and delete
   runtime*, and ask again later.
2. Open the key icon on the left and switch on *Notebook access* for
   `HF_TOKEN`.
3. Fill in the settings cell and *Runtime → Run all*.
4. **End the runtime yourself when it is done.** This notebook does not end
   its own runtime. When the last cell has printed the run's status,
   *Runtime → Disconnect and delete runtime*, then look at *Runtime → Manage
   sessions*: it must say "No active sessions".

The command stops by itself: with `HOURS = 1.25` it trains for an hour,
writes the last checkpoint and frees the baton. A later session with the
same settings continues from that checkpoint.

**Why one commit and not `main`.** A segment is refused when the code that
affects results differs from the code the run's checkpoint was trained on
(FR-RLY-09). `main` will move under `src/` while the rehearsal is still
running, so every session checks out the commit above, which is the one
that added the config.

**When to expect the end.** About 80 minutes after *Run all* with `HOURS =
1.25`: a few minutes of install and fetch, an hour of training, then the
last checkpoint and the release. Write the clock time down when you start.

## Sessions

| Session | Date and hours (UTC) | Card | Steps | Hours by the run | Units | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 13 December 2026, about 21:29 to 22:41 connected | L4 | 0 to 1,645 | 1.02 | 2.79 by the run's count; 3.72 by the balance (81.68 before, 77.96 after) | Stopped on its time budget, last checkpoint in the store, baton free. See the implementation document |

## What to expect, as estimates

From the shape probe's measurement of this model on an L4 at micro-batch 8
(18,619 tokens a second, 13.23 GiB, measured once on 5 December 2026):

| | Estimate |
| --- | --- |
| Steps a minute | about 34 |
| Steps in the first session | Fewer than 2,000 of 20,000. The hour also holds up to four validations and two checkpoints, and training waits for each. A count well under 2,000 is not a fault |
| The first loss printed | about 10.8, the value of a model that knows nothing |
| A validation, every 500 steps | 10,485,760 tokens, forward only. Its time has never been measured: write it down |
| A checkpoint, every 25 minutes and at the end | 2.79 GiB to the store |
| Units for the first session | about 3.5, at 2.73 an hour for about 1.3 hours connected |
| Units for all 20,000 steps | 27 or more. G1 itself costs that again. Going on after the first session is the owner's decision |

The first training shard and the validation shard are fetched from Hugging
Face at the start, 200 MB each.

**Colab keeps only the last 5,000 lines of a cell's output**, and the
upload of a checkpoint printed thousands of progress lines. In session 1
they pushed out every step and validation line before step 1,500. Since
13 December 2026 the notebooks turn those lines off
(`HF_HUB_DISABLE_PROGRESS_BARS`), so from session 2 the report should stay
whole; that has not been seen on Colab yet. The lines are never lost: the
segment's metrics file is in the store, at
`runs/rehearse-seed0/metrics/segment-e<epoch>.jsonl`.

## What to send back

1. The printed output of the train cell: the loss lines, the `val loss`
   lines, and the summary at its end.
2. The balance before and after, and the usage rate shown.
3. How long a validation took, from the gap in the step lines around it.
4. The output of any cell that failed. Leave out any line that shows an
   account name or an email address.

## Reading the result

Written down before anything runs.

| What the session shows | What follows |
| --- | --- |
| The first loss is far from 10.8, or the loss does not fall | A fault in the model or the data path on a GPU. Stop: it is found before another unit is spent |
| The speed is far below 18,600 tokens a second between validations | The data path or the store is slowing the run. The hours of G1 are worked out again |
| Validation takes several minutes each time | It is a large share of a G1 run. Lighter validation is built before G1, not after |
| A second session continues from the first one's last step | The store, the baton and the resume work on a real GPU, for one hand-over. It is not the acceptance test |
| The validation loss after 2,000 steps | One point on a curve. It cannot say whether 20,000 steps reach 3.28; later sessions can |

## What the rehearsal does not show

- That a resumed run equals an uninterrupted one. That is the acceptance
  test's.
- Anything about `torch.compile`: run it plain, as G1 must run today.
- Whether the default optimizer values are good. It shows whether they
  work at all.
