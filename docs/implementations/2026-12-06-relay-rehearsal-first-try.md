# The rehearsal of the relay acceptance test, first try

6 December 2026 · FR-RLY-16, FR-RLY-18, NFR-01, NFR-02, NFR-12 · code commit
`e5ed1e1114c8c6aefa4c901018ade2bc9daa6907`, no code changed

**The rehearsal is not the test, and this record does not say that the relay
acceptance test is passed, that any gate is passed, or that performance is
known.** The rehearsal was also not finished: its seven uninterrupted runs
ran, and the session was lost before the relay, the compiled relay and the
comparison. No acceptance record was written, and none could be.

Every measured figure below was measured once, on an NVIDIA L4 in native
bf16, with PyTorch 2.10.0+cu128, between 21:45 and 23:08 UTC on 5 December
2026, in the owner's Colab session, unless a line says otherwise. That was
after midnight on 6 December where the owner is; every time here is UTC.
*Estimate* marks arithmetic on measured figures.

## Problem / Motivation

The run sheet, `docs/RELAY_ACCEPTANCE.md`, puts a rehearsal before the real
test: one account, one session, Colab's own disk as the store. It is there to
find out what nobody had measured: how long a run takes, what memory it
needs, whether a compiled run compiles, whether the stop button stops a
segment cleanly, and whether the same seed twice differs by less than five
seeds do. The owner asked for it on 6 December 2026.

It found one thing that blocks the real test, and it cost more than it
should have.

## What Changed

| File | Change |
| --- | --- |
| `docs/implementations/2026-12-06-relay-rehearsal-first-try.md` | This record |
| `CLAUDE.md` | Where the work stands, the questions the rehearsal opens, and a rule for paid sessions |
| `docs/TRACEABILITY.md` | FR-RLY-16 and NFR-01: what the rehearsal showed. No status changed |
| `docs/RELAY_ACCEPTANCE.md` | One dated line at the top that points here. No step and no estimate changed |

No code, no config, no notebook and no requirement changed. The run sheet's
estimates that the rehearsal shows to be stale are listed under "Findings",
and are left as they are until the owner has decided what the test becomes;
the run sheet gained only a line that says so.

## Implementation Approach

**Who did what.** The owner's session and account. An AI session drove
`notebooks/relay_acceptance.ipynb` in the app's browser, loaded from `main`,
and the owner clicked Colab's "Run anyway". The settings: `EXPECT_GPU =
"L4"`, `TEST = "rehearsal"`, `ACCOUNT_LABEL = "owner"`, `BURN_RATE = 2.73`,
`HOURS = 1.0`, `STORE = "/content/enos-store"`, `MIXED = False`, `COMPILED =
True`, and the commit above as `REVISION`.

**What ran.**

| Step of the run sheet | What happened |
| --- | --- |
| 1, the L4 | Asked for at 21:40 from a freshly loaded notebook; connected in about a minute and a half. The panel showed 22.5 GB of GPU memory and about 2.73 units an hour |
| 2, the settings | The card check printed "This runtime's GPU: NVIDIA L4" |
| 3, the disk | `df -h /content`: 113G in all, 7.0G used after the install, 106G free |
| 4, the install | Python 3.12.3 from `/usr/bin/python3.12`, PyTorch 2.10.0+cu128, "GPU NVIDIA L4", and `git status --porcelain` printed nothing. Under a minute and a half |
| 5, `seeds` | All seven runs completed, 21:45:29 to about 23:08. Not interrupted |
| 6 to 10, `relay`, `compiled`, `compare`, the disk | **Did not run** |

**How the session was lost.** The AI session stopped while the seeds cell
was running, with the L4 connected and nobody set to end it. The cell
finished at about 23:08. Colab disconnected the runtime some time later, "due
to inactivity or reaching its maximum duration" by its own dialog; the hour
was not observed. Colab's disk went with the runtime, and the seven runs'
checkpoints with it. What is left is the printed output of the seeds cell,
266 lines, read from the page.

## Findings

### 1. The same seed, run twice, differed by more than the five seeds do

Validation loss as the trainer printed it, at the four points where the
config validates.

| Run | Step 300 | Step 600 | Step 900 | Step 1,200 (final) |
| --- | --- | --- | --- | --- |
| seed 0 | 2.7997 | 3.6997 | 4.6432 | 5.2565 |
| seed 1 | 2.8614 | 3.8980 | 4.7129 | 5.2196 |
| seed 2 | 2.7346 | 3.7794 | 4.7472 | 5.2012 |
| seed 3 | 2.8513 | 3.8357 | 4.7396 | 5.2258 |
| seed 4 | 2.8136 | 3.8034 | 4.7201 | 5.2458 |
| seed 0 again (the repeat) | 2.7718 | 3.7281 | 4.6431 | 5.1300 |
| seed 0 with `torch.compile` | 2.7841 | 3.6475 | 4.7087 | 5.1116 |
| **Range of the five seeds** | 0.1268 | 0.1983 | 0.1040 | **0.0553** |
| Repeat minus seed 0 | -0.0279 | +0.0284 | -0.0001 | **-0.1265** |
| Compiled minus seed 0 | -0.0156 | -0.0522 | +0.0655 | **-0.1449** |

- **The tolerance would have been 0.0553,** the range of the five seeds'
  final losses. **The repeat is 0.1265 from seed 0,** 2.3 times the
  tolerance, and below all five seeds.
- **The compiled run is 0.1449 from seed 0,** outside the tolerance. It is
  0.0184 from the repeat.
- Seed 0 and its repeat already differ at step 50: a training loss of 1.3622
  against 1.3594. A run on this GPU does not repeat.
- At steps 300, 600 and 900 the repeat is within 0.03 of seed 0, and the
  five seeds are 0.10 to 0.20 apart. Only at the final step are the five
  seeds close together and the repeat far away.
- The validation loss rises all the way, from about 2.8 to about 5.2, while
  the training loss falls to 0.0015. The config's own comment says the model
  sees the corpus about a hundred times. The final validation loss is that of
  a model that has learnt its 97,000 training tokens by heart.

**What that means for the test.** The comparison judges the relay, the
compiled run and the compiled relay by their distance from seed 0, against
that tolerance. On these numbers a run made by the same command, on the same
seed, the same commit and the same card, was 2.3 tolerances away. The cause
was not isolated here. G0's first contact on an L4 points one way: a
reloaded model gave the identical loss on the same batch, and the first
trained step after it did not. The run sheet's step 9 says
what to do: "Stop and tell the team before running the real test: its design
has to change first."

**What it does not show.**

- These are the losses printed during training. `enos eval` and `enos relay
  accept` never ran. By reading the code, `enos eval` loads the final
  checkpoint into the same trainer and calls the same `validate`, on the same
  10,240 validation tokens in the same precision, so the comparison would
  have worked from these figures or ones very close to them; that was not
  seen.
- It is one repeat. Whether the next one would be 0.01 or 0.2 from seed 0 is
  not known.
- Nothing here is about the relay. No resumed run was made.
- That the repeat and the compiled run are the two lowest of the seven is
  noted and not explained.

### 2. Time, speed and memory of a run

| | Plain, six runs | With `torch.compile`, one run |
| --- | --- | --- |
| Tokens a second between checkpoints | 15,838 to 16,400, mean 16,064 | 25,039 to 25,995, mean 25,548 |
| Tokens a second over the segment, by the run log | 13,533 to 13,621 | 19,492 |
| Hours from claim to release, by the run log | 0.20 each | 0.14 |
| Compute units, by the run log at 2.73 an hour | 0.55 or 0.56 each | 0.39 |
| Peak memory allocated (`torch.cuda.max_memory_allocated`) | 12.18 GiB | 7.75 GiB |
| Checkpoints written | 3: near steps 590 and 1,178, and at 1,200 | 2: at steps 798 and 1,200 |

- **A plain run takes a little over twelve minutes, not ten.** The six plain
  runs took from 21:45:29 to about 22:59, the start of each process
  included.
- **A checkpoint costs about 37 seconds** (estimate): the fifty steps around
  each save ran at about 6,500 tokens a second in place of 16,000. The store
  was a folder on Colab's disk. The first contact of G0 measured 37.7
  seconds for the same model.
- **The compiled run compiled,** and trained at 1.59 times the plain speed
  between checkpoints, with 64% of the memory. Its first fifty steps took
  about 44 seconds longer than fifty later ones (estimate). PyTorch printed
  one warning: "Not enough SMs to use max_autotune_gemm mode".
- **The step count.** The run sheet's formula, tokens a second × 600 ÷
  8,192, gives 1,176 from the speed between checkpoints and 996 from the
  speed over the segment (estimates). It does not say which speed it means.
  1,200 was not changed: setting it is a member's, once, before the test.

### 3. What the rehearsal shows to be stale

Left as they are until the test's design is settled.

- `configs/accept.toml` and the run sheet assume a run writes one checkpoint
  while it trains and one at its end. A plain run wrote three, because it
  lasts more than ten minutes and the interval is five. The real test would
  then upload about 28 checkpoints, 78 GiB, and not the 23 and 63 GiB of the
  run sheet or the 56 GiB of the config's comment (estimates: six plain runs
  of three, a compiled run of two, and four each for the two relays, at
  2.79 GiB). What the store holds at the end, two for each of nine runs, is
  unchanged at about 50 GiB.
- The run sheet says "about ten minutes" a run and "about 70 minutes" for
  the seeds part. The seeds part took about 83 minutes.
- The run sheet's cost for the rehearsal, about two hours and 5.5 units, did
  not allow for a session that is not ended.

### 4. Units

| Reading (UTC) | Balance | Note |
| --- | --- | --- |
| 21:40, 5 December, before the L4 | 90.99 | |
| 21:45, the seeds cell started | 90.91 | |
| About 04:00, 6 December, the runtime long gone | 84.31 | "0 active sessions" |

The session cost 6.68 units. About 3.9 of them cover the 85 minutes from
connecting to the end of the seeds cell, at 2.73 an hour (estimate). **About
2.8 units, an hour of an idle L4, were lost** because the session was left
connected with nothing to end it (estimate; the hour Colab disconnected it
was not observed). The balance is 84.31.

## Mathematical / Statistical Details

**The tolerance** (NFR-01, NFR-02, as decided on 2 December 2026) is the
highest final validation loss of the five uninterrupted runs, seeds 0 to 4,
minus the lowest. A run is within it when the absolute difference between
its final validation loss and seed 0's is at most the tolerance. Here:
5.2565 − 5.2012 = 0.0553; |5.1300 − 5.2565| = 0.1265; |5.1116 − 5.2565| =
0.1449.

**How often an honest run fails that rule.** Suppose a sixth run differs
from the five only by the same kind of noise, so that all six are draws
from one distribution. Then:

- it falls outside the range of the five with probability 2/6, one in
  three, whatever the distribution;
- it is further from one named run of the five than the five's whole range
  about 13% of the time, if the noise is normal (estimate: a simulation of
  400,000 draws on a laptop; the figure depends on the distribution).

So the rule as it stands rejects a relay that is exactly as good as an
uninterrupted run about one time in eight, before anything is wrong, if
same-seed noise is as large as the spread between seeds. The rehearsal's one
repeat suggests that at the final step it may be larger. The range of five
values is also a noisy figure by itself: at the four validation points it
was 0.13, 0.20, 0.10 and 0.055.

**The step count** from the run sheet: 16,064 × 600 ÷ 8,192 = 1,176.6;
13,580 × 600 ÷ 8,192 = 994.6.

## Design Decisions

None is made here. The findings open these, and each is the owner's:

- **What the acceptance test compares, and against what.** The tolerance, the
  point of the run at which runs are compared, the number of repeats, and
  whether the `accept` config should end before the model has learnt its
  corpus by heart, are all one question. The engineer's reading is that the
  final validation loss of this run is a poor thing to compare, and that the
  test should measure same-seed noise directly; that is an opinion on one
  rehearsal, not a decision.
- **Whether `torch.compile` can be judged by this test at all** before that
  is settled.
- **The step count and the checkpoint interval of `accept`,** which decide
  how many checkpoints the real test uploads.

| Decision during the run | Who |
| --- | --- |
| To start the rehearsal | The owner, 6 December 2026 |
| To start the seeds cell before the A100's record was written | The engineer: it is the long part, and an idle L4 had been paid for twice |
| To change no config and no run sheet after the finding | The engineer, under the owner's rule that a finding is reported and asked about |

## Verification

- **The figures** were taken by a script from the seeds cell's printed
  output, as read from the page into the session's transcript: 266 lines,
  seven runs each ending "is complete; its baton is closed".
- **`enos eval` against the printed loss** was checked by reading
  `eval/run_eval.py` and `Trainer.validate`, not by running anything.
- **The simulation** ran on a Windows laptop's CPU. It is arithmetic about
  the rule, not a measurement of the model.
- **No session was left running:** the panel showed "0 active sessions", and
  the Colab tab was closed.

**Not done, and so not known:** a resumed run of any kind; whether the stop
button stops a segment cleanly; a compiled relay; `enos eval` and `enos
relay accept` on a GPU; the disk nine runs take; and whether any figure
here repeats.

**A rule this try leaves behind.** A paid session is not started unless its
end does not depend on the AI session: the owner is told when it will be
done and how to end it, or the notebook ends its own runtime after the last
cell.

## Related Docs

- [The run sheet](../RELAY_ACCEPTANCE.md)
- [The piece that unblocked the relay test](2026-12-05-unblock-the-relay-test.md),
  for the compiled runs and the record's schema
- [The relay turn and its commands](2026-12-02-relay-turn-and-commands.md),
  for the comparison
- [The A100 session of G0](2026-12-06-g0-a100-session.md), which ran in the
  same sitting
- [Which cards Colab connects](../../registry/card_availability.md)
