# The relay acceptance test after its first rehearsal: findings, options and questions

6 December 2026 · a brief for the owner, written so that it can also be sent
to an expert · FR-RLY-16 to FR-RLY-18, NFR-01, NFR-02 · no code changed

> This file is not written from the template: it is a document written to
> be read and sent, not a piece of work. It stands on its own. The figures
> come from [the record of the rehearsal's first try](2026-12-06-relay-rehearsal-first-try.md).
> **It decides nothing.** Every option below changes a requirement, and each
> is the owner's to take.

## Status, first

**No training run has started, and the relay acceptance test has not run.**
A rehearsal of it was begun on one L4. Its seven uninterrupted runs
finished; the session was lost before any resumed run and before the
comparison. So nothing here is about the relay yet. What the seven runs
showed is about the test: **its pass rule would have failed a run that was
made by the same command on the same seed.**

Every number below carries a label:

- **measured**: once, on an NVIDIA L4 in native bf16, with PyTorch
  2.10.0+cu128, between 21:45 and 23:08 UTC on 5 December 2026, in the
  owner's Colab session, at commit `e5ed1e1`. Validation losses are the ones
  the trainer printed.
- **estimate**: our arithmetic on measured figures.
- **simulation**: draws from a normal distribution on a laptop. It is
  arithmetic about a rule, not a measurement of the model.
- **PyTorch's documentation**: read for version 2.10 on 6 December 2026.

## The project and the test, in one page

- Four people train one dense, decoder-only language model on Google Colab
  compute bought on one account. A Colab session can end without warning,
  so one run is resumed across sessions from checkpoints in a store. We
  call that the relay.
- Before any real run may start, an acceptance test has to show that a run
  resumed across sessions ends where an uninterrupted run would. The
  software refuses a gate run without a committed record of it, with no
  override (FR-RLY-18).
- The test's run: the 12-layer model (width 768, GPT-2 vocabulary, 277.9M
  parameters in total), context 1,024, 8 sequences a step, 1,200 steps,
  Muon and AdamW, bf16, on a synthetic corpus of about 97,000 tokens kept in
  the repository so that nothing is downloaded. The model sees that corpus
  about a hundred times. Validation is on 10,240 held-out tokens.
- The runs: seeds 0 to 4 uninterrupted; seed 0 again; seed 0 as a relay of
  four segments of 300 steps; and, since 5 December 2026, seed 0 with
  `torch.compile`, uninterrupted and as a relay.
- **The pass rule (FR-RLY-16).** The tolerance is the highest final
  validation loss of the five seeds minus the lowest. The relay passes if
  its final validation loss is no further from seed 0's than that. The
  compiled run and the compiled relay are judged the same way, against the
  plain seed 0. The repeat of seed 0 is reported, and a warning is printed
  if it is outside the tolerance.
- On a CPU in fp32, in CI, with a tiny model, the same procedure gives a
  relay that is **bit-identical** to the uninterrupted run. That is the
  evidence that the resume logic is right where exactness is possible.
  There the two runs of seed 0 are bit-identical too, under two different
  run names, so a run's name does not enter its result.
- **NFR-01**, in the specification's words: "Two uninterrupted runs with
  the same config, seed, commit and GPU type shall reach final validation
  losses no further apart than the spread between seeds measured at G1."
  **NFR-02:** "A relayed run shall match an uninterrupted run of the same
  seed within that same spread." The spread they name is G1's, which does
  not exist yet; the acceptance test measures a spread of its own.

## What the rehearsal measured

Validation loss at the four points where the run validates (measured).

| Run | Step 300 | Step 600 | Step 900 | Step 1,200 (final) |
| --- | --- | --- | --- | --- |
| seed 0 | 2.7997 | 3.6997 | 4.6432 | 5.2565 |
| seed 1 | 2.8614 | 3.8980 | 4.7129 | 5.2196 |
| seed 2 | 2.7346 | 3.7794 | 4.7472 | 5.2012 |
| seed 3 | 2.8513 | 3.8357 | 4.7396 | 5.2258 |
| seed 4 | 2.8136 | 3.8034 | 4.7201 | 5.2458 |
| seed 0 again | 2.7718 | 3.7281 | 4.6431 | 5.1300 |
| seed 0 with `torch.compile` | 2.7841 | 3.6475 | 4.7087 | 5.1116 |
| Range of the five seeds | 0.1268 | 0.1983 | 0.1040 | **0.0553** |
| Standard deviation of the five seeds | 0.0503 | 0.0730 | 0.0412 | 0.0218 |
| Standard deviation of the six plain runs | 0.0479 | 0.0721 | 0.0465 | 0.0452 |
| Seed 0 again minus seed 0 | -0.0279 | +0.0284 | -0.0001 | **-0.1265** |
| Compiled minus seed 0 | -0.0156 | -0.0522 | +0.0655 | **-0.1449** |

- **The tolerance would have been 0.0553. The repeat of seed 0 is 0.1265
  from seed 0,** and the compiled run 0.1449.
- **A run on this GPU does not repeat.** Seed 0 and its repeat differ at the
  first logged step: a training loss of 1.3622 against 1.3594 at step 50.
  G0's first contact on an L4 saw where that starts: a reloaded model gave
  the identical loss on the same batch, forward only, and the first trained
  step after it differed from the same step trained without a reload by
  6.5e-5 (measured once, 5 December 2026).
- **The validation loss rises through the whole run,** from about 2.8 to
  about 5.2, while the training loss falls to 0.0015. The final loss is that
  of a model that has learnt its corpus by heart.
- A plain run takes a little over 12 minutes and 0.56 compute units; the
  compiled run 8.4 minutes and 0.39 (measured, by the run log at 2.73 units
  an hour).

**What these numbers cannot say.**

- Whether same-seed noise is as large as the spread between seeds, larger or
  smaller. There is one same-seed pair.
- Whether 0.0553 is the usual range of five seeds. At the other three points
  the range was about two to nearly four times that, and the six plain runs' standard
  deviation at the final step, 0.045, is about what it is at step 300. The
  five seeds may simply have landed close together once.
- Whether anything but chance put the repeat and the compiled run, the
  sixth and seventh runs of the session, below all five seeds. As a new
  draw from the five seeds' distribution the repeat's final loss is 4.2 of
  their standard deviations from their mean, and 0.7 to 1.5 at the three
  earlier points.
- Anything about a resumed run.

## How the rule behaves when nothing is wrong

Suppose GPU nondeterminism makes a same-seed run as different as another
seed, so that every run of the test is a draw from one distribution. That
is an assumption; the rehearsal neither shows it nor rules it out. Then
(simulation, 300,000 draws, normal noise):

| Event | How often |
| --- | --- |
| A sixth run falls outside the range of the five | 1 in 3, for any distribution |
| A sixth run is further from seed 0 than the five's range: **the rule rejects an honest relay** | 13.5% |
| At least one of the relay, the compiled run and the compiled relay is rejected | 30% |
| Two new runs of one seed are further apart than a range of five seeds: NFR-01's kind of rule | 16% |

So even if the rehearsal's repeat was an ordinary draw, the rule as it
stands fails an honest test about three times in ten, and the guard it
feeds has no override. The rule compares a difference of two runs with the
range of five, and the range of five is itself a noisy number.

## The options

Costs are in compute units at the L4's 2.73 an hour, from the measured 0.56
a plain run and 0.39 a compiled run. A relay of four segments has never run
on a GPU; "about 1" for one is a guess. The balance is 84.31 units.

### Option 1: keep the rule and run the rehearsal again

- **What it shows:** whether 0.1265 against 0.0553 repeats.
- **What it changes:** nothing.
- **Cost:** about 5.5 units and two hours (plan).
- **Against it:** whatever it shows, the rule's own false alarms stay.

### Option 2: keep the final loss, but measure same-seed noise and judge by an interval

- **The rule:** *n* uninterrupted plain runs of seed 0. With their mean *m*
  and standard deviation *s*, a run passes if its final validation loss is
  within *m* ± *t*·*s*·√(1 + 1/*n*), where *t* is the 97.5% point of
  Student's distribution with *n* − 1 degrees of freedom (2.776 for
  *n* = 5).
- **What it shows:** that the relay's final loss is where same-seed runs
  land. It rejects an honest run 5% of the time by construction, if the
  noise is normal. With three runs judged against one interval, the
  relay, the compiled run and the compiled relay, at least one honest
  run is rejected 12% of the time (simulation, *n* = 5), against the 30%
  of the rule as it stands.
- **What it cannot show:** a fault smaller than several standard
  deviations. With *n* = 5 it catches a shift of 4 standard deviations 78%
  of the time and of 5, 92%; with *n* = 8, 90% and 98% (simulation).
- **How large that is, is not known.** The 0.045 of the six plain runs
  comes from five different seeds and one repeat. The only same-seed
  evidence is one pair 0.1265 apart, which by itself suggests a standard
  deviation near 0.09 (estimate: the difference over √2). So "4 standard
  deviations" is somewhere between 0.18 and 0.36, 3.5% to 7% of the loss.
- **What it changes:** FR-RLY-16, FR-RLY-18, NFR-01 and NFR-02; the
  comparison and the record (a third schema); the notebook and the run
  sheet. The five different seeds are no longer what judges the relay.
- **Cost:** for *n* = 5, five plain runs (2.8), a compiled run (0.4) and two
  relays (about 2): about 5 units, as now. For *n* = 8, about 7.

### Option 3: exact checks at each hand-over, and the final loss as a reported figure

The reasoning: a resumed run can differ from an uninterrupted one only
through what the resume restores. If everything training depends on is in
the snapshot, and the state a new session loads is the state the old one
saved, bit for bit, then from that step on the resumed run **is** an
uninterrupted run, with the noise any run has. So test the hand-over,
where exactness is possible, and not the end, where it is not.

The "if" is the gap. Check 1 below compares what was saved with what was
loaded, so it cannot see something training needs that the snapshot
leaves out. Two things cover that: CI's bit-identical relay on a CPU,
for anything that does not depend on the device; and check 3 and the
final losses, for the rest.

- **The checks, at every resume:**
  1. the loaded state equals the saved state, tensor for tensor: model,
     optimizer, the step the schedules read, the data cursor and the random
     generators. The store's checksums already cover the files; this covers
     what is rebuilt from them;
  2. the loss on one fixed batch, forward only, is identical before the
     save and after the load in the new session. G0's first contact did
     this on an L4 and a T4, and it was identical;
  3. the first few trained steps after the resume agree with the same steps
     continued without a hand-over, within a bound measured in the same
     test by continuing twice. On an L4 the first step trained after a
     reload differed from the same step trained without one by 6.5e-5
     (measured once); how far two plain continuations differ has not
     been measured. A resume that lost the
     optimizer's momentum, the schedule's step or the data cursor should
     move that step by far more; that is expected, not measured.
- **What it shows:** resume fidelity far more sharply than any comparison
  of final losses can, and in minutes.
- **What it cannot show:** a fault that leaves the saved state right and
  shows only late. The final losses stay in the record as a coarse net, by
  option 2's interval or simply reported.
- **What it changes:** FR-RLY-16's pass rule and NFR-02; new code for the
  three checks, tested on a CPU first; the record; the notebook and the run
  sheet.
- **Cost:** two short L4 sessions for the checks, under 1 unit (plan), plus
  whatever final-loss runs are kept.

### Option 4: try PyTorch's deterministic mode, and compare bit for bit on the GPU

- **What it is:** `torch.use_deterministic_algorithms(True)`. By PyTorch's
  documentation it makes operations use deterministic algorithms where they
  exist, raises an error where none exists, and generally costs speed.
- **If it works** on our model in bf16, an L4 run repeats exactly, and the
  GPU test becomes what the CPU test already is: the relay must equal the
  uninterrupted run bit for bit, with the real store and the real
  precision. No tolerance, no statistics.
- **Not known:** whether every operation of our model and of Muon has a
  deterministic implementation on CUDA in bf16; whether two Colab sessions,
  on two different L4 machines, then agree bit for bit; what it costs in
  speed.
- **Against it:** it tests a mode that real runs will not use. The resume
  code is the same; the kernels are not.
- **What it changes:** a setting in the one trainer, off by default; then
  FR-RLY-16 as in option 3 if it works.
- **Cost of finding out:** one L4 session of about 15 minutes, about 0.7
  units (plan): two short runs and one resumed.

### `torch.compile` needs its own answer

A compiled run can never equal a plain one bit for bit, and options 3 and 4
say nothing about it. Whether a compiled run "ends where a plain one does"
is a question about two distributions, so it is option 2's kind of rule or
none: one compiled run inside the interval of *n* plain same-seed runs, or
several compiled runs against several plain ones. One compiled run against
*n* = 5 catches only a gross difference. The compiled relay, against the
compiled uninterrupted run, can use option 3's checks: checkpoints come
from the plain model either way.

## The engineer's reading

An opinion on one rehearsal, and not a decision:

- The fault is in the test's rule, not yet in anything it tests.
- Option 3 as the pass rule for resume fidelity, because it tests the thing
  itself and is cheap; option 2 with *n* = 5 as the coarse net and as the
  rule for `torch.compile`; and option 4 tried in one short session first,
  because if it works it is the strongest and simplest of all.
- Not option 1 alone.
- Not "compare at an earlier step". The earlier points look better on one
  pair of runs, and choosing the point after seeing the data fits the test
  to the data. The six plain runs' spread is about the same at step 300 as
  at step 1,200.

Whichever is chosen, NFR-01 and NFR-02 need new words. They judge by "the
spread between seeds measured at G1", and a rule of that kind, two runs of
one seed against the range of a handful of seeds, fails honest runs about
one time in six if the two kinds of noise are the same (simulation, for a
range of five).

## Questions for an expert

1. On one GPU, in bf16, with stock PyTorch and no deterministic setting, is
   it normal for two runs of one seed to be as far apart after 1,200 steps
   as runs of different seeds? Is 0.9% of the final validation loss, as a
   standard deviation, an ordinary figure?
2. Our acceptance run ends with a model that has learnt a 97,000-token
   corpus by heart, and its validation loss rises all the way. Does that
   make the final loss a poor quantity to compare, or does it not matter
   for a test that only compares runs with each other? Is there a better
   small run that downloads nothing?
3. To show that a resumed run is faithful, which would you trust: exact
   equality of the state at the hand-over plus agreement over the first few
   steps (option 3), a statistical comparison of final losses (option 2),
   or deterministic mode and bit-identity (option 4)? What do careful
   projects do?
4. Is `torch.use_deterministic_algorithms(True)` attainable for a model of
   this kind (rotary attention through `scaled_dot_product_attention`,
   RMSNorm, embeddings, an optimizer that orthogonalises with matrix
   products) in bf16 on an L4, and do two different machines of one card
   type then agree bit for bit?
5. How many runs would you ask for before letting gate runs train with
   `torch.compile`, and compared how?
6. The repeat and the compiled run were the sixth and seventh runs of one
   session and both ended below all five seeds, at the final step only. Is
   there a known effect of a long session, or of the order of runs, that we
   should rule out, or is that chance until it repeats?
7. What false-alarm rate is reasonable for a check that has no override?

## What needs the owner's decision

1. Which option, or which mix. The first row of each option's "what it
   changes" is the SRS wording that would be drafted for acceptance.
2. Whether to send this brief to the expert first.
3. Whether the short session of option 4 is worth 0.7 units before the
   rest is decided. It changes one setting in the trainer, off by default,
   so it is a piece of code with its own review first.
4. The step count and the checkpoint interval of `accept`: a plain run
   lasted over twelve minutes and wrote three checkpoints, so the real test
   would upload about 78 GiB and not 63 (estimate).

Nothing runs on Colab until the first of these is answered.
