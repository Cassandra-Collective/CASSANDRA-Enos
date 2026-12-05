# Cassandra Enos after its first GPU sessions: findings and questions

5 December 2026 · the brief written for an expert · no code changed

> This file is not written from the template: it is a document written to
> be sent, not a piece of work. It stands on its own. The figures come from
> [the G0 report](2026-12-05-g0-report.md), which has every configuration
> and how each figure was computed, and from
> [the decision record of 5 December 2026](2026-12-05-paid-compute-decisions.md).

## Status, first

**No training run has started.** What has run on a GPU is a probe: a short
first contact with the real model and optimizer, and a grid of model shapes
on random tokens, timed for a few optimizer steps each. It ran on a free T4
as a trial of the software and then in full on an L4. **It has not run on an
A100, because Colab did not give us one.** That is the problem this brief is
mostly about.

Every number below carries a label:

- **measured**: by our probe, once, on an NVIDIA L4 in native bf16, with
  PyTorch 2.10.0+cu128, on 5 December 2026, in the project owner's Colab
  session. Each configuration ran once, over 3 to 9 timed optimizer steps.
  Where a measured figure comes from somewhere else, the line says so.
- **estimate**: our arithmetic, usually a token budget over a measured
  speed, or a measured speed over a unit rate.
- **plan**: our roadmap or a config's provisional value.
- **Google**: Google's pages or Colab's own panel.
- **third party**: somebody else's page or measurement.

## The project in one page

- Four people train one dense, decoder-only language model from scratch.
  The goal is a CORE score above 0.2565, the score of OpenAI's original
  1.5B-parameter GPT-2 on nanochat's benchmark, and then a small chat
  model.
- The recipe follows the public modded-nanogpt and nanochat work; the code
  is our own. Rotary positions, RMSNorm, QK-norm, ReLU² MLPs, logits
  soft-capped as 15·tanh(x/15), width = 64 × depth. Muon trains the weight
  matrices and AdamW trains the embedding tables. Weights are fp32 and the
  forward pass runs under bf16 autocast. Stock PyTorch only: no custom
  kernels, no FP8, no Flash Attention 3.
- **Compute** is bought on one Google Colab account, as compute units, and
  the team shares the cost. The plan was an L4 or an A100, whichever the
  probe showed to be better value per unit.
- **Relay training.** A Colab session can end without warning, so one run
  is resumed across sessions: each session loads the last verified
  checkpoint from a private Hugging Face repository, trains, and publishes
  the next one. Built and tested on a CPU; not yet run on a GPU.
- **Micro-batch.** The effective batch is 32 sequences, made by
  accumulating gradients over smaller micro-batches.
- The work is in gates, each with a pass line fixed beforehand:

| Gate | Model | Pass line | Planned L4-hours (plan) |
| --- | --- | --- | --- |
| G0 | the probe | none: it measures | about 1 on the L4, 20 minutes on the A100 |
| Relay test | depth 12 | a resumed run matches an uninterrupted one, **including one relay across an L4 and an A100** | 5 to 10 |
| G1 | depth 12, width 768, 277.9M parameters, context 1,024 | validation loss ≤ 3.28 on FineWeb | 3 to 6 |
| Ablations | depth 12 | none | 35 to 53 |
| G2 | depth 16, width 1,024, 458.6M, context 1,024 | validation loss ≤ 2.92 on FineWeb | 30 to 50 |
| G3 | the flagship: depth 24, width 1,536, 931.1M, 32,768-token vocabulary (provisional) | CORE > 0.2565, one seed | 180 to 350 |
| G4 | chat fine-tuning of the flagship | a behaviour test | 10 to 25 |
| **Total** | | | **265 to 500**, planned as 450 to 970 compute units |

Parameter totals include five vocabulary-by-width tables: the token
embedding, three value-embedding tables and an untied output table.

One rule of ours matters for the A100 question. Our software refuses to
start any gate run (G1 onward) until the relay test has been recorded on
real hardware, and that record must include a relay whose segments ran on
two GPU types, an L4 and an A100. The reason was that a run might move
between the two cards, so we wanted to see that a checkpoint written on one
resumes correctly on the other.

## What was run

All on Saturday 5 December 2026, on the one paying account. Prices are
in Turkish lira, so the account is billed in Turkey.

| Step | What happened |
| --- | --- |
| Smoke run, free T4 | The probe's smallest plan: 4 tasks, no error. A trial of the software, in fp16; none of its figures counts |
| Purchase | One Pay As You Go pack of 100 compute units (₺165.60). The account has no subscription: Colab's panel says "You are not subscribed" |
| L4 | The probe's full plan: 55 tasks, no error, 33.7 minutes. Colab took about two and a half minutes to give the L4 |
| A100 | Two tries, no A100. See Finding 1 |

## Finding 1: Colab did not give us an A100

**What we saw.** With 98 units on the account, the runtime dialog offers
these as selectable: CPU, T4, L4, A100, a "G4 GPU", and two TPUs. Only the
H100 is greyed out. A banner in the same dialog says "Want access to
premium GPUs? Upgrade to Google AI Ultra". We selected the A100 twice,
between about 17:35 and 17:55 UTC.

| Try | What happened |
| --- | --- |
| First | The status stayed on "Allocating runtime" for about eight minutes, with no message. During part of that time the earlier L4 session was still alive: changing the runtime type had not ended it, and we ended it by hand under *Manage sessions*. The allocation still did not complete, and we reloaded the page |
| Second | After about five minutes Colab connected a runtime. Its Resources panel showed 22.5 GB of GPU memory and a usage rate of 2.73 units an hour, the same as the L4 before it. So it was an L4, although the A100 was the saved runtime type. We ended it without running anything |

**What we do not know.**

- Why. Colab gave no reason that we saw.
- Whether Colab fell back to the L4 by itself or showed a prompt offering
  another card. The session was driven through an automated browser pane;
  no prompt is in its screenshots, but clicks in the page were recorded
  during the wait.
- Whether the outcome depends on the hour, the day, the region, or on
  having a subscription instead of a pack of units.
- What an A100 costs in units on this account. Third-party figures are 5.3
  to about 7 units an hour. The L4's real rate was well above its
  third-party figures (Finding 3), so the A100's may be too.
- What the "G4 GPU" is. We have not looked it up or connected one.

**What Google says.** Colab's FAQ: paid users "can access premium GPUs
subject to availability"; "resources are not guaranteed"; the GPU types
available "vary over time" (Google, read 5 December 2026).

**Why it matters to us, in three ways.**

1. **It blocks every gate run, by our own rule.** The relay test needs one
   relay across an L4 and an A100 before G1 may start.
2. **It leaves the card for G3 undecided.** We meant to choose between the
   L4 and the A100 from measured tokens per compute unit.
3. **The flagship has no room on an L4.** At the context we want it fits at
   a micro-batch of one sequence only (Finding 2). A 40 GB card was the way
   out.

## Finding 2: what fits on an L4, and how fast

The L4 that Colab gave has 22.03 GiB of GPU memory as PyTorch reports it
(23,659,151,360 bytes; Colab shows it as 22.5 GB), 56.9 GB of host memory
and 12 CPUs (measured).

Each shape at the largest micro-batch that fitted, effective batch 32
sequences, no `torch.compile` (measured). Micro-batches tried: 1, 2, 4, 8,
16, 32. "Tokens per unit" is tokens a second × 3,600 ÷ 2.73 (estimate).

| Shape | Parameters | Largest micro-batch that fits | Peak reserved | Tokens/s | Tokens per unit |
| --- | --- | --- | --- | --- | --- |
| depth 24, context 2,048 (flagship) | 931.1M | 1 | 19.06 GiB | 4,847 | 6.39M |
| depth 24, context 1,024 (flagship) | 931.1M | 2 | 19.05 GiB | 4,680 | 6.17M |
| depth 22, context 2,048 | 754.1M | 2 | 21.13 GiB | 6,000 | 7.91M |
| depth 22, context 1,024 | 754.1M | 4 | 21.12 GiB | 5,830 | 7.69M |
| depth 20, context 2,048 | 602.9M | 2 | 17.27 GiB | 7,907 | 10.43M |
| depth 20, context 1,024 | 602.9M | 4 | 17.26 GiB | 7,677 | 10.12M |
| depth 16, context 1,024, GPT-2 vocabulary (G2) | 458.6M | 8 | 20.25 GiB | 11,161 | 14.72M |
| depth 12, context 1,024, GPT-2 vocabulary (G1) | 277.9M | 8 | 14.36 GiB | 18,619 | 24.55M |

What we read from it:

- **The flagship trains on an L4 at context 2,048, at one sequence per
  forward pass and no more.** Micro-batch 2 ran out of memory. So each
  optimizer step is 32 forward and backward passes of one sequence.
- **Memory follows tokens per micro-batch.** Context 2,048 at micro-batch
  *m* peaks at the same figure as 1,024 at 2*m*.
- **Micro-batch 1 is slower than 2 and above; above 2 the speed is flat.**
  For the G1 shape: 14,336 tokens a second at 1, then 18,236 to 18,734 from
  2 to 8. For the flagship at context 1,024: 4,227 at 1, 4,680 at 2. We
  could not measure the flagship at 2,048 above micro-batch 1, so we do not
  know how much speed that single sequence costs it.
- **The first contact was in order** (measured, on the G1-shaped model, 50
  optimizer steps on one fixed batch): the loss fell from 10.81 to 0.082, a
  checkpoint written and loaded in a fresh process gave the identical loss
  on the same batch, bit for bit, and the first step trained after the load
  differed from the uninterrupted run's by 6.5e-5.

## Finding 3: the L4 costs 2.73 units an hour, not 1.7 to 1.94

- Colab's panel showed "approximately 2.73 per hour" for the L4 (Google:
  the panel, read twice that evening). The balance agrees: 1.80 units for
  about 40 connected minutes (measured: two readings of the balance).
- Our plan used 1.7 to 1.94 (third party). The real rate is 41% to 61%
  higher.
- At 2.73 the roadmap's 265 to 500 L4-hours are 723 to 1,365 units
  (estimate), not 450 to 970. One pack of 100 units is 37 L4-hours, not 52
  to 59.
- The runtime came with 56.9 GB of host memory. We saw no switch for a
  smaller machine in the dialog and do not know whether the rate includes a
  high-memory surcharge.

Our purchase plan, for reference: one pack of 100 units first (done), then
Colab Pro+ at ₺826.80 a month for 600 units when the larger runs are ready,
and a second month only if G3 is still running. Units expire after 90 days.

## Finding 4: G3 on an L4 projects well above its plan

The token budget for the flagship is 6.35 to 8.76 billion tokens (estimate:
nanochat's rule of 8.7 to 12 tokens per parameter, counted over the
transformer matrices and the output table, 729.8M). Over the measured speed
at context 2,048 (estimates):

| | Hours on an L4 | Compute units at 2.73 |
| --- | --- | --- |
| Plain | 364 to 502 | 994 to 1,371 |
| With `torch.compile` | 284 to 391 | 775 to 1,069 |
| Our plan for G3 | 180 to 350 | 450 to 970 was the budget for the whole roadmap |

These leave out validation, checkpoints, data loading and session starts,
none of which was measured. Two of them look large:

- **Checkpoints.** The flagship's checkpoint is 8.46 GB (measured) and took
  106.6 s to write to Colab's disk (measured). Uploading it at the speeds
  we measured to Hugging Face from a Colab T4 runtime, 50 to 53 MB a
  second, would take about 160 to 170 s (estimate). Training waits for
  both. At a checkpoint every 25 minutes that is about 18% of a session
  (estimate).
- **Validation.** Our G1 config validates every 500 steps on 10.5M tokens:
  419M forward-only tokens beside 655M trained (plan). Forward-only speed
  was not measured.

For the smaller gates, a billion tokens costs 14.9 L4-hours (41 units) for
the G1 shape and 24.9 (68 units) for the G2 shape, plain (estimates). Their
token budgets are not fixed yet.

## Finding 5: `torch.compile` is a large effect on this card

Three configurations, each beside its plain cell at the same micro-batch
(measured):

| Shape | Plain tokens/s | Compiled tokens/s | Ratio | Plain peak allocated | Compiled peak allocated | First compiled step |
| --- | --- | --- | --- | --- | --- | --- |
| G1 shape, micro-batch 8 | 18,619 | 34,518 | 1.85 | 13.23 GiB | 8.80 GiB | 43 s |
| G2 shape, micro-batch 8 | 11,161 | 18,688 | 1.67 | 19.12 GiB | 13.59 GiB | 51 s |
| Flagship, context 2,048, micro-batch 1 | 4,847 | 6,216 | 1.28 | 17.93 GiB | 15.96 GiB | 76 s |

We call `torch.compile(model)` with its defaults. In our trainer it is
optional and off by default, and checkpoints are always taken from the
plain model. We have not measured whether a compiled run reaches the same
loss as a plain one, and we did not try a larger micro-batch in the memory
that compiling freed.

## Finding 6: our memory estimate is low for deep models

We estimate training memory by arithmetic before a run and refuse to start
when the estimate exceeds the card.

- Over 37 configurations that fitted, the estimate ran from 5.2% below the
  measured peak to 0.9% above it. For depths 20 to 24 it is about 4% low
  (measured against estimate).
- **For two depth-24 configurations it said "fits" and PyTorch ran out of
  memory**: estimate 21.93 GiB, card 22.03 GiB. One of them is our
  provisional flagship config as it stands, context 1,024 with micro-batch
  4.
- Peak reserved memory is another 0.1 to 1.7 GiB above peak allocated.

## Finding 7: the optimizer is a small part of a step

With the GPU synchronised around each part (measured), at context 1,024 and
the largest micro-batch that fitted:

| Depth | Forward and backward, s a step | Optimizer (Muon and AdamW), s a step | Optimizer's share of the step |
| --- | --- | --- | --- |
| 12 | 1.39 | 0.096 | 6.5% |
| 16 | 2.35 | 0.210 | 8.2% |
| 20 | 3.87 | 0.398 | 9.3% |
| 24 | 6.24 | 0.761 | 10.9% |

At context 2,048 a step holds twice the tokens and the share halves: 5.6%
for the flagship. So a larger effective batch would save at most a few
percent of time on this card.

## What is not decided

Nothing below is decided. These findings come to you first.

- Whether to keep requiring an A100 in the relay test.
- The card for G3.
- The flagship's context length. Our decision so far is "the longest the
  chosen card holds", with 2,048 as the reference, because the public
  records that define the G3 line use 2,048.
- Whether gate runs use `torch.compile`.
- The effective batch. It is 32 sequences now; at 2,048 that is 65,536
  tokens a step, against the 524,288 of the public records (third party). A
  planned ablation is to compare token batches with the learning rate
  rescaled as those records do.
- The budget, and whether G3 as planned is affordable at all.

## The ways forward we can see for the A100

Ours, and not weighed by anyone who knows Colab better than we do.

| Way | For | Against |
| --- | --- | --- |
| Try again at other hours and days | Costs nothing until a card connects | We do not know what decides it, so we cannot say when to stop trying |
| Subscribe (Pro or Pro+) before trying again | It may raise priority for premium cards | We do not know that it does; ₺826.80 a month for Pro+, and units expire |
| Use the "G4 GPU" in place of the A100 | It is offered and selectable | We do not know what it is, what it costs, or whether it has native bf16 and enough memory |
| Drop the A100 from the relay test and run everything on the L4 | Unblocks G1 at once; the L4 is what we can actually get | The flagship stays at one sequence per pass; nothing shows that a run could later move to a bigger card; G3 stays at 284 to 502 hours |
| Rent an A100 elsewhere for the relay test and G3 | A known card at a known price | Our notebooks and unit accounting are built around Colab; a second supplier to learn and pay |
| Shrink G3 to fit the L4 and the budget | Depth 20 at context 2,048 is 1.6 times the flagship's speed and fits at micro-batch 2 | The G3 line was set for a depth-24 to 26 recipe; we have no evidence that a shallower model reaches it |

## Questions

**The A100.**

1. **Is what we saw normal for a Pay As You Go account,** an A100 that can
   be selected but is not allocated, and a silent fall back to an L4? Does
   availability follow the hour or the day, and is there a way to tell
   before connecting?
2. **Does a subscription change it?** Do Pro or Pro+ accounts get priority
   for A100s over accounts that only hold units?
3. **What does an A100 cost in units an hour now,** and is 2.73 for an L4
   what others see? Is there a cheaper L4 machine shape than the one we
   were given?
4. **Is the A100 worth chasing at all for this model?** By our arithmetic
   it must reach 1.9 to 2.6 times the L4's speed to match the L4's tokens
   per unit, at 5.3 to 7 units an hour (estimate over third-party rates),
   and more if its rate has risen as the L4's did. What speed would you
   expect from an A100 40 GB for a 931M-parameter model at context 2,048,
   where it could hold a micro-batch above one?
5. **The "G4 GPU":** what is it, and would it serve in place of the A100,
   for the relay test or for G3?
6. **Should we keep the mixed-GPU relay?** If the whole run is likely to
   stay on L4s, is a relay across two card types worth holding every gate
   run for, or is a relay across two L4 sessions enough evidence?

**How to pursue G3.**

7. **The budget.** G3 projects at 284 to 502 L4-hours and 775 to 1,371
   units, before validation and checkpoints, against a plan of 180 to 350
   hours. Would you accept that, cut the token budget, shrink the model, or
   change the supplier of compute? Is 8.7 to 12 tokens per parameter the
   right budget for depth 24 at this batch size?
8. **One sequence per forward pass.** Is training the flagship at
   micro-batch 1 with 32 accumulation steps a sound way to run for hundreds
   of hours? Is there a stock-PyTorch way to hold micro-batch 2 at context
   2,048 on this card? Our estimate for it is 21.93 GiB allocated, and the
   estimate runs about 4% low at this depth, so it needs roughly 23 GiB
   against the card's 22.03 (estimate). We have not tried compiling and
   then raising the micro-batch.
9. **`torch.compile`.** Would you use it for gate runs on the strength of
   three cells? What should we check first: that the loss matches a plain
   run, recompilation after every resume, anything specific to gradient
   accumulation?
10. **Context 2,048 against 1,024 for the flagship.** On the L4 they cost
    the same memory and nearly the same speed. Is there a reason to prefer
    1,024 at micro-batch 2?
11. **Checkpoint cost.** About 18% of a session for the flagship at a
    25-minute interval (estimate). Would you lengthen the interval, upload
    in the background, or accept it? A Colab session can end without
    warning, which is why the interval is short.
12. **The memory check.** The estimate is about 4% low for deep models.
    What margin would you put on such a check?
13. **What to do first.** With 98 units left, about 36 L4-hours, what
    would you run next: the relay test on L4s alone, G1, a comparison of
    compiled and plain training, or another try at the A100?

## What we did not measure

- Anything on an A100, or on the "G4 GPU".
- The data loader, and a loss curve on real data.
- Validation: its memory beside training, and its speed.
- Whether any figure repeats. Each configuration ran once.
- Stability over a long run. The longest configuration ran 146 seconds.
- Checkpoint upload to the real store, and the relay, on a GPU.
- Whether a compiled run gives the same results as a plain one.
- Any effective batch other than 32 sequences, and any context other than
  1,024 and 2,048.

## Sources

- Our G0 report, with every configuration: `docs/implementations/2026-12-05-g0-report.md`
- Colab's pricing page: https://colab.research.google.com/signup
- Colab's FAQ: https://research.google.com/colaboratory/faq.html
- nanochat and its leaderboard notes (depths, context, token ratios, the
  0.2565 line): https://github.com/karpathy/nanochat
- modded-nanogpt (the G1 and G2 lines): https://github.com/KellerJordan/modded-nanogpt
- Colab GPUs, features and pricing (the earlier unit rates): http://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/
