# Training on T4s only: the numbers again

5 December 2026 · C-1, C-2, A-1, A-2, NFR-03, NFR-04, FR-BEN-03, FR-RLY-11,
FR-RLY-17, FR-ABL-01, OI-1 · no code changed

> **Status, later on 5 December 2026: partly superseded.** The owner's
> decisions in [the decision record](2026-12-05-paid-compute-decisions.md) supersede this
> document's premise and plan, and nothing below was changed to follow
> them:
>
> - **The premise, T4s only.** The flagship is not trained on free T4
>   runtimes. Compute is bought on one account.
> - **"What would have to change"** and **"An order of work that was
>   proposed, and not adopted".** Neither is the plan. What is stale
>   now is listed in the decision record.
> - **The hours in T4-hours, "Units and money" and "How long, by
>   supply".** The budget is now 265 to 500 L4-hours and 450 to 970
>   compute units, both estimates. The 5.9 to 8.2 billion tokens become
>   6.3 to 8.8 billion.
> - **The "Decisions" table.** The flagship row and the FR-RLY-17 row are
>   replaced, and the two open rows, precision and burn rate, are closed
>   or no longer block.
> - **"Questions for the expert".** 1, 5, 6 and 7 are answered by the
>   decisions; 2 and 3 go to the shape probe.
>
> **Still standing:** Finding 1's two measurements and its reading of the
> fp16 path, Finding 3's memory estimates until the shape probe replaces
> them, and Finding 4's facts about Colab.

**This is a set of findings and estimates. Nothing was trained, and the
roadmap of 1 December 2026 is unchanged:** the owner decided on 5 December
to keep it and to take these findings to an expert first. Only two
things here were measured, both on a Colab T4 on 5 December 2026: what the
card reports as its memory, and that it has no native bf16. Every hour, every
speed and every "fits" below is arithmetic or a published figure, and says
which.

## Problem / Motivation

The roadmap of 1 December 2026 is written for the L4: 215 to 410 L4-hours,
22.5 GB of memory, bf16. On 5 December the owner said the team will have only
T4s, on student plans. The first session on Colab agreed for the owner's
account: the runtime dialog offered a T4 and showed the L4 and A100 as
premium.

A T4 is slower, has two thirds of the memory, and cannot compute in bf16. So
the hours, the model sizes and several requirements have to be looked at
again before any training time is spent.

## What Changed

| File | Change |
| --- | --- |
| `docs/implementations/2026-12-05-t4-only-replan.md` | This document |
| `CLAUDE.md` | Where the work stands, the owner's decisions of 5 December on this plan, and the questions still open |

`docs/ROADMAP.md`, `docs/SRS.md` and the configs were **not** changed. What
training on T4s would change is listed under "What would have to change".
Each is made with the code that implements it, once the owner has agreed.

## Implementation Approach

### Where each figure comes from

Every figure carries one of these tags.

| Tag | Meaning |
| --- | --- |
| **seen** | Read on the owner's Colab account on 5 December 2026 |
| **arithmetic** | Computed on the laptop by the project's own code, `model/sizing.py`. Not calibrated against any GPU |
| **Google** | Google's own page |
| **third party** | Somebody else's page or measurement |
| **roadmap** | Carried from `docs/ROADMAP.md`, itself scaled from public 8×H100 records |
| **owner** | The owner's statement |

### Finding 1: what a T4 is

| | T4 | L4 | Tag |
| --- | --- | --- | --- |
| Memory the driver reports | 15,360 MiB; PyTorch reads 15,637,086,208 bytes (15.64 GB) | not measured | seen |
| Memory, as published | "15 GB" usable | "22.5 GB" | third party |
| Native bf16 | no: `torch.cuda.is_bf16_supported(including_emulation=False)` printed `False` | yes | seen; third party for the L4 |
| Nominal fp16 throughput | 65 TFLOPS | 121 TFLOPS | third party |
| Compute units per hour | 1.19 (March 2026), 1.07 (July 2026) | 1.71, 1.54; users reported 1.7 to 1.94 from late October 2026 | third party |

So the project's device rule would put a T4 in fp16 with loss scaling
(`device.py`). That path has never run, on any GPU.

What the code does on that path, **by reading it; nothing was run on a
GPU:**

- The weights stay fp32. The forward pass runs under autocast in fp16.
  `trainer.py` creates a `GradScaler` when the device is CUDA and the
  precision is fp16, scales the loss of each micro-batch, and after the
  last one steps Muon, then AdamW, then updates the scale.
- The scaler's state is in every snapshot and is restored from it, so a
  resumed segment carries the scale.
- By PyTorch 2.10's documentation, the scaler's step first unscales the
  gradients and skips the optimizer's step when they hold an inf or a
  NaN. The trainer does not count or log a skipped step, or the scale.
- **Muon's orthogonalisation takes its compute type from the precision,
  so on a T4 it would run in fp16.** `optim/muon.py` casts the update to
  that type first and divides it by its norm afterwards. The gradients
  are unscaled by then, and fp16's smallest normal number is 6.1e-5.
  Tried on the laptop's CPU on 5 December 2026, on a random 256×1,024
  matrix with five steps: fp16 and fp32 give the same result (cosine
  1.0000) while the elements are around 1e-5 or larger, 0.9998 at 1e-6,
  0.981 at 1e-7, and at 1e-8 the fp16 result is unrelated (0.157). How
  small the unscaled updates are in training is not known, and a GPU's
  fp16 arithmetic was not tried.
- ReLU² is `F.relu(x).square()`, which in fp16 overflows for an input
  above about 256. RMSNorm is `F.rms_norm`, also applied to the queries
  and keys. The logits are soft-capped at 15 with tanh. A comment in
  `model/gpt.py` says the cross-entropy computes in fp32 under autocast;
  that was not looked up.
- There is no gradient clipping anywhere in `src/`.

### Finding 2: how much slower

There is no measurement of our model on a T4 or an L4. Two outside figures
exist:

- **Nominal:** 121 / 65 = **1.86×** in the L4's favour (third party, from
  the cards' published figures).
- **One author's fine-tuning runs:** the L4 was **2.2×** faster at sequence
  length 512 and **2.8×** at 1,024. The model and the precision are not
  named. At 1,024 the T4 needed gradient checkpointing to fit and the L4 did
  not, so part of the 2.8 is the memory (third party).

Neither is a bound. Neither includes what fp16 loss scaling costs, or what a
micro-batch of one to eight sequences does to throughput.

### Finding 3: what fits in 15.64 GB

`model/sizing.py` counts 12 bytes per parameter for weights, gradients and
optimizer state (16 for the embedding tables, which AdamW trains), then the
activations of each sequence, then 10% on top. The table gives the largest
micro-batch whose estimate is within the card (arithmetic). The T4 column
uses the 15.64 GB read from the card. The L4 column uses the published
22.5 GB, which nobody on the team has read from a card.

| Model | Parameters | Before any activation | Each sequence | At one sequence | Fits a T4 | Fits an L4 | Checkpoint |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G1, depth 12, context 1,024 | 277.9M | 4.52 GB | 1.21 GB | 5.72 GB | 9 | 14 | 3.00 GB |
| G2, depth 16, context 1,024 | 458.6M | 7.19 GB | 1.61 GB | 8.80 GB | 5 | 9 | 4.70 GB |
| Flagship as configured, depth 24, context 1,024 | 931.1M | 13.40 GB | 2.54 GB | 15.93 GB | 0 | 3 | 8.46 GB |

The memory columns all carry the 10%, so the fourth is the sum of the two
before it. Without the 10% the flagship's weights, gradients and optimizer
state are 12.18 GB.

The parameter totals include five vocabulary-by-width tables, as
`count_parameters` reports them: the token embedding, three
value-embedding tables and an untied output table. In the flagship they
are 251.7M parameters, about 4.0 GB of the 12.18.

A micro-batch must divide the batch of 32, so the largest usable one is 8
for G1 on either card, 4 for G2 on a T4 and 8 on an L4, and 2 for the
flagship on an L4. `g1` is configured with 8, which is estimated to fit a
T4. `g2` is configured with 8, which is not.

The flagship's shape at other depths, with its 32,768-token vocabulary:

| Depth | Parameters | Blocks only | Fits a T4, context 1,024 | Fits a T4, context 2,048 | Fits an L4, context 2,048 |
| --- | --- | --- | --- | --- | --- |
| 16 | 369.1M | 201.3M | 7 | 3 | 6 |
| 18 | 475.4M | 286.7M | 5 | 2 | 4 |
| 20 | 602.9M | 393.2M | 3 | 1 | 3 |
| 22 | 754.1M | 523.4M | 2 | 1 | 2 |
| 24 | 931.1M | 679.5M | 0 | 0 | 1 |
| 26 | 1,136.5M | 863.9M | 0 | 0 | 1 |

What this says, and how far to trust it:

- **Depth 24 at one sequence is estimated at 15.93 GB against 15.64 GB.**
  That is within the estimate's own 10% allowance, so it may be 0 or 1
  either way. Neither is a usable batch. The arithmetic has never been
  compared with a GPU; the G0 benchmark is what calibrates it.
- **G1 and G2 fit**, G1 at the micro-batch it is configured with and G2 at
  half of it.
  The effective batch is kept by accumulating more micro-batches
  (FR-TRN-03), which costs nothing in memory and is not free in time.
- **The public record that defines G3 is at depth 24 and 26 with a context
  of 2,048** (third party: nanochat's leaderboard notes). Depth 24 is the
  smallest depth it shows crossing the line. Its notes call an attempt at
  depth 22 "worse", with no number. Whether depth 20 or 22 can cross the
  line with more training is not known to anyone we have read.
- **The L4 plan was tight too.** By the same arithmetic depth 24 at context
  2,048 fits an L4 at one sequence. The roadmap already named this as the
  first thing to measure.

### Finding 4: what Colab gives

| Fact | Tag |
| --- | --- |
| The owner's account is "not subscribed" and has 0 compute units | seen |
| Its runtime dialog offers CPU and T4. A100, L4, H100 and G4 are greyed out, under "Want access to premium GPUs? Upgrade to Google AI Ultra" | seen |
| Its Resources panel: "this runtime may last up to 3 hours 10 minutes", and no usage rate | seen |
| The runtime was lost twice while nothing ran. The notebook's status bar read 12:36 AM and then, at 9:59 AM, offered "Reconnect". Later a dialog said the runtime was disconnected "due to inactivity or reaching its maximum duration". How long each had been idle was not timed | seen |
| Free of charge: "very limited access to GPUs", notebooks "at most 12 hours", no background execution: a run stops when the member stops interacting | Google |
| Pay As You Go: ₺165.60 for 100 units, ₺826.80 for 500. Colab Pro: ₺165.60 a month for 100 units. Pro+: ₺826.80 a month for 600, and runs up to 24 hours with the browser closed. Units expire after 90 days | Google, the pricing page as the owner's account showed it |
| Pay As You Go and Pro: "Upgrade to more powerful GPUs" | Google |
| Google AI plan benefits in Colab are "not included during a free trial", promotional or extended | Google |
| Google AI Plus carries 50 units a month | third party, one page, in a row not split by plan |
| Plus and Pro reach the T4, L4 and A100; "premium GPUs" are for Ultra | third party; it disagrees with the dialog above |

**The owner's answer, 5 December 2026: every member's account is the same
as the owner's** (owner). So the team has free runtimes on T4s and no
compute units. No other member's screen has been read.

**What is still not known:** whether a unit balance makes the L4
selectable. Google's page says a paid balance lets a member "upgrade to
more powerful GPUs"; the dialog on an account with no units names only the
Ultra plan. One purchase of 100 units, ₺165.60, on one account would show
it. That is a member's purchase to make or not.

### What would have to change

Listed, not done. Each needs the owner's word and goes in with its code.

| What | Now | On T4s only |
| --- | --- | --- |
| C-1, the reference card | L4, 22.5 GB | T4, 15 GB, fp16 |
| C-2 and A-1, the budget | 215 to 410 L4-hours, 100 to 120 a month | T4-hours, from the members' real units |
| NFR-04 and A-2, the flagship fits | within 22.5 GB on an L4 | within a T4, which depth 24 is not estimated to |
| Precision of the gate configs | `g1`, `g2`, `enos` and `accept` are bf16; all but `bench` refuse a T4 | fp16 as the run's precision |
| FR-RLY-17 and the gate-run guard | the acceptance record needs a mixed relay on an L4 and an A100 | one GPU type: no mixed relay to run |
| `accept` | bf16 only, steps sized for an L4 | fp16, steps sized on a T4 |
| G0 (FR-BEN) | T4, L4 and A100 | T4 |
| Ablations (FR-ABL-01, 06) | compared at equal L4-hours | equal T4-hours |
| Ablation 2, context length | 1,024 against 2,048 under 22.5 GB | under 15.6 GB, where 2,048 leaves one to three sequences |
| Ablation 4, the n-gram table | uses spare L4 memory, 84.6M rows in the public record | there is no spare memory on a T4 |
| Burn rate | must be above zero on a GPU | a free runtime shows none |
| Reports (FR-EVL-06, FR-REP-01, NFR-15) | L4-hours, and hours by type | already by type; the wording says L4 |
| Chat fine-tuning at 4,096 or 8,192 tokens | waits on an L4 memory measurement | by the arithmetic above, depth 20 does not fit a T4 at 4,096 at one sequence |

## Mathematical / Statistical Details

### Hours, first method: scale the roadmap

T4-hours = L4-hours × r, with r between 1.86 (nominal) and 2.8 (one author's
runs). The L4-hours are the roadmap's, which are themselves scaled from
8×H100 records with a margin of 1.5 to 2.

| Step | L4-hours (roadmap) | T4-hours at 1.86 | T4-hours at 2.8 |
| --- | --- | --- | --- |
| G0 | about 1 per member | about 1 per member | about 1 per member |
| Relay acceptance test | 5 to 10 | 9 to 19 | 14 to 28 |
| G1 | 3 to 6 | 6 to 11 | 8 to 17 |
| Ablations | 35 to 53 | 65 to 99 | 98 to 148 |
| G2 | 30 to 50 | 56 to 93 | 84 to 140 |
| G3 | 130 to 260 | 242 to 484 | 364 to 728 |
| G4 | 10 to 25 | 19 to 47 | 28 to 70 |
| **Total** | **215 to 410** | **400 to 763** | **602 to 1,148** |

The G3 row assumes a model that both fits a T4 and reaches the line. No
model is known to do both.

### Hours, second method: tokens over speed

This one waits for G0, and is the one to trust once G0 has run.

```
tokens to train  = data ratio × parameters in the blocks
hours            = tokens to train / (tokens per second × 3,600)
```

nanochat's depth-24 runs used a ratio of 12 at first and 8.7 in its fifth
record (third party). With our depth-24 block count of 679.5M that is 5.9 to
8.2 billion tokens. Whether nanochat counts the same parameters as our
"blocks" was not checked. Every 1,000 tokens per second is 3.6 million
tokens an hour, so:

| T4 tokens per second | Hours for 5.9 billion tokens | Hours for 8.2 billion |
| --- | --- | --- |
| 1,000 | 1,640 | 2,280 |
| 2,500 | 660 | 910 |
| 5,000 | 330 | 460 |
| measured at G0 | to be filled in | to be filled in |

The first method's 242 to 728 hours for G3 is the same as assuming 2,300 to
9,400 tokens per second on a T4 at flagship size. G0 measures depth 12, not
the flagship, so even G0 gives the flagship's speed only by a short proving
run at the chosen depth.

### Units and money

```
units = hours × units per hour
```

| Route | Hours | Units per hour | Units | At ₺165.60 per 100 |
| --- | --- | --- | --- | --- |
| Everything on T4s | 400 to 1,148 T4-hours | 1.07 to 1.19 | 430 to 1,370 | about ₺710 to ₺2,260 |
| Everything on L4s, as the roadmap was | 215 to 410 L4-hours | 1.54 to 1.94 | 330 to 800 | about ₺550 to ₺1,320 |

By these figures an L4 costs about 1.44 times a T4's units per hour and does
1.86 to 2.8 times the work, so the same training takes 1.3 to 1.9 times the
units on a T4. **If a unit balance makes the L4 selectable, the L4 is the
cheaper card as well as the one the flagship fits.** That is why the third
unknown under Finding 4 matters.

### How long, by supply

Pooled over four members, at 1.07 to 1.19 units per T4-hour:

| Supply | T4-hours a month | Months for 400 to 1,148 T4-hours |
| --- | --- | --- |
| Free runtimes only | not derivable: no units, no stated allowance | not derivable |
| 50 units each (the third-party figure for Plus) | 168 to 187 | 2.1 to 6.8 |
| 100 units each (Colab Pro, or ₺165.60 of Pay As You Go) | 336 to 374 | 1.1 to 3.4 |

A free runtime also stops when the member stops interacting, so a segment
needs the member at the browser.

By the owner's answer the team is on the first row. Colab states no
allowance for free runtimes and says the limits move with usage, so the
supply cannot be computed. What can be computed is the rate the roadmap
would need, for 400 to 1,148 T4-hours, with four members and 4.33 weeks to
a month:

| To finish in | Pooled T4-hours a month | Each member, a month | Each member, a week |
| --- | --- | --- | --- |
| 3 months | 133 to 383 | 33 to 96 | 8 to 22 |
| 6 months | 67 to 191 | 17 to 48 | 4 to 11 |
| 12 months | 33 to 96 | 8 to 24 | 2 to 6 |

Whether free runtimes give a member that many T4-hours week after week is
not known. The run log already records the hours of every segment, so the
first weeks of real use would measure it.

## Design Decisions

### An order of work that was proposed, and not adopted

The engineer proposed this order for T4s. **The owner did not adopt it:**
the initial plan stands until the expert has been heard. It is kept here
as part of what was found.

1. **Python 3.12 on Colab, and the guard.** Decided on 5 December. Software.
2. **G0 on a T4.** The first training on any GPU. It gives tokens per second
   and peak memory at depth 12 in fp16, which calibrates everything above,
   and shows whether fp16 with loss scaling trains at all. About an hour a
   member. A trial on a free account; a record for the log once a member has
   units.
3. **Decide the supply and the card** from what members read off their own
   screens: units a month, and whether an L4 can be chosen.
4. **Make the relay acceptance test runnable on T4s:** `accept` in fp16 with
   steps sized from G0, and no mixed relay while the team has one GPU type.
   Software and an SRS change, then the rehearsal, then the test. 9 to 28
   T4-hours.
5. **A proving run of the flagship's shape, early.** Ten minutes at depth
   20, 22 and 24 to see what really fits and how fast. It moves from after
   G2 to here, because it decides whether G3 is reachable on this hardware
   at all, and it costs under an hour.
6. **G1,** in fp16. 6 to 17 T4-hours.
7. **Ablations, cut to what a T4 can answer:** data and tokenizer; context
   length within 15.6 GB; the public tricks. The n-gram table is dropped or
   deferred, since it needs memory a T4 does not have. Under 65 to 148
   T4-hours.
8. **G2,** in fp16. 56 to 140 T4-hours.
9. **G3 with the flagship that step 5 allowed,** or the decision that it
   needs another card. 242 to 728 T4-hours by the first method.
10. **G4.** 19 to 70 T4-hours for the lighter plan. The full constitutional
    method the owner chose is not designed or costed.

### Decisions

All by **the owner**, on 5 December 2026, to questions the engineer put
with a recommendation.

| Question | Answer |
| --- | --- |
| What supply to plan on | Every member's account is the same as the owner's: free runtimes, no units |
| The flagship and G3 | Decide after measuring: keep the G3 line, and settle the depth, or the need for another card, from a measurement on a T4. **When that measurement is made is not decided:** the engineer's order put it straight after G0, and the owner did not adopt that order. The alternatives were to shrink the flagship now, to buy L4 time for G3 alone, or to end at G2 |
| The mixed relay (FR-RLY-17) | Not required while the team has one GPU type. **On hold:** the owner gave this answer before deciding that the initial plan stands until the expert has been heard. It is not in the SRS or the guard, and it is not to be built until the owner says so again |
| The precision of runs on T4s | **Open.** The owner consults an expert first. The engineer recommended fp16 as the run's precision |
| The burn rate on a free runtime | **Open**, to be documented. The engineer recommended allowing zero, marked as free |
| The order of work | The initial plan is not changed. The findings are documented and go to the expert |

### Questions for the expert

1. **fp16 or bf16 with mixing.** Does this recipe train in fp16 with loss
   scaling: Muon on the matrices, AdamW on the embeddings, RMSNorm, QK-norm,
   ReLU² MLPs, a logit soft-cap, fp32 weights? Where would it overflow
   first, and what would be watched for? Should Muon's orthogonalisation
   stay in fp32 on a T4, since the code as written would run it in fp16
   on unscaled gradients? Should skipped steps and the scale be logged?
2. **The flagship on 15.6 GB.** Depth 24 is estimated at 13.4 GB before any
   activation, about 4.4 GB of it the five embedding tables and their
   optimizer state. Is there a way to hold it on a T4 with stock PyTorch, or is
   a smaller depth trained for longer the realistic route to the G3 line?
   The public record calls depth 22 "worse" and gives no number.
3. **Micro-batches of one to eight.** A micro-batch must divide 32, so on
   a T4 it would be 8 for G1, 4 for G2 and 1 or 2 for a smaller flagship.
   What does accumulating 4 to 32 micro-batches cost in throughput
   against one large batch?
4. **The T4-to-L4 ratio.** Is 1.86 to 2.8 a fair range for a transformer of
   200M to 900M parameters at a context of 1,024 to 2,048?
5. **Free runtimes as the only supply.** Is 400 to 1,148 T4-hours a
   realistic thing to gather from four free accounts, and over how long?
6. **Buying units.** If 100 units make an L4 selectable, is the L4 the
   better use of the same money, as the unit arithmetic above says?
7. **What to measure first.** The first GPU run would be the G0 benchmark
   at depth 12 on a T4 in fp16, about an hour. Is there something cheaper
   or more telling to run before it?

## Verification

- **Memory table:** `uv run python` on a script that calls
  `count_parameters` and `estimate_training_memory` from
  `src/cassandra_enos/model/sizing.py` for each config and depth, on the
  laptop, Windows 11, CPU. Its G1 checkpoint figure, 3.00 GB, agrees with
  the 2.79 GiB measured on a CPU earlier. Nothing else in the table has been
  checked against anything.
- **Muon's orthogonalisation in fp16:** `orthogonalise` from
  `src/cassandra_enos/optim/muon.py`, on the laptop's CPU, a random
  256×1,024 matrix scaled to six sizes, fp16 against fp32. The figures
  are under Finding 1.
- **`scripts/check.sh`:** Git Bash, Windows 11, CPU, the tiny model. 696
  passed, 1 skipped. No code changed.
- **The T4's memory and bf16:** one scratch cell in the owner's Colab
  session on a T4 runtime, with Colab's own PyTorch 2.14.1:
  `nvidia-smi` printed `Tesla T4, 15360 MiB`, and PyTorch printed
  `Tesla T4 15637086208 False`. The cell was deleted afterwards.
- **Colab's plans and limits:** read from Colab's pricing page and Resources
  panel on the owner's account.

**Not verified:**

- Any speed. No tokens per second exists for any model on any GPU.
- That fp16 with loss scaling trains this model: Muon, RMSNorm, ReLU², the
  logit soft-cap. fp16 overflows above 65,504. The fp16 path was read,
  not run: no test puts a GPU under it.
- The memory arithmetic against a real card.
- That any model which fits a T4 can reach the G3 line.
- What the other three members' accounts show. That they are like the
  owner's is the owner's statement.
- How many T4-hours a free account really gets in a week.
- What an L4 reports as its memory.
- The unit rates, which are other people's measurements and have reportedly
  moved since October 2026.
- The cost of micro-batches of one to eight sequences.

## Related Docs

- [Roadmap](../ROADMAP.md): the L4 plan this re-examines.
- [SRS](../SRS.md): C-1, C-2, A-1, A-2, NFR-04, FR-RLY-11, FR-RLY-17,
  FR-ABL-01, OI-1.
- [The store check on Colab](2026-12-05-store-check-on-colab.md): the first
  session on Colab, the same day.
- [The G0 benchmark](../G0_BENCHMARK.md): what fills in the blanks.

Sources outside the project, read on 5 December 2026:

- [Colab's pricing page](https://colab.research.google.com/signup) and
  [Colab's FAQ](https://research.google.com/colaboratory/faq.html) (Google).
- [Colab GPUs: Features and Pricing](http://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/):
  memory, throughput, unit rates of March 2026, the 2.2× and 2.8× runs.
- [nanochat](https://github.com/karpathy/nanochat) and its
  [leaderboard notes](https://github.com/karpathy/nanochat/blob/master/dev/LEADERBOARD.md):
  depths, context length, data ratios, the 0.2565 line.
- [Colab compute units](https://fastero.com/blog/colab-compute-units): the
  July 2026 rates, the October reports, the 50 units for Plus.
- [Google AI Plans Now Unlock Colab GPU Priority](https://pasqualepillitteri.it/en/news/17594/colab-google-ai-plans-premium-gpu)
  and [Google AI Plans Now Include Colab Perks](https://www.androidheadlines.com/2026/09/google-ai-subscription-colab-perks-bundle.html):
  which plan reaches which GPU.
