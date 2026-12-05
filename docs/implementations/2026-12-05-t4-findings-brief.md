# Cassandra Enos on Colab T4s: findings and questions

5 December 2026 · the brief sent to an expert · no code changed

> **Status, later on 5 December 2026: partly superseded.** This is the
> brief as it was written for the owner to send to an expert, kept
> unchanged below. The owner's decisions
> in [the decision record](2026-12-05-paid-compute-decisions.md) supersede:
>
> - **"What changed" and "What is not decided".** The flagship is not
>   trained on free T4 runtimes. Compute is bought on one account, and
>   all three open points are decided.
> - **Finding 1, as a plan.** Gate runs use native bf16 on an L4 or an
>   A100. The fp16 path on a T4 is off the critical path. What was read
>   and tried there stays as a record.
> - **Finding 3's T4-hours and Finding 4's free-runtime rates and cost
>   table.** The budget is now 265 to 500 L4-hours and 450 to 970
>   compute units, both estimates. Method 2's 5.9 to 8.2 billion tokens
>   become 6.3 to 8.8 billion.
> - **"Relay training" on the project page.** With one account the relay
>   is crash recovery between sessions, not a way to pool accounts.
> - **Questions 1, 5, 6 and 7** are answered by the decisions. Questions
>   2 and 3 go to the shape probe. Question 4 no longer carries the
>   plan.
>
> **Still standing:** the two measurements, and Finding 2's memory
> estimates until the shape probe replaces them. Whether a unit balance
> makes the L4 selectable is still not known.
>
> This file is not written from the template: it is a document written
> to be sent, not a piece of work. The longer findings it was drawn from are
> in [2026-12-05-t4-only-replan.md](2026-12-05-t4-only-replan.md).

## Status, first

**Nothing has been trained on a GPU.** All of the project's software has run
only on a CPU with a tiny test model. Exactly two things below were measured,
both on a Colab T4 on 5 December 2026:

- PyTorch reports 15,637,086,208 bytes of memory (15.64 GB).
- `torch.cuda.is_bf16_supported(including_emulation=False)` is `False`.

Every other number is marked: **estimate** (our own memory arithmetic, never
compared with a GPU), **plan** (our roadmap, scaled from public 8×H100
records with a margin of 1.5 to 2), **Google** (Google's pages), or **third
party** (somebody else's page or measurement).

## The project in one page

- Four people train one dense, decoder-only language model from scratch on
  pooled Google Colab GPU time. The goal is a CORE score above 0.2565, the
  score of OpenAI's original 1.5B-parameter GPT-2 on nanochat's benchmark,
  and then a small chat model.
- The recipe follows the public modded-nanogpt and nanochat work; the code
  is our own. Rotary positions, RMSNorm, QK-norm, ReLU² MLPs, logits
  soft-capped as 15·tanh(x/15), width = 64 × depth. Muon trains the weight
  matrices and AdamW trains the embedding tables. Weights are fp32 and the
  forward pass runs under autocast. Stock PyTorch only: no custom kernels,
  no FP8.
- **Relay training.** A Colab session can end without warning, so one run
  is passed between accounts: each session resumes from the last verified
  checkpoint in a shared private store, trains, and publishes the next one.
  Built and tested on a CPU only.
- **Micro-batch.** The effective batch is 32 sequences, made by
  accumulating gradients over smaller micro-batches, each one forward and
  backward pass.
- The work is in gates, each with a pass line fixed beforehand:

| Gate | Model | Pass line | Planned L4-hours (plan) |
| --- | --- | --- | --- |
| G0 | depth 12, benchmark only | none: measures tokens per second and memory | about 1 per member |
| Relay test | depth 12 | a relayed run matches an uninterrupted one | 5 to 10 |
| G1 | depth 12, width 768, 277.9M parameters, context 1,024 | validation loss ≤ 3.28 on FineWeb | 3 to 6 |
| Ablations | depth 12 | none | 35 to 53 |
| G2 | depth 16, width 1,024, 458.6M, context 1,024 | validation loss ≤ 2.92 on FineWeb | 30 to 50 |
| G3 | the flagship: depth 24, width 1,536, 931.1M, 32,768-token vocabulary (provisional) | CORE > 0.2565 | 130 to 260 |
| G4 | chat fine-tuning of the flagship | a behaviour test | 10 to 25 |
| **Total** | | | **215 to 410** |

Parameter totals include five vocabulary-by-width tables: the token
embedding, three value-embedding tables and an untied output table. The
transformer blocks alone are 84.9M, 201.3M and 679.5M.

The plan was written for the L4: 22.5 GB and native bf16.

## What changed

Every member's Colab account is a free one with zero compute units. On the
one account we looked at, the runtime dialog offers a CPU and a T4; the L4,
A100 and H100 are greyed out. That the other three accounts are the same is
the project owner's statement.

## Finding 1: precision

A T4 has no native bf16 (measured). Our code would therefore train in fp16
with loss scaling. **That path has never run on any GPU.** What it does, by
reading our code and PyTorch 2.10's documentation:

- Weights stay fp32; the forward pass is autocast to fp16. A `GradScaler`
  scales the loss of each micro-batch and, after the last one, steps Muon,
  then AdamW, then updates the scale. Its state is saved in every checkpoint
  and restored.
- The scaler's step first unscales the gradients and skips the optimizer
  step when they hold an inf or a NaN. We do not count or log skipped
  steps, or the scale.
- **Muon's Newton-Schulz orthogonalisation takes its compute type from the
  run's precision, so on a T4 it would run in fp16.** The momentum-mixed
  update is cast to fp16 first and divided by its norm afterwards. The
  gradients are unscaled by then, and fp16's smallest normal number is
  6.1e-5. Tried on a laptop CPU, on a random 256×1,024
  matrix with five steps: fp16 and fp32 give the same result (cosine
  1.0000) while the elements are around 1e-5 or larger, 0.9998 at 1e-6,
  0.981 at 1e-7, and at 1e-8 the fp16 result is unrelated (0.157). How
  small the unscaled updates are in training is not known, and a GPU's
  fp16 arithmetic was not tried.
- ReLU² is `relu(x).square()`, which in fp16 overflows for an input above
  about 256. RMSNorm is `F.rms_norm`, also applied to queries and keys.
- There is no gradient clipping.

Our configs for the gates declare bf16 and refuse a T4 today. Only the
benchmark config lets a T4 compute in fp16. We have not tried bf16
emulated on a T4 and our code does not use it.

## Finding 2: memory

Our estimate counts 12 bytes per parameter for weights, gradients and
optimizer state (16 for the AdamW-trained tables), adds the activations of
each sequence, then 10% on top. It has never been compared with a GPU.
Every memory column below carries the 10%.
"Fits" is the largest micro-batch whose estimate is within the card: 15.64
GB for the T4 (measured), 22.5 GB for the L4 (third party).

| Model | Before any activation | Each sequence | At one sequence | Fits a T4 | Fits an L4 | Checkpoint |
| --- | --- | --- | --- | --- | --- | --- |
| G1, depth 12, context 1,024 | 4.52 GB | 1.21 GB | 5.72 GB | 9 | 14 | 3.00 GB |
| G2, depth 16, context 1,024 | 7.19 GB | 1.61 GB | 8.80 GB | 5 | 9 | 4.70 GB |
| Flagship, depth 24, context 1,024 | 13.40 GB | 2.54 GB | 15.93 GB | 0 | 3 | 8.46 GB |

A micro-batch must divide the batch of 32, so the usable sizes on a T4 are
8 for G1 and 4 for G2. In the flagship the five tables are 251.7M
parameters, about 4.4 GB of the 13.40.

The flagship's shape at other depths (all estimate):

| Depth | Parameters | Blocks only | T4, context 1,024 | T4, context 2,048 | L4, context 2,048 |
| --- | --- | --- | --- | --- | --- |
| 16 | 369.1M | 201.3M | 7 | 3 | 6 |
| 18 | 475.4M | 286.7M | 5 | 2 | 4 |
| 20 | 602.9M | 393.2M | 3 | 1 | 3 |
| 22 | 754.1M | 523.4M | 2 | 1 | 2 |
| 24 | 931.1M | 679.5M | 0 | 0 | 1 |
| 26 | 1,136.5M | 863.9M | 0 | 0 | 1 |

- Depth 24 at one sequence is estimated at 15.93 GB against 15.64 GB. That
  is inside the estimate's own 10% allowance, so the truth may be 0 or 1.
  Neither is a usable batch.
- The public record that defines G3 is at depth 24 and 26 with a context of
  2,048, on 8×H100 (third party: nanochat's leaderboard). Depth 24 is the
  smallest depth it shows crossing the line. Its notes call a longer-trained
  depth 22 "worse", with no number.
- So no model is known to us that both fits a T4 and reaches the G3 line.

## Finding 3: speed and hours

We have no tokens per second for any model on any GPU. Two outside figures
for how much faster an L4 is than a T4 (third party):

- 1.86×, from the cards' published fp16 throughput (121 against 65 TFLOPS).
- 2.2× at sequence length 512 and 2.8× at 1,024, from one author's
  fine-tuning runs. The model and precision are not named, and at 1,024 the
  T4 needed gradient checkpointing, so part of the 2.8 is memory.

**Method 1: scale the plan.** T4-hours = L4-hours × 1.86 to 2.8.

| Step | L4-hours (plan) | T4-hours |
| --- | --- | --- |
| Relay test | 5 to 10 | 9 to 28 |
| G1 | 3 to 6 | 6 to 17 |
| Ablations | 35 to 53 | 65 to 148 |
| G2 | 30 to 50 | 56 to 140 |
| G3 | 130 to 260 | 242 to 728 |
| G4 | 10 to 25 | 19 to 70 |
| **Total** | **215 to 410** | **400 to 1,148** |

The G3 row assumes a model that fits a T4 and reaches the line. Neither
ratio includes the cost of fp16 loss scaling or of micro-batches of one to
eight sequences.

**Method 2: tokens over speed.** Tokens to train = data ratio × parameters
in the blocks; hours = tokens ÷ (tokens per second × 3,600). nanochat's
depth-24 records used a ratio of 12 at first and 8.7 later (third party).
With 679.5M block parameters that is 5.9 to 8.2 billion tokens. We did not
check that nanochat counts the same parameters as our "blocks".

| T4 tokens per second | Hours for 5.9 billion | Hours for 8.2 billion |
| --- | --- | --- |
| 1,000 | 1,640 | 2,280 |
| 2,500 | 660 | 910 |
| 5,000 | 330 | 460 |

Method 1's 242 to 728 hours for G3 is the same as assuming 2,300 to 9,400
tokens per second on a T4 at flagship size.

## Finding 4: supply and cost

- On the free account we looked at, Colab said the runtime "may last up to
  3 hours 10 minutes" and showed no usage rate. The runtime was lost twice
  while nothing ran; one dialog gave the reason as "inactivity or reaching
  its maximum duration".
- Free use (Google): "very limited access to GPUs", notebooks at most 12
  hours, no background execution, and limits that are not published. Google
  states no allowance, so **the calendar cannot be computed.**
- What can be computed is the rate the plan would need, for 400 to 1,148
  T4-hours over four members:

| To finish in | Each member, T4-hours a week |
| --- | --- |
| 3 months | 8 to 22 |
| 6 months | 4 to 11 |
| 12 months | 2 to 6 |

- Paid (Google, as priced in Turkey): 100 compute units for ₺165.60, pay as
  you go or as Colab Pro each month; units expire after 90 days.
- Unit rates (third party, and reported to have moved since October 2026):
  T4 1.07 to 1.19 units an hour, L4 1.54 to 1.94.

| Route | Hours | Units | Cost at ₺165.60 per 100 |
| --- | --- | --- | --- |
| Everything on T4s | 400 to 1,148 | 430 to 1,370 | about ₺710 to ₺2,260 |
| Everything on L4s, as planned | 215 to 410 | 330 to 800 | about ₺550 to ₺1,320 |

- By these figures the same training takes 1.3 to 1.9 times the units on a
  T4. If a unit balance makes the L4 selectable, the L4 is the cheaper card
  as well as the one the flagship is estimated to fit.
- **Whether a unit balance makes the L4 selectable is not known.** Google's
  pricing page says a paid balance lets a user "upgrade to more powerful
  GPUs". The dialog on an account with no units names only the Google AI
  Ultra plan.

## What is not decided

- The roadmap is unchanged for now. These findings come to you first.
- The precision of runs on T4s. The engineer's recommendation was fp16 as
  the run's precision.
- When the flagship's real memory and speed on a T4 are measured. The
  decision so far is to keep the G3 line and to settle the depth, or the
  need for another card, from a measurement.

## Questions

1. **Precision on a T4.** Does this recipe train in fp16 with loss
   scaling: Muon on the matrices, AdamW on the embeddings, RMSNorm, QK-norm,
   ReLU² MLPs, the logit soft-cap, fp32 weights? Where would it overflow
   first, and what should we watch? Should Muon's orthogonalisation stay in
   fp32 on a T4? Should we log skipped steps and the scale? Is bf16
   emulated on a T4 worth considering at all?
2. **The flagship on 15.6 GB.** Depth 24 is estimated at 13.4 GB before any
   activation, about 4.4 GB of it the five embedding tables and their
   optimizer state. Is there a way to hold it on a T4 with stock PyTorch, or
   is a smaller depth trained for longer the realistic route to CORE >
   0.2565? Is there evidence either way for depth 20 or 22?
3. **Micro-batches of one to eight.** On a T4 the micro-batch would be 8
   for G1, 4 for G2 and 1 or 2 for a smaller flagship. What does
   accumulating 4 to 32 micro-batches cost in throughput against one
   large batch on this card?
4. **The T4-to-L4 ratio.** Is 1.86 to 2.8 a fair range for a transformer of
   200M to 900M parameters at a context of 1,024 to 2,048?
5. **Free runtimes as the only supply.** Is 400 to 1,148 T4-hours a
   realistic amount to gather from four free accounts, and over how long?
6. **Buying units.** If 100 units make an L4 selectable, is the L4 the
   better use of the same money, as the unit arithmetic says?
7. **What to measure first.** Our first GPU run would be a benchmark at
   depth 12 on a T4 in fp16, about an hour. Is there something cheaper or
   more telling to run before it?

## Sources

- Colab's pricing page: https://colab.research.google.com/signup
- Colab's FAQ: https://research.google.com/colaboratory/faq.html
- Colab GPUs, features and pricing (memory, throughput, unit rates, the
  2.2× and 2.8× runs): http://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/
- nanochat and its leaderboard notes (depths, context, data ratios, the
  0.2565 line): https://github.com/karpathy/nanochat and
  https://github.com/karpathy/nanochat/blob/master/dev/LEADERBOARD.md
- modded-nanogpt (the G1 and G2 lines): https://github.com/KellerJordan/modded-nanogpt
- Colab compute units (later unit rates): https://fastero.com/blog/colab-compute-units
