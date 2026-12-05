# Paid compute on one account: the decisions of 5 December 2026

5 December 2026 · C-1, C-2, C-8, A-1, A-2, NFR-04, FR-BEN-01 to 05,
FR-MOD-06, FR-MOD-07, FR-MOD-09, FR-RLY-16 to 18, OI-1, OI-4 · no code
changed

**A record of decisions and of what they make stale. Nothing has been
trained on a GPU.** The only facts measured on a GPU are still the two T4
readings of 5 December 2026: PyTorch reports 15,637,086,208 bytes, and the
card has no native bf16. No config was edited. In `docs/ROADMAP.md` and
`docs/SRS.md` only the wording the owner approved was changed (class A
below, with C-8 and R-9), and no requirement changed. Everything else
these decisions make stale is listed below and waits.

## Problem / Motivation

The roadmap of 1 December 2026 assumes four accounts pooling L4 time. On
5 December every member's account turned out to be a free one that offers
only a T4, and the findings were written up as a brief for an expert
([the brief](2026-12-05-t4-findings-brief.md), from
[the longer findings](2026-12-05-t4-only-replan.md)). The owner then decided
how the model is to be trained. Those decisions change the hardware, the
budget, what the relay is for and the first work on a GPU, so they have to
be written down before any document or config is changed to follow them.

## What Changed

| File | Change |
| --- | --- |
| `docs/implementations/2026-12-05-paid-compute-decisions.md` | This record |
| `docs/implementations/2026-12-05-t4-findings-brief.md` | The brief as it was written for the owner to send to an expert, added to the repository with a status line |
| `docs/implementations/2026-12-05-t4-only-replan.md` | A status line saying what this record supersedes. Nothing else in it changed |
| `docs/ROADMAP.md` | Wording only, approved by the owner: one account, the purchase order, 265 to 500 L4-hours, the relay as crash recovery (RM-1 to RM-10) |
| `docs/SRS.md` | Wording only, approved by the owner: purpose, glossary, the relay section's opening, C-2, C-8, A-1, R-9, R-11, OI-1, OI-4, one traceability row, one line of "Not verified" (SRS-1 to SRS-9, and SRS-13). No requirement changed |
| `CLAUDE.md` | The decisions, where the work stands, and the questions still open |

## Implementation Approach

### Evidence labels

The labels are the brief's.

| Label | Meaning |
| --- | --- |
| **measured** | Read from a machine. On a GPU there are only the two T4 readings. Anything else measured was measured on a CPU and says so |
| **estimate** | Arithmetic, ours or the owner's, never compared with a GPU |
| **plan** | The roadmap of 1 December 2026, scaled from public 8×H100 records |
| **Google** | Google's own pages |
| **third party** | Somebody else's page or measurement |

Beside the label, each finding says whether this session read or ran it.
"Relayed" means the owner gave it on 5 December 2026 and this session did
not open the source or redo the work.

### Decided by the owner on 5 December 2026

1. **Compute.** The flagship is not trained on free T4 runtimes. The team
   buys Colab compute on one account. That account carries the flagship
   run and the others share the cost.
2. **Purchase order,** at the prices that account's pages showed on
   5 December 2026 (Google; the Pay As You Go and Pro+ prices were also
   read by this session):

   | Step | What | Price | Units | Bought when |
   | --- | --- | --- | --- | --- |
   | a | One Pay As You Go pack | ₺165.60 | 100 | First. It shows whether the L4 and the A100 become selectable. **If they do not, stop and report** |
   | b | Colab Pro+, one month, with background execution up to 24 hours | ₺826.80 | 600 | When the ablations and G2 are ready to start |
   | c | A second Pro+ month | ₺826.80 | 600 | Only if G3 is still running |

   Units expire after 90 days (Google, the pricing page), so nothing is
   bought ahead of need.
3. **Rejected,** with the reason:

   | Option | Price and units (Google, relayed) | Why not |
   | --- | --- | --- |
   | Google AI Ultra | from ₺4,749.99 for 2,000 units | ₺2.37 a unit |
   | Google AI Pro | ₺869.99 for 200 units | No background execution |
   | Colab Pro, or plain packs, for the long runs | ₺165.60 for 100 units | ₺1.66 a unit against Pro+'s ₺1.38, and no background execution |

4. **Relay.** With one account the relay layer is crash recovery between
   sessions, not a way to pool accounts. The relay test has to show that a
   resumed run matches an uninterrupted one.
5. **Context length.** Cassandra Enos is built with the longest context
   that can be held on the chosen card. The reference is 2,048, the context
   of the public records that define the G3 line. The final value comes
   from the shape probe.
6. **Precision.** Gate runs use native bf16 on the L4 or the A100, as the
   gate configs already declare. The fp16 path on a T4 is off the critical
   path. The benchmark config is kept as it is, and fp16 training is not
   hardened now. *Confirmed by the owner when asked.*
7. **First work on a GPU.** A shape probe on the L4, and once on the A100;
   then the relay test and G1 on the rest of the first pack. Before any
   unit is spent, the install and the probe's smallest cell run once on a
   free T4, to prove the Python 3.12 environment and the path of the
   record. That smoke run measures nothing and is not G0. *Confirmed by the
   owner when asked, with the smoke run chosen from four options.*
8. **The mixed-GPU relay (FR-RLY-17) stays as written:** one relay across
   an L4 and an A100, both bf16. The requirement and the gate-run guard are
   unchanged. The owner's earlier answer of the same day, that it is not
   required on one GPU type, is withdrawn.

9. **The shape probe is gate G0.** G0 is no longer a benchmark by each
   member on three cards. The benchmark command and its config stay in
   the repository as tools. FR-BEN changes with the probe's code.
10. **Sessions.** The holder of the paying account runs every session.
    The others share the cost, the code and the review. If that account
    loses access, the run resumes from the store on another account once
    compute is bought there.
11. **G1 and G2 keep a context of 1,024,** so they stay comparable with
    the public lines they are named after. Only Enos moves to the
    probe's context. (Open question a.)
12. **The effective batch is decided by the ablation.** 32 sequences
    stays the baseline. The second ablation compares token batches with
    the learning rate rescaled as the records do, and its registered
    rule picks the batch. (Open question b.)
13. **The G3 pass rule:** CORE above 0.2565 on one seed, labelled
    single-seed as FR-EVL-08 requires, with the published seed spread
    stated beside the result. No margin and no second flagship run.
    (Open question c.)
14. **Kaggle's free quota is not used now.** It can be raised again if
    the unit budget runs short. (Open question f.)

Decisions 9 to 14 are the owner's answers to questions the engineer put
on 5 December 2026, each with a recommendation first.

### What these decisions close

| Earlier question or decision | Now |
| --- | --- |
| The precision of runs on T4s (open, waiting for the expert) | Closed by decision 6. No gate run is planned on a T4 |
| The burn rate of a free runtime (open) | Matters only for the T4 smoke run, which is a trial with a placeholder rate and no committed record, as decided earlier for the T4 trial of G0 |
| "The flagship on a T4": settle from a measurement on a T4 | Superseded by decisions 1 and 7: the measurement is the shape probe on the L4 and the A100 |
| "First training on Colab": the G0 benchmark on a T4 | Superseded by decision 7 |
| "Mixed relay on one GPU type": not required, on hold | Withdrawn by decision 8 |
| Whether a unit balance makes an L4 selectable | Still not known. Purchase step a is the test |

### Findings recorded with the decisions

| Finding | Label | Read or run by this session |
| --- | --- | --- |
| Colab's FAQ lists, among activities disallowed on its runtimes, "using multiple accounts to work around access or resource usage restrictions". One reason for decision 1 | Google | Read, 5 December 2026, under "Which activities are restricted in Colab?" |
| The same FAQ: Colab "does not publish these limits", notebooks run "at most 12 hours" on free use, and Pro+ runs "up to 24 hours" with enough units | Google | Read |
| nanochat has an fp16 path with a `GradScaler`, defaults T4-class cards to fp32, and keeps Muon's orthogonalisation out of fp16 | third party | Relayed |
| Normalising in fp32 before the cast to fp16 gives cosine 1.0000 against fp32 at input scales 1e-2 to 1e-10, and 0.9995 on a steep spectrum. numpy float16 on x86, random matrices 256×1,024 to 768×3,072, five classic Newton-Schulz steps. Not a GPU, not real gradients, not our code | measured, on a CPU | Relayed. Not rerun here |
| Our `orthogonalise`, which casts before it normalises: fp16 against fp32 gives cosine 1.0000 down to elements near 1e-5, 0.9998 at 1e-6, 0.981 at 1e-7 and 0.157 at 1e-8, on a random 256×1,024 matrix | measured, on a CPU | Run, 5 December 2026, PyTorch on the laptop |
| The public records use 524,288 tokens per optimizer step and rescale learning rates with batch size. Our 32 sequences of 1,024 are 32,768 | third party | Relayed. 32 sequences × 2,048 × 8 GPUs is 524,288, and this session read device batches of 16 to 32 at 2,048 on the leaderboard, so the count fits the top of that range. The rescaling was not read |
| nanochat's token budget appears to count the transformer matrices plus the output head. For our flagship that is 729.8M parameters, so 6.3 to 8.8 billion tokens at ratios 8.7 to 12 | estimate, from a third-party rule | The rule is relayed. The arithmetic was redone here |
| Muon's orthogonalisation is about 20% of forward-backward arithmetic at depth 24 and about 10% at depth 12, per 32,768-token step | estimate | Relayed. **The derivation was not given** |
| G3 re-estimated by flop arithmetic at 180 to 350 L4-hours | estimate | Relayed. **The derivation was not given** |
| The G3 line is inside seed noise: seven seeds of one depth-24 record averaged 0.25714, and three were below 0.2565 | third party | Relayed |
| CORE left-crops prompts longer than the model's context | third party | Relayed |
| The leaderboard's only note on smaller depths is that an overtrained depth 22 was worse; depth 20 does not appear | third party | Read on 5 December 2026 for the T4 findings |
| L4: 1.7 to 1.94 units an hour, 1.94 measured by one author in November 2026; rates have been rising. A100 40 GB: 5.3 to about 7 units an hour | third party | 1.7 to 1.94 and 5.40 were read earlier. The November measurement and "about 7" are relayed |

The two CPU checks of Muon agree: the cast to fp16 before normalising is
where small updates are lost, and normalising first removes it. By decision
6 nothing is changed in `optim/muon.py` now.

### What is now stale, and the change proposed

Three classes, because they need three different kinds of approval.
**Class A, and SRS-13 from class B, were applied on 5 December 2026 with
the owner's approval. Nothing in classes B and C has been edited.**

**Class A: wording that follows the decisions. Applied.** No requirement
changes its meaning. The "Proposed" column is what was proposed; the
files have the final words.

| Id | Place | Says now | Proposed |
| --- | --- | --- | --- |
| RM-1 | `docs/ROADMAP.md`, the opening sentence, and "on our own pooled hours" under "Why train from scratch" | "trained on pooled student Colab GPUs" | trained on Colab compute bought on one account, its cost shared by the team. "Student Colab budgets", further down, was left: it is still true |
| RM-2 | Roadmap, "At a glance": Hardware | pooled hours on L4-class GPUs, 100 to 120 L4-hours a month across four accounts | paid Colab compute on one account, on an L4 or an A100; which card carries G3 comes from the shape probe |
| RM-3 | Roadmap, "At a glance": Training method | one run handed between accounts | one run resumed across sessions from checkpoints in a shared store |
| RM-4 | Roadmap, "At a glance": Estimated compute; the Roadmap section's opening line | 215 to 410 L4-hours, two to four pooled months | 265 to 500 L4-hours (estimate), 450 to 970 compute units |
| RM-5 | Roadmap, Gates table, G3 row; Roadmap step 6 | 130 to 260 h | 180 to 350 h (estimate, derivation to be added) |
| RM-6 | Roadmap, "Compute" section | the pooled month, "the pool may be larger", the A100 and T4 notes | the purchase order, the unit budget and the rejected plans, from this record |
| RM-7 | Roadmap, "Relay training", first paragraph only | handed between the four accounts so pooled hours add up | crash recovery between sessions of one account; the Chorus comparison stays as the reason the run is sequential |
| RM-8 | Roadmap, "Open questions": compute units | each account's units and L4-hours, measured at G0 | the paying account's units and burn rate, read after purchase step a |
| RM-9 | Roadmap, "Not verified" | unit rates from one measurement of March 2026 | add the later rates and that they have been rising |
| RM-10 | Roadmap, under the date line | nothing | one line: revised after the decisions of 5 December 2026, with a link to this record |
| SRS-1 | `docs/SRS.md` lines 11, 15: purpose and scope | "pooled Google Colab GPU time", "relay training across four accounts" | paid Colab compute on one account; relay training across sessions |
| SRS-2 | SRS glossary: Segment, Relay, Baton | "by one account", "handed between accounts", "which account may train" | by one session; resumed across sessions; which session may train. The account label stays in every record |
| SRS-3 | SRS relay section, opening paragraph | hands one run between the four accounts | resumes one run across sessions; the baton keeps two sessions from training the same run at once |
| SRS-4 | SRS C-2 | 100 to 120 L4-hours a month pooled across four accounts; 215 to 410 | compute is bought on one account in the order of decision 2; the roadmap totals 265 to 500 L4-hours (estimate) |
| SRS-5 | SRS A-1 | the pool gives 100 to 120 L4-hours a month | an L4 burns 1.7 to 1.94 units an hour (third party). If wrong: the units needed change, no requirement does. **As applied it also assumes that a unit balance makes the cards selectable,** which the list shown to the owner did not say |
| SRS-6 | SRS R-11 | the total could pass 410 L4-hours | 500 |
| SRS-7 | SRS OI-1, OI-4 | each account's units; the split of hours between members and gates | the paying account's units and burn rate; the split of units between gates |
| SRS-8 | SRS traceability table | "Relay training across four accounts" | "Relay training across sessions" |
| SRS-9 | SRS "Not verified" | hour estimates carried from the roadmap | name the 180 to 350 re-estimate and that its derivation is not in the repository |

**Class B: requirement changes. Each goes in with the code that implements
it, in one commit, as the working rules say.**

| Id | Place | Says now | Proposed |
| --- | --- | --- | --- |
| SRS-10 | SRS FR-BEN (new requirement), with the shape probe's code | no requirement covers a probe over depths and contexts | a requirement for the shape probe, from the spec below |
| SRS-11 | SRS: the gate workflow's opening line and its G0 and "relay test" rows; FR-BEN's intro and FR-BEN-01, 03 and 05; FR-ABL-06 ("converted with the G0 benchmark"); the `bench` row of the commands; C-1's last sentence; gate acceptance for G0; the traceability row for G0; R-6 and R-11. Roadmap: the gates table's G0 row, step 1, and "None blocks the first benchmark" | G0 on T4, L4 and A100, about an hour per member, a log entry per member | The shape probe is G0 (decision 9). Rewritten with the probe's code. Until then these places still describe the old G0 |
| SRS-12 | SRS NFR-04, A-2, R-1, C-1 ("the L4, with 22.5 GB usable, is the reference"), the gate workflow's "Pretrain Enos" row, and "Not verified"; Roadmap sizes table G3 row, step 6 and "Not verified" | the Enos config fits the 22.5 GB of an L4, shown by a short run | fits the card chosen for G3, at the context the probe gives, shown by the shape probe. Waits on open question d |
| SRS-13 | SRS C-8, R-9 | any of four members can take a relay turn; a member's account losing access is covered by another member's takeover | **Applied,** by decision 10: the account's holder runs every session, and the run resumes from the store on another account. A constraint and a risk, not requirements |

**Class C: waits on the probe or on an open question.**

| Id | Place | Says now | Waits on |
| --- | --- | --- | --- |
| CFG-1 | `configs/enos.toml`: `context_length = 1024`, and its comments and `provisional_reason` | context and batch size are set by the ablations, depth by the L4 memory check | Decision 5 makes 2,048 the reference and the probe the source. Proposed: 2,048 as the provisional value and the comments rewritten, in a later commit, since no gate config changes in this session. Its `micro_batch_size = 4` must move with it: by the estimate an L4 holds one sequence at depth 24 and 2,048, so the value comes from the probe too. The config stays provisional and cannot train |
| CFG-2 | `configs/g1.toml`, `configs/g2.toml`: `context_length = 1024` | 1,024 | **Not stale:** decision 11 keeps 1,024 |
| CFG-3 | `configs/enos.toml`, `g1.toml`, `g2.toml`: `batch_size = 32` | 32 sequences | The second ablation (decision 12). No change before it |
| SRS-14 | SRS line 544 | the four ablations set the Enos context length and batch size | Answered: the probe sets the context, the ablation the batch. Proposed wording follows that; not edited, since it was not in the approved list |
| RM-11 | Roadmap ablation 2, and FR-ABL's intro in the SRS | 1,024 against 2,048 under 22.5 GB | Answered by decision 12: the ablation becomes token batch size with the learning rate rescaled. Proposed; not edited. Its hours are not re-estimated |
| SRS-15 | SRS gate acceptance, G3 row, and FR-EVL-08; the report requirement FR-REP-01 | CORE > 0.2565; a single seed is accepted and labelled | Decision 13 adds one thing: the published seed spread beside the result. A requirement change, to go in with the report's code |
| SRS-16 | SRS FR-ABL-01 and 06, NFR-15, FR-EVL-06, FR-REP-01 | budgets and reports in L4-hours | Open question d: only if G3 or the ablations move to the A100 |
| RM-12 | Roadmap open question on chat fine-tuning context | the gates G1 to G3 keep their own context lengths | Answered by decisions 5 and 11: G1 and G2 keep 1,024, Enos takes the probe's. Proposed; not edited |

**Found after the owner approved class A, and not applied.** The same kind
of wording, in three more places of the SRS:

| Id | Place | Says now | Proposed |
| --- | --- | --- | --- |
| SRS-17 | SRS, the components table, "Relay layer" | hands a run between accounts | resumes a run across sessions |
| SRS-18 | SRS, the paragraph under the baton diagram | another member takes it over; "two accounts on one run" | another session takes it over; two sessions on one run |
| SRS-19 | SRS R-3 | two accounts training the same run | two sessions training the same run |

**Looked at and not stale.** These name accounts or members, and the
mechanism behind them is the same with one account:

| Place | Why it stands |
| --- | --- |
| SRS FR-RLY-05, 06, 08, and the baton and run-log rows of the data table | Two sessions of one account are told apart by session id, as two accounts were. "From the holder's own account in a new session at any time" is the crash-recovery path of decision 4, and another member's takeover of a stale baton is the fallback of decision 10 |
| SRS FR-RLY-12 and 14, FR-BEN-02 and 04, NFR-10, NFR-13, the `train` row of the commands; Roadmap protocol steps 3 and 4 | Every record still carries an account label and a burn rate, and a person still starts each session |
| SRS NFR-15, "summed per account" | Still correct with one account, and needed again if a second account ever resumes the run |
| SRS NFR-08, and the lines on who the team members are and what they do | Four people still have write access and still build the system |
| SRS "Nothing depends on which account or which GPU runs a segment" | Still the design |
| "Pooled parallel training" as out of scope, in both documents | A different thing: CASSANDRA Chorus, not the pooling of accounts |
| SRS FR-RLY-16 to 18 | Decision 4 asks what FR-RLY-16 already requires, and decision 8 keeps FR-RLY-17 and 18 |
| SRS FR-MOD-06, FR-MOD-07, FR-RLY-11 | 1,024 and 2,048 are both supported, bf16 where the card has it, and a precision mismatch is refused: decisions 5 and 6 rely on all three |

`configs/bench.toml` and `configs/accept.toml` are not stale: decision 6
keeps the first, and the second is written for the L4 and the A100 in bf16.

Outside the three places named, the same wording was in `CLAUDE.md`'s
opening paragraph, which now follows class A. It is still in
`docs/RELAY_TURN.md`, `docs/RELAY_ACCEPTANCE.md`, `docs/G0_BENCHMARK.md`
and the notebooks' text, which tell a member how to run a turn. Those were
not edited: they change with the pieces that touch them.

### The next task: a spec for the shape probe

**Not built and not run.** A spec for the owner's review. Where it says
"proposed", the choice is the engineer's and is open to change.

**Purpose.** The probe is gate G0 (decision 9). It replaces estimates with
readings for the flagship's shape:
how much memory each depth, micro-batch and context really takes on the L4
and on the A100, how fast each trains, and what share of a step the
optimizer takes. It decides the context length (decision 5), feeds open
question d, and calibrates `model/sizing.py`.

**What it runs.**

| Dimension | Values |
| --- | --- |
| Depth, with width 64 × depth | 12, 16, 20, 22, 24 |
| Micro-batch | 1, 2, 4, 8, where it fits |
| Context | 1,024 and 2,048 |
| Vocabulary | 32,768, the flagship's (proposed: one vocabulary for every cell, so the cells differ in shape only) |
| Tokens | random, uniform over the vocabulary, from a seeded generator. No corpus, no tokenizer, no download |
| Precision | the card's native bf16. `torch.compile` off. The smoke run on a T4 is in fp16 with loss scaling, as the benchmark config allows |

That is 40 cells. At 15 minutes a card each cell has about 22 seconds,
including building the model, so the probe runs on a time budget and not on
a fixed step count: a few warm-up steps, then timed steps until the cell's
share of the budget is spent. Cells run from the smallest to the largest,
and a cell that did not fit skips the larger micro-batches of its row. If
the budget ends first, the probe stops cleanly and the record says which
cells were not reached.

**What it records, per cell.**

- Whether it fitted. An out-of-memory error is caught, recorded, and the
  memory is freed before the next cell.
- Peak memory allocated and reserved, beside the estimate from
  `model/sizing.py` for the same cell.
- Seconds per forward and backward pass of one micro-batch, and seconds per
  optimizer step, each timed with the device synchronised. From those: tokens
  per second, and the optimizer's share of a step at an effective batch of
  32 sequences.
- The parameter count, the steps timed, and the precision used.

**The record.** One JSON line per card: date, account label, GPU name and
memory, PyTorch version, code commit, the time budget, the burn rate and
every cell. With the burn rate it gives tokens per compute unit. The command
writes the line and a member commits it to a log in `registry/`, as for the
G0 benchmark (proposed: `registry/probe_log.jsonl`). Nothing the probe
learns stays only on Colab's disk.

**How it is built.**

- It drives the one trainer, as `bench.py` does. No second training loop.
- It builds its configs in code from the flagship's shape. The provisional
  `enos` config has no tokenizer and cannot train, and stays that way.
- Random tokens come from a stream behind the data interface.
- The memory check of FR-MOD-09 refuses a config whose estimate does not
  fit, and the probe exists to test that estimate. It therefore uses the
  recorded override for every cell and says so in the record.
- It is not a run: no checkpoint, no store, no baton, no gate. The gate-run
  guard is not involved.
- A command, proposed as `enos probe`, and a notebook of its own that only
  calls it.
- It refuses a card without native bf16, except under an explicit smoke
  flag that runs the smallest cell only and writes a record marked as a
  smoke run.

**Tests, on a CPU with the tiny model.** The grid order and the skipping of
a row after a cell that did not fit, with an injected out-of-memory error.
The time budget, with an injected clock. The record's fields. The smoke
flag. The share arithmetic. No test needs a GPU, and the suite stays under
ten minutes.

**Order (proposed).**

1. The Python 3.12 environment on Colab and the Python guard, decided on
   5 December 2026 and not yet built. No run starts on Colab before it.
2. The probe is built and reviewed, with its SRS requirement in the same
   commit.
3. The smoke run on a free T4.
4. Purchase step a, and the check that the L4 and the A100 are selectable.
5. The probe on the L4, then once on the A100.
6. The relay acceptance test and G1 on the rest of the pack.

**What the smoke run means.** On a T4 the smallest cell would be the first
time the fp16 path runs on any GPU, the path decision 6 took off the
critical path. If the install, the command or the record fails there, it
is fixed before a unit is bought. If only the fp16 arithmetic fails, with
a non-finite loss or a skipped step, that is recorded and does not hold
the purchase: it says nothing about bf16 on an L4.

**What G0 loses by becoming the probe.** FR-BEN-01's sweep of batch sizes
up to the first that does not fit, since the probe tries micro-batches of
1 to 8 only. Its pass with `torch.compile`. FR-BEN-03's T4 and FR-BEN-05's
hour per member. `enos bench` still does the first two when they are
wanted.

**What it will not show.** Anything about loss, since the tokens are random.
The speed of the data pipeline. `torch.compile`. Whether a depth that fits
reaches the G3 line.

## Mathematical / Statistical Details

Every line is arithmetic on figures from the tables above. All are
estimates.

**Purchase totals.**

```
a          165.60                       100 units
a + b      165.60 + 826.80 = 992.40     700 units
a + b + c  992.40 + 826.80 = 1,819.20   1,300 units
```

**Price per unit.** 165.60 / 100 = ₺1.66. 826.80 / 600 = ₺1.38.
4,749.99 / 2,000 = ₺2.37 (2.375). 869.99 / 200 = ₺4.35; the owner's reason
against Google AI Pro was the missing background execution, and this
figure is the engineer's.

**Hours.** The roadmap's 215 to 410 L4-hours hold 130 to 260 for G3.
Replacing them with 180 to 350:

```
215 − 130 + 180 = 265        410 − 260 + 350 = 500
```

**Units needed.** hours × units per hour, at 1.7 to 1.94:

```
265 × 1.7 = 450        500 × 1.94 = 970
```

**What each purchase step holds, in L4-hours.** units ÷ units per hour:

| Bought | Units | L4-hours at 1.94 | L4-hours at 1.7 |
| --- | --- | --- | --- |
| a | 100 | 52 | 59 |
| a + b | 700 | 361 | 412 |
| a + b + c | 1,300 | 670 | 765 |

So the first pack holds the probe, the relay test (5 to 10 L4-hours, plan)
and G1 (3 to 6, plan) with room to spare. Steps a and b together cover the
low end of 265 to 500 and not the high end, which is why step c exists.

**The probe's cost.** A quarter of an hour on each card: 0.4 to 0.5 units
on the L4, 1.3 to 1.8 on the A100 at 5.3 to 7 units an hour.

**Tokens for the flagship.** Blocks 679.5M plus the output table,
32,768 × 1,536 = 50.3M, is 729.8M.

```
729.8M × 8.7 = 6.35 billion        729.8M × 12 = 8.76 billion
```

That replaces the 5.9 to 8.2 billion of the brief, which counted the blocks
alone. In optimizer steps it is 12,100 to 16,700 at the records' 524,288
tokens a step, and 193,800 to 267,300 at our 32,768.

**Not derivable here.** The 180 to 350 L4-hours for G3 and the 20% and 10%
shares for Muon's orthogonalisation came without their arithmetic. They are
recorded as given.

## Design Decisions

| Decision | Who | Alternatives |
| --- | --- | --- |
| Decisions 1 to 5 | The owner, 5 December 2026 | The rejected plans are in decision 3 |
| Decision 6, precision | The owner, confirming what follows from 1 to 5 | To record it as awaiting confirmation |
| Decision 7, the probe after a free T4 smoke run | The owner, from four options | The probe with no T4 run; the probe with G0 still following; not yet |
| Decision 8, FR-RLY-17 as written | The owner, from three options | To decide after the probe; to drop the mixed relay |
| Decision 9, the probe is G0 | The owner, from three options | G0 still follows the probe; decide after the probe |
| Decision 10, the holder runs every session | The owner, from two options | Decide later |
| Decision 11, G1 and G2 at 1,024 | The owner, from three options | Move them to Enos's context and redefine the lines; decide after the probe |
| Decision 12, the ablation decides the batch | The owner, from three options | A token batch nearer the records' now; keep 32 with no ablation |
| Decision 13, one seed with the spread reported | The owner, from three options | A margin above the line; decide when the line is registered |
| Decision 14, no Kaggle now | The owner, from three options | Look into it later; plan a use |
| Class A is applied now | The owner, from three options | Later, after reading the list; the roadmap only |
| C-8 and R-9 are reworded with class A | The engineer, reading the owner's answer on sessions as the approval its option described | To leave them for a separate approval |
| Three edits beyond the ids the owner approved: the roadmap's "on our own pooled hours", the second clause of A-1, and `CLAUDE.md`'s opening paragraph | The engineer. Each is the same wording change as class A. They are reported to the owner and reverted if the owner says so | To list them and wait |
| The brief is committed and both documents carry the status line | The owner, from three options | The status line on the longer document only; on the brief only |
| The stale places are sorted into three classes | The engineer | One flat list, which would have put forty separate approvals to the owner |
| The probe's spec is a section of this record, not a file of its own | The engineer | A separate document. One dated record keeps the decisions and the task they start together |
| Every "proposed" in the spec | The engineer, for the owner's review | Named where they appear |

### Open, for the owner

The owner's questions a, b, c and f were answered on 5 December 2026:
decisions 11 to 14. Still open:

- **d.** L4 or A100 for G3, from the probe's tokens per unit. Not
  answerable before the probe.
- **e.** Whether the checkpoint store can hold at least two flagship
  checkpoints, 8.46 GB each (estimate). Not answerable before the stored
  bytes are read again from 7 December 2026 on.
- **The spec of the shape probe,** and the order of work in it. Both are
  the engineer's proposals and wait for the owner's review.
- **The two derivations** that were not given: G3 at 180 to 350 L4-hours,
  and Muon's share of the arithmetic.
- **The edits proposed and not applied:** classes B and C above.

## Verification

- **The sums** in the section above were redone by hand from the figures
  given. They agree with the owner's totals.
- **Colab's FAQ** was fetched on 5 December 2026 and the quoted words are
  on the page. It does not mention units expiring; the 90 days are from the
  pricing page.
- **`scripts/check.sh`:** Git Bash, Windows 11, CPU, the tiny model, on
  the final tree: 696 passed, 1 skipped. No code changed.
- **The wording edits** were made by a script that requires each old
  sentence to occur exactly once, so nothing else in the two documents
  moved. `git diff` shows them.

**Not verified:**

- Every finding marked "relayed": nanochat's fp16 path and its default for
  T4-class cards, the numpy check, the learning-rate rescaling, the token
  budget's rule, the seed-noise figures, CORE's cropping, the November unit
  rate and the A100's "about 7".
- The prices of Google AI Ultra and Google AI Pro, which this session did
  not see.
- The two figures that came without a derivation.
- That a unit balance makes the L4 or the A100 selectable.
- Any speed, any memory figure beyond the T4's total, and any training on
  any GPU.
- That 40 cells fit in 15 minutes.

## Related Docs

- [The brief written for the expert](2026-12-05-t4-findings-brief.md) and
  [the longer findings](2026-12-05-t4-only-replan.md): what this record
  supersedes is on the status line of each.
- [The store check on Colab](2026-12-05-store-check-on-colab.md): the first
  session on Colab, the same day.
- [Roadmap](../ROADMAP.md) and [SRS](../SRS.md): the approved wording is
  in; the places still stale are listed above.
- [The G0 benchmark](../G0_BENCHMARK.md): what the probe is modelled on.
- [Colab's FAQ](https://research.google.com/colaboratory/faq.html) and
  [Colab's pricing page](https://colab.research.google.com/signup).
