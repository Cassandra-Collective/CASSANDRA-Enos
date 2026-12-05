# The expert's answer after G0, and what was checked of it

5 December 2026 · FR-RLY-17, FR-RLY-18, FR-MOD-09, NFR-04, FR-BEN-06 to
FR-BEN-11, OI-4 · no code changed

**Nothing in this record is a decision.** The owner sent
[the brief](2026-12-05-g0-findings-brief.md) to an expert and brought the
answer back the same day. This record keeps what the expert said, what an
AI session could check of it, and where it meets a decision or a requirement
of ours. The decisions that follow are the owner's and are recorded in
`CLAUDE.md` as they are made.

Labels: **relayed** is the expert's statement, not checked here. **Checked**
says how. **Measured** figures are from the L4 session of 5 December 2026
(NVIDIA L4, bf16, PyTorch 2.10.0+cu128), as in
[the G0 report](2026-12-05-g0-report.md).

## Problem / Motivation

G0 left one blocker and several open choices. The blocker: Colab gave no
A100, and by our own rule no gate run starts without a relay across an L4
and an A100. The choices: the card and the budget for G3, the context of
Enos, `torch.compile`, the cost of checkpoints and validation, and the
memory check that passed two configurations which then ran out of memory.

## What Changed

| File | Change |
| --- | --- |
| `docs/implementations/2026-12-05-expert-answer-after-g0.md` | This record |
| `CLAUDE.md` | Points here, and lists the decisions now put to the owner |

## Implementation Approach

What the expert answered, in the brief's order, with what was checked.

### The A100

| Answer (relayed) | Checked here |
| --- | --- |
| The failure looks like a shortage across Colab, not something about the account. Since about 20 November 2026 more than 30 reports on Colab's tracker describe paid accounts asking for an A100, L4 or G4 and getting a slower card or none | Two of the three reports cited were read on 5 December 2026 and say what the expert says: issue 6284 (a Pro subscriber told "The selected GPU type is not available. You are connected to an L4") and issue 6311 (a Pay As You Go account: about 15 minutes of connecting, then a T4; one session at a time). The count of 30 was not checked |
| A Pro+ subscriber with 473 units could not get these cards either, so a subscription is no guarantee | **Not confirmed.** The report cited, issue 6289, as far as it was read, is from a Google AI Pro subscriber whose units fell to 0. It may be a different report |
| The fallback is sometimes announced and sometimes not, and there is no way to tell before connecting. Make the notebook's first cell read the card's name and stop if it is not the one asked for | The probe already picks its plan from the card it finds, and stops on a card it has no plan for. It does not yet stop when the card is merely not the one the owner chose |
| Our first try is not evidence: the L4 session was still alive, and accounts with only a pack are reported to be limited to one session. We have had one clean try | Agrees with what the report recorded about the first try, and with issue 6311 on the limit |
| Pro+ lists priority for premium GPUs and plain Pro does not. Do not subscribe to get an A100 | Not checked |
| No A100 rate newer than early November 2026, about 7 units an hour; 7.5 to 10 if it rose as the L4's did. Nobody else reports 2.73 for an L4 | Not checked |
| The L4's 56.9 GB of host memory may be a high-memory shape. If the dialog has no "High-RAM" switch, 2.73 is simply the rate | The dialog as seen on 5 December 2026 had three controls: runtime type, hardware accelerator, runtime version. No such switch |
| An A100 would reach 3 to 5 times the L4's speed for the flagship, 15,000 to 24,000 tokens a second (estimate). Probably equal or better per unit, clearly better per hour. Try it for one minute at the start of each session and never wait on it | The arithmetic was redone: 6 operations per parameter per token × 729.8M is 4.38 billion; at 4,847 tokens a second that is 21.2 trillion a second, 17.5% of 121; 312 ÷ 121 is 2.58, so 12,500 tokens a second at the same fraction. The peak figures themselves are relayed |
| The "G4 GPU" is an NVIDIA RTX PRO 6000 of the Blackwell generation: 96 GB, native bf16. One author measured 10.05 units an hour. It should hold micro-batch 8 of the flagship at context 2,048 and run 4 to 7 times the L4's speed (estimates). It is the best candidate for G3 if it connects: run the reduced probe on it, about 15 minutes and 3 units, and read the rate first | The arithmetic was redone: our estimate gives 11.35 GiB for weights, gradients and optimizer state at depth 24, so 17.93 − 11.35 leaves 6.6 GiB a sequence, and eight sequences need about 64 GiB. 10.05 ÷ 2.73 is 3.7. What the card is, its rate and its bf16 are relayed. The probe measures a card it does not know when its line is given `--grid reduced` |
| **Drop the mixed-GPU relay as a requirement.** Two card types never agree bit for bit; our own reload differed by 6.5e-5 after one step on one card; the run will most likely stay on one card type. If a run ever moves, test that relay then | The 6.5e-5 is measured. The rest is the expert's judgement. It would change FR-RLY-17, FR-RLY-18 and the gate-run guard |

### How to pursue G3

| Answer (relayed) | Checked here |
| --- | --- |
| Compiled, G3 is 284 to 391 L4-hours and 775 to 1,069 units; about ₺1,070 to ₺1,475 at the Pro+ price. The whole roadmap is 1,100 to 1,550 units (the expert's estimate), two to three Pro+ months | 826.80 ÷ 600 is ₺1.378 a unit; 775 and 1,069 units are ₺1,068 and ₺1,473. An L4-hour is 2.73 × 1.378 = ₺3.76. The roadmap total is the expert's and was not rebuilt |
| Do not change supplier on price, do not shrink the model, do not cut the token budget yet. The 8.7 to 12 tokens per parameter were tuned at 524,288 tokens a step. G1 and G2 show cheaply whether the rule holds at our batch. Fix the G3 budget after them | Not checkable here |
| One sequence per forward pass is sound, since nothing normalises across the batch, and costs almost no speed: speed follows tokens per pass and is flat from about 2,048 | **Agrees with the measurements.** Flagship: 4,227 tokens a second at 1,024 tokens a pass, 4,680 and 4,847 at 2,048. Depth 12: 17,740 at 1,024 a pass, 22,000 to 23,200 from 2,048 to 16,384 |
| Use `torch.compile` for gate runs after checks: the same loss, memory at each gate's real config, evaluation on the plain model, a resumed compiled run against an uninterrupted one. For the loss: plain twice and compiled once from one seed; the compiled curve should sit inside the gap between the two plain runs | See the first caution below |
| Take context 2,048 for Enos: the public records train at it, CORE crops longer prompts, the optimizer's share halves, memory and speed are the same | The last two are measured. The first two are third party, as in the decision record |
| Checkpoints: keep the short interval and do the work in the background. Copy the state into host memory, then let another process write, hash and upload. A checkpoint counts only after its upload is verified. Training then waits under 1% | That a checkpoint counts only once verified is already how the relay works. The rest is a change to the trainer and the relay turn: see the third caution |
| If saves stay synchronous, the interval that minimises lost time is √(2 × wait × mean time between failures): about 66 minutes for a 4.5-minute wait and a failure every 8 hours. Log every session's length | √(2 × 4.5 × 480) is 65.7. Every segment's hours are already in the run log |
| The memory check: scale the estimate by 1.06, add about 1 GiB for reserved memory, refuse above the card. Test it on the 37 cells that fitted and the two that failed | **Tested, and it passes:** it refuses none of the 37 and all 12 that did not fit. See the second caution |
| Validation memory beside training is unmeasured. Measure it before G1 | Agreed; it is in the report's list |
| With 98 units: (1) plain twice and compiled once on the G1 shape, a few hundred steps, about 2 units; (2) the reduced probe on the G4, about 3; (3) the relay test on L4s, about 3; (4) G1, compiled if step 1 passes, with lighter validation, about 16. About 70 units are left. Start Pro+ when G2 is ready | 2 + 3 + 3 + 16 is 24 of 97.9. G1's 16 units is 5.3 compiled hours plus overhead, from the report's projection |
| Lighten validation: about 1M tokens during the run, the full 10.5M at the end | See the fourth caution |

## Mathematical / Statistical Details

**The memory rule, on our data.** Refuse when 1.06 × estimate + 1 GiB
exceeds the card (22.03 GiB). Over the 49 plain configurations of the L4
session:

| Rule | Fitted cells refused, of 37 | Failed cells allowed, of 12 |
| --- | --- | --- |
| The check as it is: estimate > card | 0 | 2 |
| 1.06 × estimate + 1 GiB | 0 | 0 |
| 1.06 × estimate | 0 | 0 |
| estimate + 1 GiB | 0 | 0 |

The largest estimate among cells that fitted is 18.71 GiB and the smallest
among cells that failed is 21.93 GiB.

**Why "inside the gap between two runs" is too strict.** If three runs
differ only by harmless noise, each is equally likely to be the lowest, the
middle or the highest. The third run lands between the other two with
probability 1/3. In general a new run lands inside the range of *n* earlier
ones with probability (*n* − 1)/(*n* + 1): 1/3 for two, 2/3 for five.

## Design Decisions

None is made here. Four cautions the engineer adds to the expert's answer,
for the owner to weigh.

1. **A check that fails two times in three when nothing is wrong.** By the
   arithmetic above, a compiled run that is exactly as good as a plain one
   sits outside the gap between two plain runs two times in three. The same
   holds for the expert's short relay test, a relayed run inside the floor
   of two uninterrupted ones. Our acceptance test already has a tolerance
   decided by the owner on 2 December 2026: the range of five uninterrupted
   seeds, with the same seed run twice reported beside it. A compiled run
   can be judged by the same tolerance, as one more run of that test.
2. **The data cannot choose between memory rules.** Every rule in the table
   separates the two groups, because no measured cell lies between 18.71
   and 21.93 GiB. The expert's rule is the most cautious of them. Validation
   beside training is unmeasured and would add to the peak.
3. **Background checkpoints are a piece of work of their own.** They change
   three things recorded as decided: the snapshot as the one copy of the
   state in host memory, the order holder check, then publish, then
   heartbeat, and what happens when a save fails (FR-RLY-02). The gain is
   about 18% of a session for the flagship and about 6% for the G1 shape
   (estimates), so it matters for G3 and can wait until after G1.
4. **Lighter validation touches the config hash.** The count of validation
   tokens is part of a run's identity, and G1's pass line is a validation
   loss. Validating on fewer tokens during the run and on the registered
   count at the end needs a second setting, and a decision on which of the
   two the hash covers.

The engineer's reading of the whole: the answer removes the blocker by
changing our rule, not by finding an A100, and that change is small in the
code: the acceptance record already treats the mixed relay as an optional
part, and only the guard requires it.

## Verification

- **The arithmetic** in the tables was redone by hand and by script from the
  results file of the L4 session.
- **The memory rule** was run over all 49 plain configurations by script.
- **The three tracker reports** were read with `gh issue view` on 5 December
  2026: titles, dates and the first lines of each.
- **The probe on a card it does not know** was read in the code:
  `plan.mode_for_card` stops with a message that names `--grid`, and
  `harness._choose_mode` runs a named grid on any GPU with native bf16.

**Not verified:** everything marked relayed or not checked: the count of
reports, the Pro+ priority, every unit rate but the L4's, what the G4 is
and what it costs, the peak figures of the cards, the expert's speed
ranges, the rental price, and the roadmap total of 1,100 to 1,550 units.

## Related Docs

- [The brief](2026-12-05-g0-findings-brief.md) and
  [the G0 report](2026-12-05-g0-report.md)
- [The decision record of 5 December 2026](2026-12-05-paid-compute-decisions.md):
  decision 8 kept the mixed-GPU relay; decisions 5, 12 and 13 are touched
  by the answers on context, batch and budget
- `docs/SRS.md`: FR-RLY-16 to 18, FR-MOD-09, NFR-01, NFR-02, NFR-04,
  FR-RLY-02
- Colab's tracker: https://github.com/googlecolab/colabtools/issues
