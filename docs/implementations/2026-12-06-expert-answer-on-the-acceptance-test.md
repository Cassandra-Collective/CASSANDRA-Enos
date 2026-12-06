# The expert's answer on the acceptance test, and what was checked of it

6 December 2026 · FR-RLY-16 to FR-RLY-18, NFR-01, NFR-02 · no code changed

**Nothing in this record is a decision.** The owner sent
[the design brief](2026-12-06-acceptance-test-design-brief.md) to an expert
and brought the answer back the same day. This record keeps what the expert
said, what an AI session could check of it, and where it meets a decision,
a rule or a requirement of ours. The decisions that follow are the owner's
and are recorded in `CLAUDE.md` as they are made.

Labels: **relayed** is the expert's statement, not checked here. **Checked**
says how. **Measured** figures are the rehearsal's (NVIDIA L4, bf16, PyTorch
2.10.0+cu128, 21:45 to 23:08 UTC on 5 December 2026, once each), as in
[its record](2026-12-06-relay-rehearsal-first-try.md). The expert says of the
answer: "I did not run any of this."

## Problem / Motivation

The rehearsal's first try showed that the acceptance test's pass rule would
have failed a run made by the same command on the same seed. The owner chose
to settle the test's design before anything else runs on Colab, and to send
the brief's four options to the expert first.

## What Changed

| File | Change |
| --- | --- |
| `docs/implementations/2026-12-06-expert-answer-on-the-acceptance-test.md` | This record |
| `CLAUDE.md` | That the answer is back, and the questions it leaves with the owner |

## Implementation Approach

The answer in the expert's order, each point with what could be checked.

### The recommendation

Relayed: try option 4, PyTorch's deterministic mode, in a 15-minute session
first. Then make option 3, exact checks at each hand-over, the pass rule.
Report the final loss and do not judge by it. Judge `torch.compile`
separately. "The engineer's reading is right, and I'd go further on one
point: the test's own design is producing most of the noise."

### The final loss of a memorised corpus

| The expert says | Checked |
| --- | --- |
| Real runs of this recipe repeat far more tightly: ten runs of the public speedrun code at 3.27941 with a spread of 0.00145, 0.04% of the loss; ours is 0.9%, about twenty times wider | **Third party, found by a web search:** a blog post of May 2026 reports the public code at a validation loss of 3.27941 ± 0.00145 over ten runs, on machines of eight H200 or H100 cards. The same search says the public repository's own README gives a standard deviation between runs of up to 0.005. So real runs are 0.04% to 0.15% of the loss, and ours, 0.045 on 5.21 over six plain runs (measured), is six to twenty times wider. The AI session did not open the pages |
| "At step 900 the repeat is within 0.0001 of seed 0. By step 1,200 it is 0.1265 away. The divergence happens in the last stretch" | **The figures are ours and right. The reading is not supported by them:** see the first caution below |
| A memorised model is very confident, so its validation loss is driven by a few badly wrong tokens; with 10,240 validation tokens that is a noisy figure with heavy tails | Relayed. It fits the rising validation loss (2.8 to 5.2, measured). The rehearsal did not look at losses token by token |
| "So the fix is the data, not the step you compare at" | A proposal; see the second caution |

### The seven questions

1. **Is same-seed noise as large as seed noise normal? Yes** (relayed): a
   2021 study found that every source of nondeterminism it isolated moved
   final performance about as much as re-drawing the initialisation, and
   that flipping one bit of one starting weight was enough. *Checked by a
   web search:* the study is Summers and Dinneen, "Nondeterminism and
   Instability in Neural Network Optimization", ICML 2021. Its abstract and
   summaries say all sources of nondeterminism had similar effects on
   measures of model diversity, and that a change of one bit in the initial
   parameters leads to very different values. The AI session read
   abstracts and summaries, not the paper.
2. **Is the final loss a poor quantity here? Yes** (relayed), for comparing
   runs too. Proposed: generate the corpus in code from a fixed seed, for
   example a random Markov chain over the vocabulary, so that the model
   never sees a token twice and the loss falls toward a floor that can be
   computed.
3. **Which evidence to trust? Option 3, with option 4 on top if it works**
   (relayed): "Careful projects test resume by exactness where it is
   possible and never by final-loss statistics." Three additions:
   - *Prove the checks can fail.* Break the resume on purpose (drop the
     optimizer's momentum, shift the schedule by a step, move the data
     cursor) and confirm each check catches each fault.
   - *Keep checks 1 and 2 on in real runs:* hash the rebuilt state at save,
     verify it at every load, and compare the loss on a fixed batch.
   - *Let the CPU test cover late faults:* make the bit-identical CPU run
     long enough to wrap the data once and reach the end of the schedule.
     **Checked in our tests: the gap is real.** CI's relay trains 120 steps
     of 512 byte tokens, 61,440 tokens, on a corpus of about 455,000, so it
     reads about an eighth of the data and never wraps. It does reach the
     end of the schedule: 120 is the config's total.
4. **Is deterministic mode attainable? Probably** (relayed), and the trial
   will tell, because an unsupported operation raises an error that names
   it.
   - PyTorch's documentation for 2.10, read on 6 December 2026, confirms
     that in this mode an operation with no deterministic implementation
     raises an error naming it, that the mode generally costs speed, and
     that reproducibility is for "identical software and hardware
     environments".
   - That `CUBLAS_WORKSPACE_CONFIG` must be set before CUDA starts, and
     that `cumsum` on a floating-point CUDA tensor raises: relayed. The
     pages the AI session could retrieve name the variable in connection
     with determinism and do not state either point.
   - That cross-entropy is safe on flattened two-dimensional logits and not
     in its multi-dimensional form: relayed, "from memory" in the expert's
     words.
   - **Checked in our code:** the model's loss is `F.cross_entropy` on
     logits flattened to two dimensions, and nothing under `src/` calls
     `cumsum`. Attention is `F.scaled_dot_product_attention`; whether it,
     the embeddings' backward pass and Muon's matrix products have
     deterministic forms in bf16 is what the trial is for.
   - Two machines: PyTorch does not promise identical results across
     releases or platforms (relayed); record the driver and library
     versions with each run. The probe's environment line already records
     the driver, CUDA and cuDNN versions; a run-log line does not.
5. **How many runs for `torch.compile`?** (relayed) Test it where
   near-exactness is possible: one set of weights and one batch, the plain
   and the compiled loss, and the gradients tensor by tensor, at the start
   and at a trained checkpoint. "They should agree to rounding." Then treat
   G1 as the real test: a compiled G1 that reaches 3.28.
6. **An effect of session length or run order?** (relayed) None known that
   changes arithmetic. Rule out shared process state and order: every run
   in a fresh process, and the kinds of run interleaved. By chance, two new
   runs both below all five happens about 1 time in 21. *Checked:* 1 in 21
   is one of the 21 ways to pick two of seven. *Checked in the notebook:*
   each run of the rehearsal already was its own process, one `!enos train`
   line each; they were not interleaved.
7. **What false-alarm rate for a check with no override? Under 1%**
   (relayed). Exact checks give that for free; "a statistical rule should
   not be a hard gate". The expert's 14% for option 2 across three runs is
   three independent 5% chances; the brief's simulation, with one shared
   interval, gave 12%. The point is the same.

### The four decisions, as the expert would take them

Relayed: (1) option 4's trial, then option 3 as the rule with the three
additions; final losses reported, not judged; NFR-01 reworded so that it
does not ask same-seed GPU runs to repeat. (2) No second expert. (3) Yes to
the 0.7 units. (4) Shrink the steps and the interval: hand-over checks need
tens of steps, and only the relay runs need the real store, so a handful of
3 GB uploads replaces the 78 GiB.

## Mathematical / Statistical Details

**The spread against real runs.** Ours: a standard deviation of 0.0452 over
the six plain runs' final validation losses, mean 5.213, so 0.87%
(measured). The blog post's: 0.00145 on 3.27941, 0.044% (third party). The
README's upper figure: 0.005 on about 3.278, 0.15% (third party, relayed by
the search). 0.87 ÷ 0.044 is 20 and 0.87 ÷ 0.15 is 6.

**The six plain runs' standard deviation at each validation point**
(measured): 0.0479 at step 300, 0.0721 at 600, 0.0465 at 900, 0.0452 at
1,200. As a share of the mean loss: 1.7%, 1.9%, 1.0%, 0.9%. Twenty times a
real run's spread at every point, and not wider at the end than at the
start.

**1 in 21.** If seven runs are draws from one distribution, each pair is
equally likely to be the two lowest, and there are 7 × 6 ÷ 2 = 21 pairs.

## Design Decisions

None is made here. Five cautions of the engineer's, for the owner to weigh
beside the answer:

1. **"The divergence happens in the last stretch" reads more into the table
   than is there.** The two runs of seed 0 differ from the first logged
   step. Their validation losses differ by 0.028 at steps 300 and 600 and
   happen to meet at step 900; two models can give one loss with different
   weights. And the six plain runs are as spread at step 300 as at step
   1,200. That says nothing against the expert's cause: the training
   loss is already 0.06 at step 300, so all four validation points are
   past memorisation. That the run is noisy because it memorises is
   likely; that the noise arrives late is not shown.
2. **A generated corpus would go around the data path that a resume has to
   restore.** The acceptance run reads the repository's corpus through the
   manifest, the shards, the cache and the cursor, and the rule here is
   that tests train on that corpus. If the final loss is reported and not
   judged, and a hand-over check needs tens of steps, the corpus matters
   much less than it did. A generated stream is possible: the trainer has had
   an injectable token stream since the probe. But it is a second data
   path for the test to trust. There is a third way that keeps the one
   path: `tools/make_synthetic_corpus.py` already writes the corpus from
   a fixed seed and a number of documents, both constants today. A
   larger corpus written by it at the start of a session would go
   through the manifest and the shards like any other, download
   nothing, and need not be seen a hundred times. It is not built.
3. **"Treat G1 as the real test" for `torch.compile` meets a decision and a
   budget.** The guard that is built refuses every compiled gate segment
   without a record, by the owner's decision of 5 December 2026. A compiled
   G1 that missed its line would not say whether compiling was the cause,
   and would have spent G1's units. G1's pass line is also not registered
   yet; 3.28 is the public record's. The comparison of loss and gradients
   on one set of weights is cheap and near exact, and "to rounding" needs a
   number, measured in bf16, before it can be a rule with no override.
4. **Check 2 in real runs can only be as hard as it has been measured.**
   The state's hash is exact on any machine and can refuse. The loss on a
   fixed batch was identical after a reload on the same machine, once;
   across two Colab sessions, on two machines, it has not been measured,
   and PyTorch does not promise it. Until it is, a difference there should
   be recorded and warned about, not a refusal with no override.
5. **A test of tens of steps no longer does everything the present one was
   built for.** The `accept` run is long enough that periodic saves,
   heartbeats and retention happen on the real store. If the runs shrink,
   one run should still be long enough to do that.

The decisions this leaves, each the owner's:

- the pass rule, and with it the new words of FR-RLY-16, FR-RLY-18, NFR-01
  and NFR-02;
- whether the trial of deterministic mode comes first, as a small piece of
  its own with one short L4 session;
- how `torch.compile` is admitted for gate runs;
- the acceptance run's data and length.

## Verification

- **The two outside figures** were looked up with a web search on
  6 December 2026 and are quoted from the search's summaries. Sources:
  [the study's abstract](https://arxiv.org/abs/2103.04514),
  [its ICML page](https://proceedings.mlr.press/v139/summers21a.html),
  [the blog post with the ten runs](https://djdumpling.github.io/2026/05/27/modded-nanoGPT-WR.html),
  [the public repository](https://github.com/KellerJordan/modded-nanogpt).
- **PyTorch's behaviour** was read in its documentation for 2.10, the pages
  on `torch.use_deterministic_algorithms` and on randomness, through a
  documentation search. Nothing was run.
- **Our code and tests** were read: the loss call in `model/gpt.py`, a
  search of `src/` for the operations named, `configs/tiny.toml`,
  `tests/test_relay_acceptance.py` and the corpus's size.
- **The statistics** are the rehearsal record's and the brief's. The expert
  says the brief's range, standard deviations and the 4.2 figure were
  checked by hand and are correct.

**Not verified:** everything marked relayed; whether deterministic mode
works on our model; anything on a GPU.

## Related Docs

- [The design brief](2026-12-06-acceptance-test-design-brief.md)
- [The rehearsal's first try](2026-12-06-relay-rehearsal-first-try.md)
- [The expert's earlier answer, after G0](2026-12-05-expert-answer-after-g0.md)
- [The run sheet](../RELAY_ACCEPTANCE.md)
