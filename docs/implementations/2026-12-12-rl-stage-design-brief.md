# The reinforcement-learning stage: constraints, options and questions

12 December 2026 · a brief for the owner · FR-RLS-01 to 13, FR-THK-07,
OI-13, OI-14, OI-15, OI-17 · no code changed, no requirement changed

> This file is not written from the template: it is a document written to
> be read and answered, not a piece of work. It stands on its own.
> **It decides nothing.** Every option below would change a requirement or
> settle an open issue, and each is the owner's to take. The owner answered
> it the same day: the answers are in the last section before "Not
> verified", and FR-RLS-01 to 19 of the SRS now state the design. The owner asked for
> it on 12 December 2026: the stage is designed before the rest of that
> day's wording is accepted.

## Status, first

**No part of the reinforcement-learning stage exists, and nothing here was
run.** The stage comes after G3 and after chat fine-tuning. This brief is
work on paper and displaces nothing on the path to G1.

It is built from the tightest constraint outwards: memory first, then what
a reward can teach, then resuming under the relay, then the judge, then
cost. Each of those sections ends in a question, and the questions are
gathered at the end in that order.

Every number carries a label:

- **measured**: by the team on Colab, once each, in bf16 with PyTorch
  2.10.0+cu128, on 5 and 6 December 2026, as the G0 records give them. Read
  from those records on 12 December 2026.
- **code read**: read in a repository on 12 December 2026 by an AI session.
  Ours at commit `2f3e98e`; minimind's and nanochat's on GitHub. Nothing of
  theirs was run.
- **paper**: Bai et al., "Constitutional AI", sections 1 to 7 of the HTML
  version, and the earlier paper it builds on, named where it is used. The
  appendices of the first were not read.
- **arithmetic**: ours, on measured figures.
- **assumed**: a value nobody has measured, used only to show a formula at
  work. An assumed value is not an estimate.

## The stage in one page

- After chat fine-tuning the model writes answers, each answer earns a
  reward, and the model is moved towards the answers that earned more.
- Two parts, in this order (the owner's decision of 12 December 2026).
  **Tool tasks:** a rule checks the answer, and no model gives the reward.
  **Alignment:** a judge outside Enos scores the answer against the team's
  constitution.
- G4 stays the one release gate. A part's checkpoint becomes the candidate
  for release only if it passes G4 and beats the candidate before it
  (FR-RLS-10, a proposal).
- The stage also carries thinking: a cost per thinking token, so that the
  model learns to think where it pays (FR-THK-07, a proposal). Since the
  thinking test is part of G4, this stage may be what gets thinking through
  the gate.
- The model is the flagship: depth 24, width 1,536, 931.1M parameters, a
  context of 2,048 tokens, one sequence per pass on an L4 (measured).

## What exists and what does not

From our own code (code read):

| Point | State | Where |
| --- | --- | --- |
| Writing text with the model | **Nothing exists.** The model has no generate method and no key-value cache; every call runs attention over the whole sequence. FR-INF-01 to 05 specify an engine and none of it is built | `model/gpt.py` |
| Speed of a forward pass alone | Never measured. The probe timed forward and backward together | the G0 report |
| The loss | Fixed: the model returns the mean cross-entropy over all tokens. A batch is inputs and targets only, with no slot for a weight per token | `model/gpt.py`, `trainer.py`, `data/stream.py` |
| Starting a run from another run's checkpoint | **No way to do it.** A restore refuses a checkpoint whose config hash or seed is another run's | `trainer.py` |
| A stream of batches from outside the dataset | The trainer takes one (the probe uses it). The relay's turn does not pass one in | `trainer.py`, `relay/turn.py` |
| What a checkpoint keeps of a stream | Three integers. A stream has to be a pure function of them | `data/stream.py` |
| Random-number state | Saved and restored: PyTorch's, Python's, NumPy's, and each GPU's | `state.py` |
| Reaching the weights between two optimizer steps | Possible today: the probe already mixes training steps with forward passes of the same model | `probe/worker.py` |

Two of these gaps are not the stage's alone. **Chat fine-tuning needs them
as well:** a loss on the assistant's tokens only (FR-FTN-16) is a weight of
0 or 1 per token, and fine-tuning starts from a base checkpoint (FR-FTN-01),
which is another run's. So the first two changes below are owed whether or
not the stage is ever built.

## Constraint 1: memory, and what it leaves of the algorithms

The flagship on each card (measured, at a context of 2,048, one sequence per
pass, plain):

| Card | Memory of the card | Peak allocated / reserved | Tokens a second, training | Units an hour |
| --- | --- | --- | --- | --- |
| L4 | 22.03 GiB | 17.93 / 19.06 GiB | 4,847 | 2.73 |
| A100, 40 GB | 39.49 GiB | 17.93 / 19.06 GiB | 17,039 | 9.59 |
| "G4 GPU", RTX PRO 6000 | 94.97 GiB | 17.93 / 19.06 GiB | 24,824 | 12.35 |

On the L4 two sequences per pass do not fit. At a context of 1,024 one
sequence takes 15.34 GiB and two take 17.92 (measured), so 1,024 more tokens
in a pass cost about 2.6 GiB (arithmetic).

What each algorithm needs beside the model being trained (arithmetic on the
figures above; none of it measured):

| Algorithm | What it adds in memory | On an L4 |
| --- | --- | --- |
| **Plain policy gradient with the group's mean as baseline.** nanochat's `chat_rl.py` | Nothing: one model | Fits as training does: 17.93 GiB at 2,048 tokens |
| **The same, with the ratio to the sampling probability clamped.** The CISPO form, without its penalty | Nothing: the probabilities the answers were sampled with are a few numbers per token | Fits |
| **A penalty against a frozen copy of the starting model.** minimind's GRPO and CISPO | A second flagship that is not trained: 1.73 GiB of weights in bf16. It is needed only to say how probable it finds each sampled token, and that is a constant: it can be computed in the phase without gradients and kept as one number per token | Fits, if the copy leaves the card before the gradient pass: the training peak stays 17.93 GiB. minimind keeps it there throughout; for the flagship that would be 17.93 + 1.73 = 19.66 GiB, which the project's memory rule refuses at 2,048 tokens (1.15 times it is 22.6, against 22.03). What the penalty costs is one more forward pass per answer, at a speed nobody has measured |
| **PPO with a critic.** minimind's `train_ppo.py` holds four networks: actor, frozen copy, a critic that is a second full model, and the reward model | A second flagship that *is* trained: its weights and optimizer state alone are 7.87 GiB, before gradients | **Does not fit an L4 in this form.** Two training peaks are 35.9 GiB; times 1.15 is 41.2, so the A100 is refused too. Only the G4 GPU holds it, at 12.35 units an hour against 2.73. A value head on the policy's own model would fit; it is another design, with a second loss, and neither reference has it |

Two more facts bear on the choice:

- **The plain form is a weighted cross-entropy.** The policy-gradient loss
  is the cross-entropy of each token the model wrote, multiplied by the
  answer's advantage, which may be negative. A weight per token is exactly
  what FR-FTN-16 needs for fine-tuning, with weights of 0 and 1. So the
  plain form fits **the one trainer** with the change fine-tuning already
  needs, and the stage becomes a driver like the others: a config and a
  stream. The clamped form needs one thing more: the trainer computes the
  ratio from its own forward pass. The penalty needs a second number per
  token and a second term in the loss, and a phase that holds the copy.
  PPO needs a loop of its own, which would be a declared exception to the
  design rule "one trainer".
- **The penalty is not the only way to see drift.** FR-RLS-11 asks for a
  report of how far the model has moved. That can be measured without a
  second model in memory: sample answers once from the starting checkpoint,
  keep them with the probability the starting model gave each token, and
  from time to time ask how probable the current model finds the same
  answers. The mean difference estimates the divergence from the start (see
  "The arithmetic"). A stop rule registered beforehand then ends a part
  that has moved too far. What a penalty adds is a pull back at every step.

What the references show about care here (code read):

- minimind samples its answers at temperature 0.8 with a cut-off on the
  token list, and takes the "old" probabilities from the untouched
  distribution in a second pass. Its ratio therefore compares two different
  distributions.
- nanochat keeps no optimizer state in its checkpoints and its loop always
  starts at step 0: its stage cannot be resumed.

For Enos, as a proposal: answers are drawn from the model's own
distribution, at temperature 1 and with no cut-off, so that the probability
kept for each token is the one it was drawn with. If a cut-off is ever
used, the kept probability has to be that of the cut-off distribution.

**The size of a step does not come from the reward** (code read, in
`optim/muon.py`). Muon scales the update of each weight matrix to a fixed
size before applying it, whatever the size of the gradient. Three things
follow, and none of the references says them, since minimind trains with
AdamW alone:

- How large the rewards are does not decide how far the matrices move.
  The learning rate, its schedule and the state the optimizer starts with
  do. Those three are what holds the model near its start under the plain
  form, and none is chosen. nanochat starts this stage at 0.05 of its
  pretraining rate.
- A step that carries no signal still moves the weights, by momentum, at
  full size. Such a step has to be left out, not taken.
- A step that carries little signal moves the weights as far as one that
  carries much, in a direction that is mostly chance. So a step needs
  enough prompts that teach something, which is Constraint 2.

## Constraint 2: what a reward can teach

With the group's mean as baseline, **a prompt whose answers all earn the
same teaches nothing**: every advantage is zero. With a reward of 1 for a
right answer and 0 otherwise, the share of prompts that teach anything is
1 − pᴷ − (1 − p)ᴷ, where p is the model's success rate on such a task and K
the number of answers per prompt (arithmetic):

| Success rate p | K = 4 | K = 8 | K = 16 |
| --- | --- | --- | --- |
| 0.01 | 4% | 8% | 15% |
| 0.05 | 19% | 34% | 56% |
| 0.30 | 75% | 94% | 100% |
| 0.60 | 84% | 98% | 100% |

minimind's fine-tuned 64M model got 12 of its 20 tool tasks, a rate of 0.6
on tasks made for it (README). What the flagship's rate will be on any
family of tasks is not known, and it decides K: at 0.6, four answers are
enough; at 0.05, sixteen answers still waste nearly half the prompts.

Three things follow, each a proposal:

- **Measure before choosing.** The rehearsal of the chat stage at small size
  (FR-FTN-21) reports the success rate for each family of tool tasks. K,
  and which families the stage trains on first, are chosen from that.
- **Credit in steps, all of it for being right.** A task that needs two
  calls can be half right. Credit for the needed call made, for its
  arguments, and for the final answer, with the final answer worth most,
  gives a prompt more ways to tell its answers apart. Every step of it is
  about correctness, so FR-RLS-06, no pay for form alone, holds. As an
  illustration only: 0.6 for the final answer and 0.4 shared among the
  needed calls, each call counted only if tool and arguments are both
  right; on a look-alike task, 0.4 for making no call.
- **The cost of thinking sits below the smallest step of credit**
  (FR-THK-07), so that no amount of thinking can cost as much as getting
  one thing right.

The tasks themselves are three disjoint sets: those the stage trains on,
those it is judged on (FR-RLS-10), and the tool test of G4. A task for this
stage is a request, a tool list and a reference answer, with no written
conversation. Since every tool is a function in the repository (FR-TUL-03),
a program can make such tasks and take the reference from the tool itself.

## Constraint 3: resuming under the relay

What is known (measured, and code read):

- A training run on a GPU does not repeat bit for bit. On the L4 the same
  seed twice differed in training loss by step 50, and in final validation
  loss by 0.1265 after 1,200 steps. In deterministic mode, on a T4 in fp16
  for ten steps, runs were identical on one machine, after a resume and
  across two machines; that trial has not run on an L4.
- The owner decided on 6 December 2026 that a resumed run is held to
  **exact checks at each hand-over**: the loaded state equals the saved
  state, the loss on a fixed batch is identical before the save and after
  the load, and the first steps after a resume agree with the same steps
  continued. Final results are reported and not judged. That rule is not
  built yet.
- A depth-24 checkpoint is 8.46 GB and took 106.6 seconds to save on the L4
  (measured). The checkpoint interval is 25 minutes.

For this stage that rule is the only kind that can apply, and only two of
its three checks carry over as they are. Sampled text departs completely
from a difference of one bit: one different token changes everything after
it. A resumed run and an uninterrupted one will write different answers on
a GPU, and neither is wrong.

- **The loaded state equals the saved state:** carries over.
- **The loss on a fixed batch is identical before the save and after the
  load:** carries over. It is a forward pass on fixed tokens.
- **The first steps after a resume agree with the same steps continued:**
  cannot hold for steps that sample. What can stand in for it is a
  **replay**: a step whose answers are read back instead of sampled. The
  session that goes on keeps the answers of its next steps; the resumed
  session takes its update from those same answers, and the two must agree
  within a bound that is measured, as on 6 December.

The relay's acceptance test never runs a stream that writes its own
batches, so it shows nothing about this. The stage would need a short check
of its own on a GPU, with a record, before its first real run.

What the stage then needs, as proposals:

- **A step is whole or not at all.** A step is: choose the prompts, write
  the answers, score them, update. A checkpoint is taken only between
  steps. A session lost inside a step loses that step, and the next
  session does it again from its start.
- **A step is a function of the run's seed and its number.** The prompts
  come from the seed and the step. Each answer is drawn with a generator of
  its own, keyed on seed, step, prompt and sample, and not from the global
  random-number state. The checkpoint's three integers are then enough for
  the stream, as they are today.
- **A step is short against the checkpoint interval**, so that a lost
  session costs little. By the illustration under "Constraint 5" a step
  takes about one to two minutes.
- **On a CPU in fp32 the whole thing is exact**, and that is where it is
  proven: see "How it would be proven on a CPU".

One choice is open here. A replay is needed for the check above in any
case. In real runs a step's answers and rewards can ride in the next
checkpoint, which costs nothing extra and gives the team its audit trail.
Or they can also be written to the store before the update uses them, so
that a step done again in a real run replays them instead of writing and
scoring again. The second matters most where scoring is dear, which is the
judge. It costs one more commit to the store for every step, and the Hub
does not publish its limit on commits.

## Constraint 4: the judge, for the alignment part

What the paper did (paper), at 52B parameters:

- **A supervised stage.** A helpful model was shown prompts made to draw out
  harmful answers, then asked to criticise its own answer against a
  principle and to rewrite it. A pretrained model was then fine-tuned on
  the rewritten answers: 182,831 such prompts with four rewrites each, and
  135,296 prompts for helpfulness.
- **A reinforcement-learning stage.** The fine-tuned model wrote two
  answers to a prompt. A separate "feedback model", usually a pretrained
  one, was shown both with one principle, drawn at random from 16, and the
  probabilities it gave to "(A)" and "(B)" became the label, as soft values
  and not as 0 or 1. A **preference model** was trained on those
  comparisons, and the reinforcement learning ran against that preference
  model. The text read does not name the algorithm.

Where Enos differs, by decisions already taken:

- The judge writes no training text (the owner, 2 December 2026). So the
  paper's stage of rewritten answers is not open to Enos as it stands. The
  roadmap lists "the supervised stage without rewritten answers" as open,
  and this brief does not settle it. Two shapes it could take: the
  behaviour set in fine-tuning and nothing more; or a further supervised
  pass on answers that Enos wrote and the judge scored highest, where the
  judge chooses and writes nothing. It stays inside OI-15.
- The roadmap's words of 2 December are "a reinforcement learning stage
  against a preference model". Option (a) of the first fork below has no
  preference model, so taking it changes that choice and the roadmap's
  wording with it.
- Enos has a few thousand prompts where the paper had hundreds of
  thousands. One pass over 2,000 prompts with eight answers each is 16,000
  answers to score (arithmetic).

The forks, each with a proposal:

| Fork | Options | What each costs |
| --- | --- | --- |
| **What the reward is** | (a) The judge's score of each answer, used directly. (b) A preference model of the team's own, trained on the judge's comparisons, as in the paper. (c) The judge ranks a prompt's answers against each other | (a) One judge call per answer during the stage. (b) Judge calls happen once, beforehand, and can be audited; but it is a second model to train, test and trust, and at inference it is as large in memory as the frozen copy of Constraint 1 unless it is small. (c) Several calls per prompt |
| **Where the judge runs** | (a) An open-weight model on Colab. (b) A hosted model through an API | (a) GPU time in the run log like any other; a licence to check (FR-RLS-07); no credential in a notebook. (b) A key in a notebook, which NFR-07 guards against; terms of use to check; a price per call |
| **How a score is read** | (a) The probability the judge gives to fixed options, as the paper does. (b) A number the judge writes | (a) No text to parse, and the same answer gets the same score up to rounding. (b) Sampled text: it varies from call to call |

Three points do not depend on those forks:

- **The judge and the flagship need not share a card.** Writing answers,
  scoring them and updating are three phases. If a step's answers are
  stored, the judge can be loaded for its phase alone. On an L4 that is
  the only way a judge of any size runs at all.
- **One document, two uses.** The specification the team writes for the
  behaviour set, turned into numbered principles, is the constitution the
  judge scores against.
- **The prompts are the generator's to write, the answers are not.** The
  prompts of this part come from the team's seeds and the generator, as
  user turns only. They include harmless look-alikes and ordinary requests,
  so that refusing is not the cheapest way to a high score. They are
  disjoint from the behaviour test.

The part does not start until the team's own scores agree with the judge's
on a sample (FR-RLS-08). The bar for that agreement is not set.

## Constraint 5: cost

Nothing can be estimated yet, because the largest term has never been
measured: how fast the flagship writes. What can be written is the formula.

A step with P prompts and K answers each, where an answer has T_gen tokens
the model writes and T_all tokens in all:

> seconds per step ≈ P·K·T_gen / g + P·K·T_all / h + 0.76

- g, tokens written per second: **not measured**, and no inference engine
  exists to measure it with.
- h, tokens per second through forward and backward: 4,227 to 4,847 on the
  L4, depending on how long the sequences are (measured).
- 0.76 seconds is the optimizer step at depth 24 on the L4 (measured).

An illustration, with 128 answers a step (16 prompts of 8), 400 tokens
written and 700 in all per answer, and 500 steps. The three values of g are
**assumed**:

| g, assumed | Writing | Gradients | A step | 500 steps, with checkpoints | Units at 2.73 an hour |
| --- | --- | --- | --- | --- | --- |
| 500 a second | 102 s | 20 s | 2.1 min | 20.2 h | 55 |
| 1,000 a second | 51 s | 20 s | 1.2 min | 11.8 h | 32 |
| 2,000 a second | 26 s | 20 s | 0.8 min | 7.6 h | 21 |

"With checkpoints" adds the 18% that the G0 report estimates a save and an
upload cost at a 25-minute interval. If the table is near the truth, writing
is most of a step's time. Whether it is near the truth is exactly what is
not known.

The table leaves out four things, none of which has a figure: the tests of
G4 run on each candidate, up to three times in all (FR-RLS-10); the passes
that read drift; the frozen copy's pass, if the penalty is chosen; and the
judge's phase.

Memory while writing is easier to bound (arithmetic). The weights and the
optimizer state stay on the card: 7.87 GiB. A key-value cache holds, for
each token, a key and a value in each of 24 layers at width 1,536 in bf16:
147,456 bytes, so 0.14 GiB for an answer of 1,024 tokens. Sixty-four
answers written at once would take about 9 GiB of cache, 16.9 GiB with the
weights, on a 22.03 GiB card. So writing many answers at once looks
possible on an L4. It has not been measured.

The judge's phase has no figure at all until a judge is named.

What this suggests, as a proposal: **measure before a budget is
registered.** FR-RLS-12 asks for a budget before each part starts. Two
measurements come first: the writing speed and its memory, as one more cell
of the probe once the inference engine exists; and the success rates, at
the rehearsal.

## How it would be proven on a CPU

The working rules ask that everything is first proven on a CPU with a tiny
model. For this stage, with a toy task whose answer a rule can check (the
byte tokenizer, a request such as "add 3 and 4", a reward for the right
digit):

- **It learns.** The reward on held-out toy tasks rises over a few hundred
  steps.
- **It resumes exactly.** A run split into segments in fp32 is bit for bit
  the run that was not split: the same prompts, the same sampled tokens,
  the same weights. This is the relay's existing CI test, extended to a
  stream that writes its own batches.
- **A broken resume is caught.** With the per-sample generator replaced by
  the global one, or the step counter not restored, the test fails. The
  6 December decision asks for tests that break a resume on purpose.
- **A step that teaches nothing is left out and changes nothing.** When
  every prompt's answers score the same, no optimizer step is taken: taken,
  it would move the weights by momentum (Constraint 1). An answer with no
  token of the model's own does not end the segment. Today a batch with
  every target masked would give a loss that is not a number and stop the
  run (code read, not tried).

## The arithmetic

**The update.** For prompt i and its K answers, r_ik is the reward of answer
k, and the advantage is A_ik = r_ik − (1/K)·Σ_k r_ik. With x_ikt the token
the model wrote at position t and π its probability under the model being
trained, the loss of a step is

> L = (1/N) · Σ_i Σ_k A_ik · Σ_t −log π(x_ikt)

summed over the tokens the model wrote, with a tool's result and the prompt
left out, and N the number of tokens summed. −log π(x) is the cross-entropy
of that token, so L is a cross-entropy with the weight A_ik/N on each of the
model's tokens and 0 on every other. The stream fixes N for the whole step,
so that splitting the step into micro-batches changes the order of rounding
and not the sum, as FR-MOD-08 requires of gradient accumulation.

**The clamped form** multiplies each weight by min(ρ, c), where ρ is the
ratio of π(x) now to the probability x was sampled with, held constant in
the gradient. minimind's default is c = 5.0. Where a step's answers are
used for one update only, ρ is 1 up to rounding and the form changes
nothing; it matters only if answers are used more than once.

**Reading drift without a second model.** Sample M answers y_m once from the
starting model π₀ on fixed prompts, and keep log π₀(y_m). Then

> D = (1/M) · Σ_m [log π₀(y_m) − log π(y_m)] / |y_m|

estimates the divergence of the current model from the starting one, per
token, because the y_m are draws from π₀. It needs one forward pass of the
current model and no copy of the starting one.

**How fine a comparison can be** (for FR-RLS-10's margin). Two checkpoints
are judged on the same N held-out tasks, so the comparison is paired. If b
tasks are right only before and c only after, the difference in success
rates is (c − b)/N and its standard error is about √(b + c)/N. On 400 tasks
of which 80 change, that is 2.2 points; the margin has to be set from such
counts, which the rehearsal can supply.

## One possible order of building

A proposal, to show what depends on what. It asks for no GPU time before
G3, and the owner decides when any of it is built.

Steps 1 to 4 change code under `src/`, and that has a price the relay
sets. The acceptance record holds for a commit with no later change to the
code that affects results (FR-RLY-18), and a run is not resumed across such
a change without a recorded override (FR-RLY-09). So these steps can land
freely before the real acceptance test is run; after it, each landing means
the test is owed again before the next gate run; and none can land while a
gate run is under way.

1. A run can start from another run's checkpoint, and a batch can carry a
   weight per token. Chat fine-tuning needs both.
2. The inference engine with a key-value cache (FR-INF-01). The chat
   command line and every evaluation that writes text need it too.
3. The tool registry and the tool loop (FR-TUL-03, FR-TUL-07).
4. The stage as a stream that writes its own batches, the reward by rule,
   and the proof on a CPU.
5. One more cell in the probe: the writing speed and its memory on an L4.
6. The rehearsal at small size: success rates by family of task, and the
   counts that set the margin.
7. The alignment part: the constitution, the judge and its check against
   the team, then the run.

## Questions for the owner

In the order of the constraints. The recommendation comes first in each.

1. **Which update, and where does it live?**
   - (a) The plain policy gradient with the group's mean as baseline, as a
     weight per token in the one trainer. The probability each answer was
     sampled with is kept, so the clamped form can be switched on. Drift is
     measured without a second model and ended by a stop rule registered
     beforehand. One model in memory; fits an L4 at 2,048 tokens.
     Recommended.
   - (b) The same with a penalty against a frozen copy of the starting
     model, as minimind has. The copy gives each sampled token one number
     in the phase without gradients and leaves the card before the gradient
     pass. It costs one more forward pass per answer and a second term in
     the trainer's loss.
   - (c) PPO with a critic that is a second model, in a loop of its own
     beside the one trainer. Only the G4 GPU holds it, at 12.35 units an
     hour.
2. **What does a tool task pay?**
   - (a) Credit in steps, all of it for being right: the needed calls, their
     arguments, the final answer, with the final answer worth most. The
     number of answers per prompt is chosen after the rehearsal has
     measured the success rates. Recommended.
   - (b) 1 for a right final answer and 0 otherwise, as nanochat.
3. **How does the stage resume?**
   - (a) A step is whole or not at all, and a lost one is done again. At a
     hand-over the state and the fixed-batch loss are checked exactly, as
     decided on 6 December; the third check becomes a replay of kept
     answers, shown once in a short check of the stage's own on a GPU. In
     real runs a step's answers and rewards ride in the next checkpoint.
     Results are reported and not judged. Recommended.
   - (b) As (a), and in real runs each step's answers and rewards are also
     written to the store before the update, so a step done again replays
     them. One more commit a step; it saves judge calls.
4. **What is the judge?**
   - (a) An open-weight model run on Colab in a phase of its own. Its score
     of each answer is the reward, read as the probability of fixed
     options, and stored. No preference model, which changes the roadmap's
     words of 2 December. Recommended.
   - (b) A preference model of the team's own, trained on the judge's
     comparisons, as in the paper.
   - (c) A hosted model through an API.
5. **When is a budget set?**
   - (a) After two measurements: the writing speed on an L4, as a cell of
     the probe once the inference engine exists, and the success rates at
     the rehearsal. Until then FR-RLS-12 has no figures. Recommended.
   - (b) Now, from the illustration, to be corrected later.

What these would change if taken as recommended: OI-14 closes (the stage
drives the one trainer); OI-13 closes in its first half (the update) and
keeps its second: the learning rate, its schedule and the optimizer's
starting state, and the measures and margins, all of which wait for the
rehearsal;
OI-15 narrows to the judge's name, its terms, the constitution's text and
the supervised stage;
OI-17 waits for the two measurements. FR-RLS-01, 03, 05, 07 and 11 would be
reworded to say so.

## The owner's answers, and what following the paper takes

**The owner answered on 12 December 2026: 1 (b), 3 (b), 4 (b), 5 (a).** The
second answer was written "1a" and is read as 2 (a); it waits for the
owner's confirmation. Three of the four are not the engineer's
recommendation: the penalty against a frozen copy, answers written to the
store before every update, and a preference model.

With 4 (b) the owner asked whether that is the accurate choice for
following the Constitutional AI paper. That paper says its preference model
and its reinforcement learning are "exactly the same" as in an earlier one,
so the earlier one was read for the answer: Bai et al., "Training a Helpful
and Harmless Assistant with Reinforcement Learning from Human Feedback",
sections 1 to 7 and appendices A and B (paper).

**Yes. 4 (b) is the paper's design, and 1 (b) carries the paper's
safeguard.** With both, Enos follows the papers in the first four rows
below and departs from them in the last four.

| Point | The papers | Enos with 1 (b) and 4 (b) |
| --- | --- | --- |
| Who compares answers | A "feedback model": an independent, pretrained language model | The judge: an open-weight model from outside (the owner, 2 December 2026). The same role. It writes no training text in either case |
| What is compared | Two answers of the fine-tuned model to one prompt, under one principle drawn at random from 16. The probabilities given to "(A)" and "(B)" become a soft label | The same, as a proposal |
| The preference model | A language model that gives a score at the end of a response. The chance that A is preferred is a logistic function of the difference of the two scores | The same form, as a proposal: Enos's own model with a score read at its last token |
| The reward | The preference model's score, minus a small penalty on the divergence from the starting policy. The penalty's weight is 0.001, and the paper says it "might actually be wholly unnecessary" | The same two terms. 1 (b) was put to the owner in minimind's form, where the penalty is added to the loss with a weight of 0.1 and is not taken from the reward. The two weights cannot be compared, and which form Enos takes is open (OI-13). In the paper's form the penalty is a number per token that is known once the answer is written, so the trainer needs only the weight per token and no second term |
| The update | PPO: a clip of 0.2, no discount, no entropy bonus | The policy gradient of question 1. PPO in minimind's form, with a critic that is a second model, does not fit an L4; with a value head on Enos's own model it would |
| Labels for helpfulness | The preference model was also trained on 135,296 comparisons that **people** labelled for helpfulness. Labels from a model for helpfulness are left "for future work" | Enos has none. **Open** |
| The supervised stage | The helpful model criticises and rewrites its own answers under a principle, and a pretrained model is fine-tuned on the rewrites. Its purpose: to get the model "on-distribution" and shorten the reinforcement learning | The behaviour set in fine-tuning. The roadmap's words are "without rewritten answers". **Open** |
| Scale, and what came before | 52B parameters. 182,831 comparisons from the feedback model and 135,296 from people. The preference model was first trained on comparisons made from public sites | 931.1M parameters. A few thousand prompts. No such earlier training of the preference model |

What the papers report that bears on the last row (paper): policies
"over-optimized on the train PM"; runs "cut off early as they became
unstable"; and RL-CAI models that were over-trained into harsh or
boilerplate answers. What helped there, by the authors' own account
qualitatively: rewriting the principles, drawing among 16 of them, and soft
labels in place of 0 and 1. A preference model trained on a few thousand
comparisons, with no earlier training of its own, is weaker than theirs,
and a weak preference model is what a policy learns to exploit.

What that asks of Enos, as proposals:

- **The preference model is tested before it is used.** On comparisons held
  out from its training it has to agree with the judge at a rate registered
  beforehand, or the alignment part does not start. The team's own labels
  on a sample (FR-RLS-08) check the judge the same way.
- **The penalty of 1 (b) and the stop rule on drift** are what keep a policy
  from running after a weak preference model. Here the owner's choice of
  1 (b) over the engineer's 1 (a) is the paper's own safeguard.
- **FR-RLS-10's fallback** stays the last line: a candidate that does not
  pass G4 is not released.

Three consequences of the answers taken together:

- **Memory (arithmetic).** In the phase without gradients the card holds the
  policy's weights and optimizer state, 7.87 GiB, the frozen copy, 1.73, and
  the preference model, 1.73 if it is Enos's own size: 11.3 GiB before the
  caches of the answers being written.
- **The preference model's own training is not designed.** Its loss is on a
  pair of answers and not on tokens, and it needs a score read-out the
  model does not have. A pair in one pass is two sequences, and an L4 held
  two at once only at a context of 1,024 (measured). Which checkpoint it
  starts from, which checkpoint writes the pairs, and whether the one
  trainer trains it are open. The SRS carries this as OI-20.
- **What 3 (b) now buys.** With a preference model the judge is not asked
  during the reinforcement learning: its comparisons are made once,
  beforehand. So 3 (b) no longer saves judge calls. It buys the replay of a
  lost step, at one more commit to the store for every step.
- **The judge's work is bounded and can be checked whole.** One comparison
  or a few per prompt, made once, stored, and open to the team's audit
  before any training uses them.

Four further questions, with the recommendation first:

1. **Is the second answer 2 (a)?** Credit in steps, all of it for being
   right.
2. **Where do labels for helpfulness come from?**
   - (a) The judge labels helpfulness comparisons too, under principles of
     the constitution that are about being helpful, and the team labels a
     sample by hand as the check. The paper leaves model labels for
     helpfulness to future work, so this departs from it. Recommended.
   - (b) The team labels every helpfulness comparison by hand, as the paper
     had people do. The closest to the paper, and as many labels as the
     team has hours for.
   - (c) None. Helpfulness then rests on the constitution's principles and
     on G4's rule that the chat evaluation does not drop.
3. **What is the supervised stage?**
   - (a) The behaviour set as planned, with no rewritten answers, which is
     the roadmap's wording. Recommended.
   - (b) The paper's way: Enos answers, a model criticises the answer under
     a principle and rewrites it, and Enos is fine-tuned on the rewrites.
     The model that rewrites would be the generator, and then it cannot
     also be the judge. The paper found that the criticism step made answers
     better "for small models" and made no noticeable difference for large
     ones; the model meant there is the one that rewrites.
4. **The update: keep 1 (b), or PPO as in the paper?**
   - (a) Keep 1 (b). Its reward is the paper's, and it fits the one trainer
     with one more term in the loss. Recommended.
   - (b) PPO with a value head on Enos's own model. The paper's algorithm.
     It needs a second loss, answers used more than once, and a loop of its
     own or a larger change to the trainer. Nothing about it is costed.

**The owner answered these four on 12 December 2026: yes; 2 (b); 3 (a);
4 (a).** So the tool task pays credit in steps; the team labels every
helpfulness comparison by hand, as the paper had people do, where the
engineer had recommended the judge's labels with a sample by the team; the
supervised stage is the behaviour set, with no rewritten answers; and the
update stays 1 (b). The owner did not change 3 (b).

What the answer on helpfulness carries: the number of such comparisons is
what the team has hours for. A preference model that has seen few of them
knows harmlessness better than helpfulness, and a policy trained against
it learns to evade. The SRS names this as R-19, and asks that the number is
stated in every report (FR-RLS-18).

With these answers the design is decided. What it leaves open is in the
SRS: the learning rate, its schedule, the penalty's weight, the measures
and the margins (OI-13); the judge, where it runs and its terms, the
constitution's text and the number of comparisons (OI-15); and every figure
of cost (OI-17).

**The owner accepted FR-RLS-01 to 19 as drafted on 12 December 2026**, with
the rest of that day's wording. How the preference model is trained stays
open, as OI-20.

**Two further decisions by the owner, later on 12 December 2026.**

- **The penalty is taken from the reward, as the paper does.** The brief
  had put 1 (b) in minimind's form, where the penalty is added to the
  loss, and had left the form open. In the paper's form each answer's
  reward is lessened by a weight times how far the answer has moved from
  the starting checkpoint: the sum, over its tokens, of the log of the
  probability a token was drawn with less the log of the probability the
  starting checkpoint gives it. Both numbers are known once the answer is
  written, so the trainer needs the weight per token and no second term in
  its loss. The paper's weight of 0.001 is the starting value, as a
  proposal; the weight itself stays in OI-13.
- **The labels for helpfulness are hybrid.** In place of the answer 2 (b)
  of the four further questions, every comparison by hand: the team labels
  a part by hand, and the judge labels the rest, which was option (a)
  there. The paper used people's labels only for helpfulness, and names a
  mix of people's and a model's labels as something it could do and did
  not. As proposals: the team's part is drawn at random and its size is
  registered beforehand; where both have labelled a comparison the team's
  label counts; and the agreement between the two is recorded. How many the
  team labels is open, in OI-15.

FR-RLS-16 and FR-RLS-18 state both.

## Not verified

- Nothing in this brief was run. No memory figure for a second model, for a
  key-value cache or for writing many answers at once is measured: each is
  arithmetic on the training figures.
- The three writing speeds in the cost table are assumed. The table shows a
  formula and is not an estimate.
- Whether reinforcement learning helps a model at the G3 line on tool
  tasks, on thinking or on alignment is not known. minimind's step from 12
  to 17 of 20 is its README's and rests on 20 tasks.
- That a step with no signal still moves the weights is read from
  `optim/muon.py` and was not tried. The bound for a replayed step is not
  measured, and neither is the one of 6 December it is modelled on.
- Our own code was read at commit `2f3e98e` by an AI session, not run.
  "A batch with every target masked gives a loss that is not a number" is
  an inference from the code.
- The Constitutional AI paper's appendices, and with them its prompts to
  the feedback model, were not read. Its algorithm and its preference
  model are taken from the earlier paper, of which appendices C to E were
  not read. Neither paper writes out the loss the preference model is
  trained with; a logistic form in the difference of two scores is what
  the earlier one gives for the chance that A is preferred.
- How well a preference model does when it is trained on a few thousand
  comparisons at this size is not known. The papers' own were trained on
  hundreds of thousands, at up to 52B parameters.
- No judge is named, so nothing is known of its size, its speed, its
  licence or its agreement with the team.
- The G0 figures are single measurements, on random tokens, with no
  validation beside them.

## Sources

- The G0 records: [the L4](2026-12-05-g0-report.md),
  [the G4 GPU](2026-12-05-g0-g4-session.md),
  [the A100](2026-12-06-g0-a100-session.md).
- [The rehearsal's first try](2026-12-06-relay-rehearsal-first-try.md) and
  [the smoke run of the trial of deterministic mode](2026-12-06-deterministic-trial-smoke-run.md),
  for what repeats and what does not.
- [The chat stage's plan](2026-12-12-chat-stage-plan.md), for the decisions
  this brief builds on, and [the SRS](../SRS.md), "Reinforcement-learning
  stage".
- [minimind](https://github.com/jingyaogong/minimind):
  `trainer/train_ppo.py`, `train_grpo.py`, `train_agent.py`,
  `rollout_engine.py`, `trainer_utils.py`, `model/model_minimind.py`.
- [nanochat](https://github.com/karpathy/nanochat): `scripts/chat_rl.py`.
- Bai et al., [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073).
- Bai et al., [Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback](https://arxiv.org/abs/2204.05862),
  for the preference model and the reinforcement learning the first paper
  takes over.
