# The chat stage after a comparison with minimind: fine-tuning, tool use, reinforcement learning and thinking

12 December 2026 · FR-DAT-03, FR-DAT-11, FR-FTN-02, FR-FTN-03, FR-FTN-12,
FR-FTN-14 to 23, FR-TUL-01 to 09, FR-THK-01 to 09, FR-RLS-01 to 13,
FR-REP-06, OI-6, OI-12 to OI-19 · no code changed · committed on the branch `chat-stage-plan`, pushed as a pull request into `main`

> This record holds the owner's decisions of 12 December 2026 and the
> wording drafted from them for the SRS and the roadmap. Its part on
> adaptive thinking was written to decide nothing: the owner asked to have
> the options explained before choosing. The owner then chose, and the
> answers stand beside the questions.

## Status, first

No stage after pretraining is built or designed in detail, and none of it
comes before G3. Nothing here was run on a GPU. One thing in it has a
deadline that comes before pretraining: **the Enos tokenizer fixes the
vocabulary, so every token these stages need has to be reserved before the
tokenizer is trained** (FR-DAT-03). The owner accepted the list of reserved
tokens on 12 December 2026. Everything else drafted here was a proposal
until the owner accepted it. The owner asked that the reinforcement-learning
stage be designed first, decided its design the same day from
[a brief](2026-12-12-rl-stage-design-brief.md), and then accepted all of
the day's wording as drafted. **What this record says of
that stage further down is the draft from before those decisions.** The
decided design differs from it in the update, in what the judge does and in
how a step resumes, and it is in the brief and in FR-RLS-01 to 19.

Every fact about another project carries a label:

- **code read**: read in the project's repository on GitHub on 12 December
  2026, by an AI session through a web fetch. Nothing was cloned or run.
- **README**: the project's own claim, not checked against its code.
- **measured**: on a CPU, once, by an AI session, as described under
  Mathematical / Statistical Details.
- **arithmetic** and **inference**: ours, from the above.

## Problem / Motivation

The owner asked for a comparison of Cassandra Enos with
[minimind](https://github.com/jingyaogong/minimind), stage by stage, leaving
mixture of experts aside. minimind is a 64M model that is trained in about
two hours and covers the whole chain: pretraining, chat fine-tuning, LoRA,
DPO, three kinds of reinforcement learning, tool use, reinforcement learning
on tool tasks, a thinking block and distillation.

The comparison found Enos planned in depth up to the end of pretraining and
thin after it:

| Stage | Enos before this record | The gap |
| --- | --- | --- |
| Chat fine-tuning | FR-FTN-01 to 03: start from a base checkpoint, a data mix by config, only reserved tokens | Nothing on the conversation format, on which tokens carry loss, on how the data is checked, or on how settings are chosen |
| Tool use | Reserved tool tokens (FR-DAT-03) and a sandbox that is off by default (FR-INF-04) | No format, no training data, no tool loop, no test |
| Reinforcement learning | The roadmap took it in on 2 December 2026. The SRS still excluded it in its scope, in FR-FTN-14 and in its traceability table | The two documents contradicted each other |
| Thinking | Nowhere | Not planned, and no token reserved for it |

The owner's instructions of 12 December 2026: widen the plan for chat
fine-tuning; plan tool use where minimind is ahead; bring the SRS in line
with the roadmap on reinforcement learning; add adaptive thinking, after an
explanation of how to do it better than minimind does.

## What Changed

| File | Change |
| --- | --- |
| `docs/SRS.md` | Reinforcement learning leaves the out-of-scope list and FR-FTN-14 is withdrawn, keeping its ID. Three new sections: tool use (FR-TUL-01 to 09), thinking (FR-THK-01 to 09) and the reinforcement-learning stage (FR-RLS-01 to 13). Nine requirements on fine-tuning (FR-FTN-15 to 23). FR-DAT-03 reserves system, tool, thinking and spare tokens; FR-DAT-11 is new. FR-FTN-02, 03 and 12, FR-REP-06, the workflow, the gate table, the records, the commands, assumptions A-8 to A-11, risks R-12 to R-17 and open issues OI-12 to OI-19 follow |
| `docs/ROADMAP.md` | The chat stage's sections say what the owner decided: tool use with its test in G4, a reinforcement-learning stage in two parts, and thinking that the model decides on, with its test in G4. Ten open questions where there were eight |
| `CLAUDE.md` | Eight rows in "Decisions already made", a paragraph in "Where the work stands", and the range of open issues |
| `docs/TRACEABILITY.md` | Its list of what is not in scope for the build names the new requirement groups, and says what of the day's wording is accepted |
| `docs/implementations/2026-12-12-chat-stage-plan.md` | This record |

No code, no config, no test and no notebook changed. `README.md` did not
change: it says nothing about the chat stage.

## Implementation Approach

### What was read

**minimind**, branch `master`. Code read: `trainer/train_pretrain.py`,
`train_full_sft.py`, `train_dpo.py`, `train_grpo.py`, `train_agent.py`,
`train_distillation.py`; `dataset/lm_dataset.py`;
`model/tokenizer_config.json` with its chat template;
`model/model_minimind.py`; `scripts/eval_toolcall.py`;
`scripts/serve_openai_api.py`. Partly read: `model/tokenizer.json`, and
`README_en.md` up to its first 120,000 characters. Not read:
`trainer/trainer_utils.py`, `trainer/rollout_engine.py`, `train_ppo.py`,
`train_lora.py`, `model/model_lora.py`, `eval_llm.py`. Not found in the
files read: the list of tools its training data uses, and the script that
produced its tool scores.

**nanochat**, branch `master`, because the roadmap leans on its chat stage.
Code read: `scripts/chat_sft.py`, `scripts/chat_eval.py`,
`scripts/chat_rl.py`, `nanochat/tokenizer.py`, `nanochat/engine.py`,
`tasks/gsm8k.py`, `README.md`. Not read: `nanochat/execution.py` and the
other task files.

### Chat fine-tuning

What the two references do (code read):

| Point | minimind | nanochat |
| --- | --- | --- |
| Data | One file of conversations, 1.6 GB or 14 GB (README), with the tool conversations mixed in | SmolTalk, MMLU's auxiliary training split three times over, GSM8K's training split four times over |
| Tokens that carry loss | The assistant's text, its think block, its tool calls and the end of its turn. Not the system prompt, the tool list, the user's text or a tool's result | The same: assistant text, the tool expression and its delimiters, the end of the turn. Not the user's text or a tool's output |
| A conversation that is too long | Cut on the right at the length limit, without a warning. A cut conversation can lose its end token | Never cut by the packing: a row that cannot be filled is padded, and the padding carries no loss. The renderer does cut a conversation longer than 2,048 tokens |
| System prompt | A separate turn. One of ten is added at random to 20% of conversations without tools | No system token: a system message is joined to the first user message |
| Learning rate | 1e-5 with AdamW, two passes | Starts at 0.8 of the pretraining rate and falls to zero over the second half of one pass. The optimizer state of pretraining is loaded |
| Evaluation during the run | The training loss only, in the script read | Validation loss and a reduced chat evaluation every 200 steps |
| Text typed by a user | See "Not taken" below | Encoded as ordinary text, so it cannot produce a special token |

What Enos now asks for, and why:

- **One renderer, with a version and a hash (FR-FTN-15).** minimind has
  three parsers of one format: the chat template, a regular expression in
  its tool script and another in its server. A model scored through one
  path and used through another is the fault FR-INF-05 already guards
  against for generation. The hash does for the format what FR-DAT-04 does
  for the vocabulary: a result names exactly what it was measured on.
- **Loss on the assistant's tokens only (FR-FTN-16).** Both references do
  this. A tool's result must carry no loss, because at use it comes from the
  tool and not from the model.
- **No conversation is cut (FR-FTN-17).** A conversation cut before its end
  token teaches the model not to stop. Leaving it out, and counting what was
  left out by source, shows what the context length costs.
- **Sources verified and data counted (FR-FTN-18, 19).** The corpus already
  has this (FR-DAT-05). The rules name four removals. The last, a
  conversation in which the assistant calls itself another model, matters
  because the behaviour set teaches identity, and a source written by
  another model may contradict it. Whether any source contains such
  conversations has not been checked.
- **A held-out split, and no test prompt in training (FR-FTN-20).** FR-FTN-08
  asks this for the behaviour test only. A chat evaluation task whose
  questions sit in the training data measures memory.
- **A rehearsal at small size (FR-FTN-21).** The ablations exist so that a
  question is answered at GPT-2 Small size before it is paid for at flagship
  size. The chat stage has more parts that can fail than pretraining has,
  and its settings, the learning rate above all, are chosen today by
  nobody. The base checkpoint must use the Enos tokenizer, because the G1
  and G2 models use GPT-2's, which has none of the reserved tokens. The
  first ablation trains such models.
- **CORE on the chat checkpoint (FR-FTN-22)** shows what fine-tuning cost
  the base model. It is reported, not judged.
- **Lineage (FR-FTN-23).** A chat checkpoint names its base checkpoint, and
  a base checkpoint with another vocabulary is refused.

OI-7, the data mix, stays open. FR-FTN-02 now names three more shares the
mix has to state.

### Tool use

What minimind has (code read unless marked):

- **Format.** The tool list is written into the system turn as one JSON
  object per tool, between text that explains the format in every
  conversation. A call is `{"name": ..., "arguments": {...}}` between
  `<tool_call>` tags, and a result comes back between `<tool_response>` tags
  in a turn of the user's role. The tags are single tokens with ids of their
  own. Several calls in one turn are possible.
- **Data.** About 100,000 conversations written by qwen3-4b over about ten
  simulated tools, mixed into the fine-tuning data (README).
- **Loop.** Generate, find the calls, run them, append the results, generate
  again.
- **Its limits.** `scripts/eval_toolcall.py` has eight tools with fixed
  answers and eight prompts, and computes no score. A call whose JSON does
  not parse is dropped without a word, and the loop has no limit on turns.
  The README says the model's generalisation "is still limited", and that
  thinking and tool calls together are not stable, for lack of training
  conversations that have both. It reports 12 of 20 on its own math tool
  tasks after fine-tuning and 17 of 20 after reinforcement learning; the
  script behind those figures was not found.

What nanochat has (code read): one tool, a calculator. The assistant writes
an expression between two special tokens, the engine evaluates it under a
character whitelist with a three-second limit, and the result is forced into
the token stream between two more. GSM8K's worked solutions supply the
training calls. `nanochat/execution.py`, which runs Python, is not wired
into the engine.

What Enos takes from minimind: tools declared in the conversation and called
by name with arguments (FR-TUL-01), conversations written by an open-weight
model (FR-TUL-04, the owner's decision), and a loop (FR-TUL-07).

What Enos does differently, and why:

- **A compact tool list and no repeated instructions (FR-TUL-02).** The
  context of Enos is 2,048 tokens. Measured, eight tools in minimind's style
  take 744 tokens and its instruction text 105 more, which is 41% of the
  context before the user has said anything. One line per tool takes 173.
  The reserved tokens say what a tool list, a call and a result are, so no
  prose has to.
- **Every call is run on the real tool while the conversation is written
  (FR-TUL-05).** This is the engineer's addition to the owner's decision
  that a model writes the conversations. The tools are functions in the
  repository (FR-TUL-03), so the builder can run the loop: the generator
  writes a call, the registry runs it, and the tool's own result goes back
  to the generator before it writes on. Putting the real result in
  afterwards would not do: the generator would already have written its
  answer, and any later call, around a result it imagined. A model's
  mistakes then do not enter the data as tool results, and a conversation
  with a bad call is rejected. Its mistakes in the final answer are caught
  only where a task has a reference answer, and otherwise by the review
  sample.
- **Kinds of conversation that a test will ask for (FR-TUL-06).** Above all
  the conversation where tools are declared and none is needed. Without it
  a model learns that a tool list means a call.
- **Nothing is dropped silently, and the loop has limits (FR-TUL-07).**
- **A test with pass lines (FR-TUL-09).** It follows the behaviour test:
  fixed, held out, pass lines registered beforehand, and look-alike tasks
  that catch calling too much as the behaviour test's catch refusing too
  much. It needs no judge, because a deterministic tool makes a call and an
  answer checkable by rule. It also measures tools the model never saw in
  training, which is the one honest measure of whether the model reads a
  tool list or has learned the training tools by heart.
- **No code the model wrote is evaluated (FR-TUL-08).** A call runs a
  function of the registry. FR-INF-04 stays as it is, for the case that a
  tool that runs code is ever added. A calculator for Enos would parse
  arithmetic and not hand a string to the interpreter (proposal).

Not taken from minimind, with the reason. The first two are omissions the
owner can overrule:

- An OpenAI-compatible server. A hosted service is out of the SRS's scope.
- Several calls written at once in one turn. The proposed format has one
  call, its result, then the next call, which covers every kind FR-TUL-06
  lists and keeps the loop and the test simple.
- Tags a user can type. minimind's tool and think tags are added tokens
  that are not marked special. In the Hugging Face tokenizers library an
  added token is matched in any input text, so a user who types
  `<tool_call>` most likely produces the tag's own token (inference, not
  tried). FR-DAT-11 rules this out for Enos, as nanochat's tokenizer does.

**The reserved tokens**, for FR-DAT-03, proposed by the engineer and
accepted by the owner on 12 December 2026. The SRS now carries the list. nanochat reserves 9 and
has no system turn; minimind has 9 spare ones.

```
<|bos|>
<|system_start|>     <|system_end|>
<|user_start|>       <|user_end|>
<|assistant_start|>  <|assistant_end|>
<|tools_start|>      <|tools_end|>
<|call_start|>       <|call_end|>
<|result_start|>     <|result_end|>
<|think_start|>      <|think_end|>
16 spare tokens with no meaning yet
```

**One conversation in the proposed format**, to show what carries loss.
Only the lines marked `+` do:

```
  <|bos|><|system_start|><|tools_start|>
  unit_converter(value: number, from_unit: string, to_unit: string) - convert a value between units
  get_current_weather(location: string) - the current weather for a city
  <|tools_end|><|system_end|>
  <|user_start|>How far is 26.2 miles in kilometres?<|user_end|>
  <|assistant_start|>
+ <|call_start|>{"name": "unit_converter", "arguments": {"value": 26.2, "from_unit": "miles", "to_unit": "kilometres"}}<|call_end|>
  <|result_start|>{"value": 42.16, "unit": "kilometres"}<|result_end|>
+ 26.2 miles is about 42.16 kilometres.<|assistant_end|>
```

The result sits inside the assistant's turn, as nanochat's tool output does,
and not in a turn of the user's role as in minimind. Both are proposals.

### The reinforcement-learning stage

What was contradictory: the roadmap's commit of 2 December 2026 took
reinforcement learning out of its out-of-scope table and said in its message
that the SRS was unchanged. The SRS has excluded it since, in three places.

What the roadmap chose on 2 December is **alignment** by reinforcement
learning: Enos writes answers and a judge outside Enos scores them against
the constitution. What minimind calls agentic reinforcement learning is a
different thing: **tool tasks** over several turns, rewarded by checking the
final answer. The roadmap did not mention it. The owner decided on
12 December 2026 to have both, tool tasks first.

What the references do (code read):

| Point | minimind, `train_agent.py` | nanochat, `chat_rl.py` |
| --- | --- | --- |
| Task | Tool tasks over up to three turns, on six tools with fixed answers | GSM8K questions, with the calculator |
| Reward | Rules: tags matched, the number of calls against the number needed, the share of reference values found in the final text, a penalty for not finishing and for repetition. A reward model scores only the episodes with no tool call. Clipped to −3…3 | 1 if the final number equals the reference, else 0 |
| Answers per prompt | 4 | 16 |
| Update | CISPO by default, with a penalty on the divergence from a reference model that is not trained | Close to plain REINFORCE: reward minus the group's mean, no clip, no penalty, no second model |
| Learning rate | 3e-7 | 0.05 of the pretraining rate, falling to zero |
| What it reports | 12 of 20 before, 17 of 20 after, and "more willing to fabricate on open-ended Q&A" (README). "Convergence failure, reward hacking, and multi-turn context misalignment" were met on the way (README) | Pass@k on 400 held-out questions during the run |

What Enos asks for, and why:

- **Tool tasks first (FR-RLS-13).** Their reward is a rule and needs no
  outside model, no licence and no review of a judge. Everything the
  alignment part needs besides the judge is built and tried there first:
  writing answers through the one inference engine (FR-RLS-02), resuming a
  step under the relay (FR-RLS-03), the update, the comparison.
- **A reward is registered, as a pass line is (FR-RLS-04).**
- **No reward for form alone (FR-RLS-06).** minimind pays for a think block
  of the right length and for a single closing tag, whatever the block
  says, and its README names reward hacking among its troubles. A term for
  form is allowed only where it cannot outweigh the term for a right answer.
- **The judge is checked, and is not the only grader (FR-RLS-07 to 09).**
  The owner's rule of 2 December stands: the judge writes no training text.
  Two additions are the engineer's. The team scores a sample of what the
  judge scored. And a model trained on a judge's scores is not then graded
  by that judge alone, since a pass would show only agreement with it. This
  narrows OI-8 without settling it.
- **Judged on held-out tasks, with the fine-tuned model as the fallback
  (FR-RLS-10).** The owner's decision: G4 stays the one gate. The stage has
  two parts, so there are up to three candidates. The engineer's wording
  makes the comparison after each part: a part's checkpoint becomes the
  candidate, and the start of the next part, only if it passes G4 and beats
  the candidate before it. minimind's own
  result is the reason for the comparison's second half: its agent scored
  better on tool tasks and made up more in open questions.
- **A report of how far the model moved (FR-RLS-11)**, so that drift is
  seen during the run and not at G4.

Three things stay open, and the engineer's view on the first is a view and
not a decision:

- **The algorithm (OI-13).** nanochat's update holds one model in memory and
  has nothing that keeps the model near where it started but a small
  learning rate. minimind's keeps a second model, not trained, as the reference
  for a penalty, which for the flagship is about 1.9 GB more in bf16
  (arithmetic) and a second forward pass. PPO with a critic trains two models, and minimind's README puts it
  at 1.5 to 2 times the memory. On a card where the flagship fits at one
  sequence per pass, the simplest comes first, and FR-RLS-11's report shows
  whether the penalty is needed.
- **Whether the stage drives the one trainer (OI-14).** A step is no longer
  "read a batch, take the loss": it writes answers first. The design rule
  "one trainer" either stretches to that or gains an exception, and that is
  the owner's. A step done again after a lost session asks the judge again,
  and a judge may not score the same way twice, so a resumed run of the
  alignment part can differ from an uninterrupted one (OI-15).
- **The cost (OI-17).** Nothing is estimated: not the stage, not the making
  of the tool conversations, not the rehearsal of FR-FTN-21. One figure for
  scale:
  nanochat's defaults write up to 65,536 tokens per update (arithmetic,
  below). How fast the flagship writes on an L4 has not been measured.

### Adaptive thinking: how minimind does it

Code read, in the chat template, `dataset/lm_dataset.py`, `train_grpo.py`
and `train_agent.py`:

- Every assistant turn has a think block. It is empty by default:
  `<think>`, two line breaks, `</think>`.
- **The caller decides, not the model.** A flag in the template,
  `open_thinking`, ends the prompt either with an open `<think>`, so the
  model has to think, or with the empty block, so it cannot.
- In fine-tuning, the empty block is removed from 80% of the conversations
  that have one. The README says a thinking ratio is sampled in
  fine-tuning; in the code that ratio exists only in the
  reinforcement-learning data.
- In reinforcement learning the flag is drawn at random, and the reward
  pays for form: +1.0 for a think block whose length is between 20 and 300,
  +0.25 for exactly one closing tag. Nothing asks whether the answer was better for
  the thinking.
- Thinking and tool calls together are not stable, for lack of
  conversations with both (README).
- Nothing measures whether thinking helps.

So "adaptive" there means a switch the caller holds, and a block that was
rewarded for its length.

### Adaptive thinking: how Enos could do it better

Six parts. The first is the only one with a deadline.

1. **Reserve the tokens now.** `<|think_start|>` and `<|think_end|>`, with
   the spare ones, in FR-DAT-03. Done in the draft.
2. **Let the model decide, with the caller able to overrule.** Three modes.
   *Off*: the engine never lets the model write `<|think_start|>`. *On*:
   the renderer writes it. *Auto*: neither, and the first token the model
   writes after `<|assistant_start|>` is `<|think_start|>`, the start of a
   tool call, or the first token of its answer. The decision is then one
   token, so its probability can be read, reported and given a threshold.
   This is what "adaptive" should mean. No empty block is ever written:
   minimind closes one to switch thinking off, and a first draft of this
   plan did too. A conversation without thinking has no block at all in
   training, so a model switched off that way would answer from a start it
   never saw, and the on-against-off test would measure that as well. A
   block sits once, at the start of a turn, before any tool call
   (FR-THK-01).
3. **Thinking text that can be checked.** Three sources, in the order of how
   well they can be checked: tasks whose steps a program knows (arithmetic
   in steps, counting letters, chains of unit conversions, tool tasks of
   several calls), where the program writes the steps; datasets that ship
   worked solutions, as GSM8K does; and the open-weight generator, whose
   reasoning cannot be run against anything, only its final answer and its
   calls. An example gets thinking when its task has more than one step,
   and none when it has one. Conversations with thinking and a tool call in
   one answer are in the data from the start (FR-TUL-06), which is what
   minimind says it lacks.
4. **Make it pay in the reinforcement-learning stage.** In the tool-task
   part the reward is already a checked answer. Subtract a small cost for
   every thinking token. For one prompt, some of the sampled answers think
   and some do not, and the update moves the first token towards whichever
   earned more. The model then learns to think where thinking buys a right
   answer and to skip it where it does not. No term pays for the block
   itself (FR-RLS-06).
5. **Measure it, with pass lines registered beforehand.**
   - *Does it help?* Accuracy on held-out checkable tasks with thinking
     forced on, against forced off. If on is not better by a registered
     margin, the block is decoration.
   - *Is it adaptive?* In auto mode, the share of answers that think on
     easy tasks against hard ones, and auto's accuracy and tokens spent
     against the two forced modes.
   - *Is it used?* Swap the think block for one from another task and see
     whether the answer changes. If it does not, the answer does not rest on
     the thinking.
   - *With tools.* The tool test once more with thinking on.
6. **Keep it out of the way.** Thinking spends the context. A limit on its
   length, and the thinking of earlier turns left out when a conversation is
   rendered again, in training as in use.

**What to expect.** The roadmap says a model at the G3 line scores close to
zero on GSM8K. At that grade thinking may turn out to be form only. The
on-against-off test is how that is found out, and the plan should say now
what happens then. The engineer recommended that Enos then ships with
thinking off and the report says so. The owner decided otherwise: the
thinking test is part of G4. See the answers below.

## Mathematical / Statistical Details

**Token counts (measured).** Text was encoded with the GPT-2 vocabulary the
repository vendors, on a CPU, on 12 December 2026, with a script that is not
in the repository. The eight tools carry the names of minimind's
`eval_toolcall.py`; their descriptions and schemas were written for the
measurement. Delimiters count as zero, since in Enos they are reserved
tokens. Enos's own tokenizer is not built and its counts will differ.

| What | Tokens |
| --- | --- |
| One tool as a JSON schema in the OpenAI style | 69 to 124, mean 93.0 |
| Eight such tools | 744, which is 36.3% of 2,048 |
| minimind's instruction text around the list | 105 |
| Eight tools and that text | 849, which is 41.5% of 2,048 |
| One tool as one line | 15 to 29, mean 21.6 |
| Eight such tools | 173, which is 8.4% of 2,048 |
| A call and its result, three examples | 54, 31 and 56 |
| A block of thinking of three sentences | 53 |

The JSON schemas came to 3.71 characters per token.

**The reinforcement-learning updates the references use**, so that OI-13 can
be discussed without their code. For one prompt, K answers are sampled; r_k
is the reward of answer k, π the model being trained and log π(t) its log
probability of the token it wrote at position t.

- nanochat (code read): A_k = r_k − mean(r). The loss is
  −Σ_k A_k Σ_t log π(t), divided by the number of tokens written.
- GRPO as minimind has it (code read): A_k = (r_k − mean(r)) / (std(r) +
  0.0001). With ρ_t the ratio of π(t) to the probability the answer was
  sampled with, the loss per token is −min(ρ_t A_k, clip(ρ_t, 1 − ε,
  1 + ε) A_k) + β·D_t, where D_t estimates the divergence from the
  reference model. ε = 0.2 and β = 0.1 by default.
- CISPO as minimind has it (code read): the loss per token is
  −(min(ρ_t, ε_high) · A_k · log π(t) − β·D_t), with the first factor held
  constant in the gradient and ε_high = 5.0. It is the default in both of
  minimind's scripts.
- A cost on thinking (proposal): r_k = c_k − λ·n_k, where c_k is 1 for a
  right answer and 0 otherwise, n_k the number of thinking tokens in answer
  k, and λ small enough that no amount of thinking within its limit costs as
  much as a right answer earns.

**Arithmetic.**

- A frozen copy of the flagship in bf16: 931.1M parameters × 2 bytes =
  1.86 GB, before the activations of its forward pass.
- nanochat's defaults: 16 questions × 16 answers × up to 256 new tokens =
  up to 65,536 tokens written per update.
- How fine a pass line a test can carry. A share p measured on N tasks has a
  standard error of √(p(1 − p)/N). At N = 400 and p = 0.5 that is 2.5
  points, and the difference of two such shares measured apart has 3.5. For
  two shares measured on separate tasks, a margin below about 7 points on
  400 tasks cannot be told from chance. Thinking on against thinking off is
  measured on the same tasks, so that comparison is paired: its spread
  depends on how many answers change between the two modes, and it can be
  much smaller than 3.5 points. OI-19 has to set the margin from the paired
  count, which nobody has yet. minimind's 20 tasks give a standard
  error of 11 points at p = 0.5, and its step from 12 to 17 of 20, which is
  25 points, is about 1.8 standard errors of the difference (13.6 points,
  taking the two shares as measured apart). This bears on OI-12, on OI-19 and on the size of both tests.

## Design Decisions

**The owner's, on 12 December 2026**, each put as a question with the
engineer's recommendation first:

| Question | Decision | The other options |
| --- | --- | --- |
| Which reinforcement learning the SRS specifies | Both, tool tasks first. The engineer's recommendation | Tool tasks only, withdrawing the judge of 2 December; alignment only, as the roadmap read |
| Where the stage sits against G4 | G4 stays the one release gate, and the fine-tuned model is the fallback. The engineer's recommendation | A new gate G5; G4 measured only after the stage, with no fallback |
| Who writes the tool conversations | An open-weight model, as minimind did | A program, which the engineer had recommended; a program for the calls and a model for the wording of requests |
| Whether a failed tool test holds the release | Yes: the tool test is part of G4 | To report it and claim tool use only if it passed, which the engineer had recommended |
| Who decides whether Enos thinks | The model when it is left alone, and the caller can force thinking on or off. The engineer's recommendation | The caller only, as in minimind; the model only |
| Where the thinking text for training comes from | Programs, worked solutions and the generator, with the generator's kept only where the final answer checks. The engineer's recommendation | Programs and worked solutions only; the generator only |
| What happens if thinking does not help | The thinking test is part of G4, so the release is held | To release with thinking off and say so, which the engineer had recommended |
| The reserved tokens of FR-DAT-03 | Accepted as listed: 15 with a meaning and 16 spare | To change the list |
| Whether that acceptance covers the rest of the drafted wording | No: the reinforcement-learning stage is designed first, and the rest is accepted after it. The owner's own answer | The tokens only, with the rest read in the SRS, which the engineer had recommended; everything drafted |
| The rest of the day's wording, once that stage was designed | Accepted, all of it, as drafted | To read the SRS first, which the engineer had recommended; all except the reinforcement-learning stage |

Also the owner's, the same day, as instructions: the plan for fine-tuning is
widened; the SRS follows the roadmap on reinforcement learning; Enos gets
adaptive thinking.

**What the last two decisions carry with them.** A model writes the tool
conversations, so OI-6 now blocks tool use as well as the behaviour set, and
A-8 names what happens if too little of its output survives the check. The
tool test is in G4, so a model that cannot call tools well enough holds the
release although its behaviour test passes: A-9 and R-12. Whether a model
at the G3 line can pass is not known.

**The engineer's, within the working rules, as proposals, which the owner
accepted as drafted on 12 December 2026:** every requirement of FR-FTN-15 to 23, FR-TUL-01 to 03
and 05 to 09, FR-RLS-01 to 12, FR-DAT-11, and FR-THK-01, 03, 04, 06, 07 and 09
with the measures FR-THK-08 lists; the values marked "(proposed)";
the format shown above; and the choice to keep
FR-FTN-14's ID as a withdrawn row, as FR-RLY-17 kept its ID when it became
optional.

**Not settled here:** OI-5 to OI-9, which this record does not touch beyond
OI-6's wider reach and the limit FR-RLS-09 puts on OI-8.

**The diagrams were not redrawn.** The five images in `docs/img/` show the
design of 1 December 2026, and no source for them is in the repository. The
SRS says beside each one what it does not show.

## Questions for the owner: thinking

These decide the design of thinking (OI-16). The recommendation comes first
in each.

1. **Who decides whether Enos thinks?**
   - (a) Both: the model decides when left alone, and the caller can force
     thinking on or off. Recommended.
   - (b) The caller only, as in minimind.
   - (c) The model only.
2. **Where does the thinking text for training come from?**
   - (a) Programs and worked solutions for what they can cover, and the
     open-weight generator for variety, kept only where the final answer
     matches a reference and every call runs. Recommended, and in line with
     the decision on tool conversations.
   - (b) Programs and worked solutions only. The most checkable, the least
     varied.
   - (c) The generator only, as minimind's data was made.
3. **If the on-against-off test shows that thinking does not help, what
   happens?**
   - (a) Enos is released with thinking off by default, and the report says
     so. The thinking test has registered lines and does not hold the
     release. Recommended.
   - (b) The thinking test joins G4, as the tool test has.

**The owner answered on 12 December 2026: 1 (a), 2 (a), 3 (b).** The first
two are the engineer's recommendations. On the third the owner chose the
other option: the thinking test is part of G4. FR-THK-01 to 09 specify
thinking from these answers, and OI-16 is resolved.

What the third answer carries. If thinking does not make a model at the G3
line more often right, G4 fails, and the chat release is held although the
behaviour test and the tool test pass (A-11, R-17). Nobody has measured an
effect of thinking at this size: minimind does not, and the roadmap expects
a model at the G3 line to score close to zero on GSM8K. Two things soften
it. The rehearsal at small size (FR-FTN-21) shows early whether thinking
helps. And which of the thinking test's measures carry a pass line is open
(OI-19): that choice, the owner's, decides how hard this part of the gate
is.

## Verification

- The SRS and the roadmap were edited by scripts that write nothing unless
  every passage to be replaced occurs exactly once: 84 replacements in the
  SRS and 31 in the roadmap, in five passes. The second pass followed a
  review of the draft and changed FR-TUL-05, FR-RLS-10, OI-15 and OI-17.
  The third added thinking after the owner's answers. The fourth followed
  a second review: it changed the modes of FR-THK-02, placed the block in
  FR-THK-01 and added FR-THK-09. The fifth recorded the owner's acceptance
  of the reserved tokens.
  The scripts are not in the repository.
- Checked after the edits, on a Windows laptop: no requirement ID occurs
  twice in the SRS's tables; the open issues run from OI-1 to OI-19; the
  workflow table has eleven rows, as its sentence says; the roadmap lists
  ten open questions and one settled, as its sentence says.
- No test reads `docs/SRS.md`, `docs/ROADMAP.md` or `CLAUDE.md`, and no
  code changed. `scripts/check.sh` was run from Git Bash on a Windows
  laptop, on its CPU, after the last edit: every check passed, and the tests
  gave 897 passed and 2 skipped in 299.71 seconds. The two skipped are the
  `torch.compile` tests, which need the Microsoft C++ compiler on Windows.
  The files were not committed when it ran.
- After the owner's acceptance of the reserved tokens the five documents
  were edited once more. `scripts/check.sh --no-tests` and
  `tests/test_repo_hygiene.py` were then run on the same laptop: all checks
  passed, and the 10 tests passed.

Not verified:

- Nothing in this record was run on a GPU, and no part of the chat stage
  exists as code.
- What minimind and nanochat do was read on the web and not run. The files
  listed as not read may hold details that differ from the README.
- The token counts are for the GPT-2 vocabulary and for text written for the
  purpose.
- Whether a model at the G3 line can call tools, or gains anything from
  thinking, is not known.
- No licence was read: not SmolTalk's, not GSM8K's, not any generator's or
  judge's.

## Related Docs

- [SRS](../SRS.md): "Fine-tuning and behaviour set", "Tool use", "Thinking",
  "Reinforcement-learning stage", FR-DAT-03 and FR-DAT-11, open issues
  OI-12 to OI-19.
- [Roadmap](../ROADMAP.md): "After pretraining" and "Open questions".
- [The reinforcement-learning stage: constraints, options and questions](2026-12-12-rl-stage-design-brief.md),
  the brief from which the owner decided that stage's design on the same
  day. FR-RLS-01 to 13, as this record describes them, became FR-RLS-01 to
  19 with those decisions.
- [The decisions of 5 December 2026](2026-12-05-paid-compute-decisions.md),
  the last record of this kind.
- [minimind](https://github.com/jingyaogong/minimind) and
  [nanochat](https://github.com/karpathy/nanochat), as read on 12 December
  2026.
