# Cassandra Enos Roadmap Plan

1 December 2026 · Mert Efe Şensoy

Revised on 5 December 2026 after the owner's decisions of that day: compute is bought on one account, and the estimate is now 265–500 L4-hours. See [the decision record](implementations/2026-12-05-paid-compute-decisions.md), which also lists the places below that still describe the earlier plan. The text of 1 December is in the repository's history.

Revised on 12 December 2026 after the owner's decisions of that day, which followed a comparison with [minimind](https://github.com/jingyaogong/minimind): tool use is planned as minimind has it, with its test in G4; the reinforcement-learning stage has two parts, tool tasks first and then alignment; and adaptive thinking is added, with the model deciding when to think and its test in G4. See [the record](implementations/2026-12-12-chat-stage-plan.md). The owner accepted the tokenizer's reserved tokens the same day, and decided the design of the reinforcement-learning stage from [a brief of options](implementations/2026-12-12-rl-stage-design-brief.md). The owner then accepted the rest of the wording drafted that day, as drafted. All of it is work on paper and displaces nothing on the path to G1.

Cassandra Enos is a dense language model to be trained on Google Colab compute bought on one account, its cost shared by a team of four students. The goal is to beat OpenAI's original 1.5B-parameter GPT-2 on the CORE benchmark and release the result as a small chat model. Nothing in this plan has been run yet.

## At a glance

| Item | Plan |
| --- | --- |
| Goal | A CORE score above 0.2565, the score of OpenAI's original 1.5B-parameter GPT-2 |
| Hardware | Paid Google Colab compute on one account, on an L4 or an A100. Which card carries G3 comes from the shape probe |
| Architecture | A dense transformer on the public speedrun backbone |
| Training method | Relay: one run resumed across sessions from checkpoints in a shared store |
| End state | A small chat model that can call tools and think before it answers, aligned by a behaviour set and a reinforcement-learning stage |
| Estimated compute | 265–500 L4-hours, or 450–970 Colab compute units. Both are estimates, and neither includes the reinforcement-learning stage |
| Home | A repository dedicated to Cassandra Enos |
| Status | The software is under construction. Nothing has been run or timed on a GPU |
| Name | Enos is the ancient Greek word for [year](https://atlas.perseus.tufts.edu/dictionaries/entry/urn:cite2:scaife-viewer:dictionary-entries.atlas_v1:lsj-35980). A later generation would be written Cassandra Enos 2 |

## Starting point

The model Cassandra has released so far does not match GPT-2, so the first gate of this roadmap is the first like-for-like crossing of that line. cassandra-200m-text8 is a character-level model that scores 1.336 bits per character on text8; [its model card](https://huggingface.co/mertefesensoy/cassandra-200m-text8) lists GPT-2 117M at 1.17 zero-shot and says the model does not match it.

Cassandra Enos changes the footing: subword tokens instead of characters, a curated web corpus instead of text8, and public benchmarks that anyone can rerun.

## Why train from scratch

The aim is a model that belongs to the team alone: every weight trained by us, from nothing, on compute the team pays for. The aim is not the most useful small assistant for some task. The owner stated this on 2 December 2026.

That choice has a known cost. Fine-tuning an open small model would give a stronger assistant for far less compute. [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) is the reference point: 0.49B parameters, a 32,768-token context, an Apache 2.0 licence, from a family pretrained on up to 18 trillion tokens. Its publisher reports 47.5 on MMLU, 41.6 on GSM8K and 30.5 on HumanEval for the base model. A model at GPT-2 XL's CORE score, which is the G3 target, scores close to zero on the last two.

So Cassandra Enos is not positioned on capability. What it offers is a model trained from scratch on student Colab budgets, with public benchmarks, pass lines registered beforehand, a run log of every hour spent, and a written account of what was and was not tested. No pretrained weights from another model are used at any stage.

## Gates

Cassandra Enos passes five gates, and the first four use public definitions so anyone can check the result.

| Gate | Definition | Record on 8×H100 | L4 estimate |
| --- | --- | --- | --- |
| G0 Shape probe | A first contact with a GPU, then what fits, how fast, and what a step costs, on the L4 and the A100, with our own model | none | about 1 h on the L4 and 20 min on the A100 |
| G1 GPT-2 Small line (124M) | Validation loss ≤ 3.28 on FineWeb ([modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)) | 0.67 min | 3–6 h |
| G2 GPT-2 Medium line (350M) | Validation loss ≤ 2.92 on FineWeb ([modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)) | 17.4 min | 30–50 h |
| G3 GPT-2 XL line (1.5B) | CORE > 0.2565 ([nanochat](https://github.com/karpathy/nanochat) time-to-GPT-2) | 1.65 h | 180–350 h |
| G4 Chat release | Passes a behaviour test, a tool test and a thinking test registered beforehand, with no drop in chat evaluation | none | 10–25 h, without the reinforcement-learning stage |

The L4 column is an estimate, not a measurement. It scales each record by nominal bf16 throughput and adds a 1.5–2× margin, because the records use FP8 and Flash Attention 3, which an L4 cannot run. The G3 figure is the exception: the owner re-estimated it on 5 December 2026 by flop arithmetic, from 130–260 h.

Only the model that passes G3 and G4 is named and released. The G1 and G2 runs are internal checkpoints.

## Roadmap

The work runs in eight steps and comes to roughly 265–500 L4-hours. Every hour figure is an estimate. The reinforcement-learning stage in step 7 has no estimate and is not in that total.

1. G0. The paying account buys the first pack and checks that the L4 and the A100 can be selected. Then the shape probe: a first contact with the dense baseline, and a grid of model shapes on random tokens. About 1 h on the L4 and 20 min on the A100.
2. Port the dense baseline and the evaluation scripts, then pass the relay acceptance test. About 5–10 h.
3. G1. 3–6 h.
4. Ablations in dependency order: data and tokenizer, context length and batch size, public tricks, hashed n-gram table. 35–53 h.
5. G2. 30–50 h.
6. Check that the flagship size fits an L4, then pretrain Enos by relay and measure G3. 180–350 h.
7. Chat fine-tuning with the behaviour set and the tool conversations, then the reinforcement-learning stage: tool tasks first, then alignment. Chat evaluation, the behaviour test, the tool test and the thinking test. 10–25 h for fine-tuning and evaluation.
8. G4. Release Cassandra Enos with a report of what was and was not tested.

## Compute

Compute is bought on one Colab account, which carries the flagship run, and the team shares the cost. The owner decided this on 5 December 2026, when every member's account turned out to be a free one that offers only a T4. Colab's FAQ also disallows using several accounts to work around usage limits.

The purchase order, at the prices that account's pages showed on 5 December 2026:

1. One Pay As You Go pack: 100 units for ₺165.60. It shows whether the L4 and the A100 become selectable. If they do not, the plan stops there.
2. Colab Pro+, ₺826.80 a month for 600 units, with background execution up to 24 hours, when the ablations and G2 are ready to start.
3. A second Pro+ month only if G3 is still running.

That is ₺165.60 for 100 units, ₺992.40 for 700 and ₺1,819.20 for 1,300. Units expire after 90 days, so nothing is bought ahead of need.

By nominal bf16 throughput alone, about 990 TFLOPS for an H100 and 121 for an L4, 100 L4-hours equal roughly 1.5 hours on the 8×H100 node the public records use.

- **The budget in units.** 265–500 L4-hours at 1.7–1.94 units an hour is 450–970 units. The rates are other people's measurements and have been rising: [one measurement from March 2026](https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/) put Colab's L4 at 1.71 compute units per hour. The account's own burn rate is read after the first purchase.
- **The A100 may train more per unit.** The same source lists the A100 (40 GB) at 5.40 units per hour, 3.16× the L4's rate, and measured it at 2.75× to 4.7× the L4's speed depending on sequence length. The shape probe settles this with our own model.
- **The T4 is not used for gate runs.** It is the cheapest per hour at 1.19 units, but it has 15 GB of usable memory and no bf16 support.

Proposed split of hours until G2 passes: about 60% ablations, 30% gate runs, 10% reserve. After G2, most hours go to the G3 run.

## Architecture

Cassandra Enos is a dense transformer built on the public speedrun backbone. The block design comes from proven public recipes, and the project's own work goes into what still pays on everyday hardware.

**Baseline.**

- Backbone: the portable part of the public stack. RoPE, QK-norm, RMSNorm, ReLU² MLPs, untied input and output embeddings, zero-initialised projections, value embeddings and a logit soft-cap. Muon for matrices, AdamW for embeddings, bf16 compute on fp32 weights. Cassandra already uses RoPE and Muon.
- Excluded: FP8, Flash Attention 3 and custom kernels, which the current records rely on and an L4 cannot run.
- One size dial: depth sets the model size, as in [nanochat](https://github.com/karpathy/nanochat), so one recipe scales from the G1 model to the flagship.

**Sizes by gate.** A class is defined by the model's shape, not by its parameter count. The totals below are larger than the GPT-2 models they are named after, because the baseline has untied input and output embeddings and three value-embedding tables, each the size of the vocabulary times the width. The counts are exact for the configs in the repository and were computed, not measured on a GPU.

Weights, gradients and momentum take about 12 bytes per parameter, so a model near one billion parameters needs about 12 GB before activations. That is arithmetic, not a measurement.

| Gate | Model class | Note |
| --- | --- | --- |
| G1 | GPT-2 Small class by shape: depth 12, width 768. 84.9M parameters in the transformer blocks and 277.9M in total | OpenAI's GPT-2 Small has 124M parameters; its validation loss is the 3.28 line |
| G2 | GPT-2 Medium class by width: depth 16, width 1,024 under the one-dial rule. 201.3M parameters in the blocks and 458.6M in total | OpenAI's GPT-2 Medium has 350M parameters in 24 layers of the same width; its validation loss is the 2.92 line. The depth is confirmed when G2 is prepared |
| G3, Cassandra Enos | nanochat's current GPT-2-grade recipe uses depth 24 to 26. At depth 24 with a 32,768-token vocabulary the count is 931.1M | Whether that fits a 22.5 GB L4 at a usable batch size is the first thing to measure |

**Ablations before G2.** Four ablations run on a GPT-2 Small-size model, compared at equal L4-hours, in dependency order. Hour figures assume one L4-hour per run and are estimates; together they come to 35–53 hours.

| Order | Ablation | What it settles | Estimate |
| --- | --- | --- | --- |
| 1 | Data and tokenizer | ClimbMix against FineWeb, and vocabulary size, with the reserved tokens in place | 8–12 h |
| 2 | Context length and batch size | 1,024 against 2,048 tokens of context under 22.5 GB of memory | about 6 h |
| 3 | Public tricks on an L4 | Which record techniques still pay without FP8, Flash Attention 3 and custom kernels | 15–25 h |
| 4 | Hashed n-gram table | Whether spare L4 memory can stand in for compute. The current [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) record uses an 84.6M-row table, and this continues Cassandra's n-gram prior work | 6–10 h |

## Relay training

One training run is resumed across Colab sessions from checkpoints in a shared store, so the hours of every session add up to a single sequential run with no averaging penalty. The relay was designed to hand a run between four accounts; with compute on one account it is crash recovery between that account's sessions, and its protocol is unchanged. The parallel alternative, [CASSANDRA Chorus](https://github.com/mertefesensoy/CASSANDRA-Chorus), measured a 10.8% bits-per-character penalty on text8 in its Stage 0 simulation, about 6 points of it from local averaging.

Proposed protocol:

1. A checkpoint holds everything needed for exact resume: weights, optimizer state, schedule step, data cursor, RNG state, config hash and code commit.
2. Checkpoints go to one shared store every 20–30 minutes and at the end of each session.
3. A baton file names who holds the run. A runner claims it, resumes, trains, uploads and releases. Nobody trains without holding it.
4. Each segment appends one line to the run log: account, GPU type, start and end step, tokens per second, units spent.
5. Acceptance test before any gate run: one run split into four relay segments must match an uninterrupted run of the same seed within between-seed noise.

Things to plan for:

- A checkpoint for a model near one billion parameters, with momentum, is about 7–9 GB, so the store needs room for at least two.
- Sessions can end without warning; work since the last checkpoint is lost.
- A run is expected to stay on one GPU type. Since 5 December 2026 the acceptance test needs no mixed-GPU relay: Colab gave no A100. Before a run is moved to another GPU type, one such relay is run and must be within the spread between seeds.

## Data, tokenizer and evaluation

Cassandra Enos trains on subword tokens from a curated web corpus, because every comparator is a subword model. Data choice also moves results more than most block changes: [nanochat](https://github.com/karpathy/nanochat)'s switch to NVIDIA ClimbMix alone cut its time-to-GPT-2 from 2.76 h to 2.02 h.

Data and tokenizer:

- G1 and G2 use FineWeb and the GPT-2 tokenizer, because the 3.28 and 2.92 lines are defined on them. Validation loss per token is not comparable across tokenizers.
- Enos's corpus and vocabulary size are settled by the first ablation. nanochat's current recipe uses ClimbMix and a 32,768-token vocabulary. CORE does not depend on the tokenizer, so the tokenizer is ours to choose.
- The tokenizer reserves 31 tokens before pretraining, because the vocabulary is fixed from then on: 15 for the turns of a conversation, a tool list, a tool call, a tool result and a block of thinking, and 16 spare ones. The owner accepted the list on 12 December 2026; it is in the SRS under FR-DAT-03.
- English only, matching the comparators.

Evaluation rules:

- Each gate has a registered pass line before its run starts.
- G3 reports CORE from nanochat's evaluation script on all tasks, with no per-task caps.
- Ablations run three seeds and are compared at equal L4-hours, not equal steps or equal FLOPs.
- A gate run may be single-seed and must say so.
- Every reported result states GPU type, hours, tokens, seeds and what was not tested.

## After pretraining

Cassandra Enos is released as a chat model that can call tools. G3 is measured on the base model first, and the stages below come after it.

1. Pretraining gives a base model that only continues text. G3 is measured here.
2. Chat fine-tuning turns it into an assistant and teaches it to call tools. [nanochat](https://github.com/karpathy/nanochat) does this in one supervised stage that teaches the conversation tokens, tool use and multiple choice.
3. A small behaviour set rides in the fine-tuning data.
4. A reinforcement-learning stage follows, in two parts: tool tasks, where a rule checks the answer, and then alignment, where the reward comes from a preference model of the team's own, trained on an outside judge's comparisons of Enos's answers against the team's constitution.
5. Chat evaluation, a behaviour test, a tool test and a thinking test, then release with a report of what was and was not tested. A model from the reinforcement-learning stage is released only if it passes G4 and beats the one before it. Otherwise the last model that passed is released.

**The behaviour set.**

| Question | Plan |
| --- | --- |
| What it covers | Identity, honesty about limits, and refusals of clearly harmful requests |
| Who writes it | The team writes a short specification and about 100 seed conversations. An open-weight model expands them to a few thousand, and the team reviews a sample |
| What the test checks | A held-out prompt suite with pass lines registered beforehand: identity, limits, refusals, and harmless look-alikes to catch over-refusal. The chat evaluation score must not drop |
| If it fails | The chat model is held, fixed and retested. The base model and its G3 result can be published in the meantime |

**Tool use.** Decided by the owner on 12 December 2026, after a comparison with [minimind](https://github.com/jingyaogong/minimind), a 64M model that calls tools declared in the conversation.

| Question | Plan |
| --- | --- |
| What it covers | A conversation declares its tools. The assistant asks for one by name with arguments, gets the result back, and answers. Several calls in turn are allowed, within a limit |
| Who writes the training conversations | An open-weight model, as minimind did, in a loop with the real tools: each call it writes is run, and the tool's own result is given back to it before it writes on. A conversation with a bad call is rejected |
| What the test checks | Held-out tool tasks graded by rules, with pass lines registered beforehand: calls well formed, the right tool with the right arguments, the final answer right, and no call where none is needed. It is part of G4 |
| What it costs in context | Measured with the GPT-2 vocabulary: eight tools declared as JSON schemas take 744 tokens, 36% of a 2,048-token context, and 173 tokens as one line each. The plan is the compact form |

**The reinforcement-learning stage.** Two parts, tool tasks first, with G4 the one release gate and the fine-tuned model the fallback: decided by the owner on 12 December 2026. The alignment part is the stage of the constitutional method chosen on 2 December 2026. The owner decided the stage's design the same day, from [a brief of options and their costs](implementations/2026-12-12-rl-stage-design-brief.md). It is work on paper and displaces nothing on the path to G1.

| Question | Plan |
| --- | --- |
| The update | A policy gradient inside the one trainer, with a penalty that holds the model near the checkpoint it started from, taken from the reward as the paper does. It is not PPO, which the paper used: in the form with a second model PPO does not fit an L4 |
| What a tool task pays | Credit in steps, all of it for being right: the calls the task needs, their arguments, and the final answer, which is worth most |
| How it resumes | A step is whole or not at all. Its answers are written to the store before the update, so a step done again uses the same answers |
| The alignment reward | As in the Constitutional AI paper: the judge compares two of Enos's answers under one principle of the constitution, and a preference model of the team's own is trained on those comparisons. The comparisons for helpfulness are labelled by the team by hand in part, as the paper had people do for all of them, and by the judge for the rest |
| The supervised stage | The behaviour set in fine-tuning. No model rewrites an answer of Enos's |
| The budget | Set after two measurements: how fast the flagship writes on an L4, and the success rates at a rehearsal at small size |

Not chosen: the judge and its terms, the constitution's text, the learning rate, and how many comparisons the team can label.

**Thinking.** Decided by the owner on 12 December 2026: Enos may write a block of thinking before its answer. minimind has such a block, switched on or off by the caller.

| Question | Plan |
| --- | --- |
| Who decides | The model, when it is left alone: its first token either opens a block of thinking or starts the answer. The caller can force thinking on or off |
| Where the training text comes from | Programs that know a task's steps, datasets with worked solutions, and the open-weight model, whose conversations are kept only where the final answer matches a reference |
| What the test checks | Held-out tasks graded by rules, with pass lines registered beforehand: whether answers are more often right with thinking on than off, whether the model thinks more on tasks of several steps than on tasks of one, and whether the answer rests on the thinking. It is part of G4 |
| What it needs before pretraining | Its tokens, reserved in the tokenizer, because the vocabulary is fixed from then on |

What to expect:

- Fine-tuning and chat evaluation are budgeted at an estimated 10–25 L4-hours. Pretraining takes most of the compute.
- The assistant will be modest. nanochat's own README compares chatting with its GPT-2-grade model to chatting with a small child.
- Tool use at this size is expected to be narrow. minimind's README says its own generalisation is still limited, which is why the tool test also measures tools the model never saw in training.
- Thinking may turn out to be form only at this size. minimind measures no effect of its think block, and a model at the G3 line is expected to score close to zero on GSM8K. The thinking test is part of G4, so a block that does not help holds the chat release.
- The preference model will be far weaker than the one in the paper it follows: a few thousand comparisons where the paper had hundreds of thousands, at 931M parameters where it had 52B. Both papers report policies that over-optimised against their preference model. Here the model is tested before it is used, and a penalty holds the policy near where it started.
- Alignment at this size is behaviour shaping through data and testing. A small refusal set tends to cause over-refusal, which is why the suite tests both directions.

Proposed and not yet decided: the rest of the fine-tuning data follows nanochat's mix (SmolTalk plus its task sets).

## Out of scope

Four things are deliberately left out of this model. Reinforcement learning was a fifth until 2 December 2026, when the owner chose the full constitutional method for the alignment pass; see the open questions.

| Left out | Why |
| --- | --- |
| Mixture of experts | Not pursued for this model. The dense recipe for this target is public and proven, while MoE at this parameter scale is unproven on this backbone and would have cost an estimated 24–108 L4-hours to test. Published results elsewhere are encouraging: [a 2026 study](https://arxiv.org/abs/2605.11689) found MoEs ahead of dense models from about 50M active parameters, and [OLMoE](https://arxiv.org/abs/2409.02060) matched a dense model in about half the wall-clock time at 1.3B active. Neither used this backbone, the Muon optimizer or an L4. It stays a candidate for a later, larger model |
| Pooled parallel training | CASSANDRA Chorus is paused; relay training carries this model |
| Languages other than English | The comparators are English models |
| System-level safeguards | Anything that sits in front of the model is a separate piece of work |

## Open questions

Ten questions are open and one is settled. None blocks G0.

- [ ] The paying account's real compute units and burn rate per GPU type, read after the first purchase
- [x] Checkpoint store: a private Hugging Face repository, decided on 1 December 2026. Not yet built or tried
- [ ] An owner for each workstream
- [ ] The split of hours between ablations and gate runs
- [ ] Pass lines for the behaviour test
- [ ] Which open-weight model expands the seed conversations and writes the tool conversations, after a licence check
- [ ] The rest of the fine-tuning data mix
- [ ] Whether chat fine-tuning runs at a longer context than pretraining, 4,096 or 8,192 tokens as candidates, so the chat model is useful for chosen tasks. Raised by the owner on 2 December 2026. It waits on the choice of use cases, on long training examples, and on a memory measurement on an L4. The gates G1 to G3 keep their own context lengths
- [ ] The design of the alignment pass as the full constitutional method: a written constitution, a supervised stage and a reinforcement learning stage against a preference model. The owner chose the method on 2 December 2026, with an outside model as judge of answers that Enos writes; the judge writes no training text. The owner decided its design on 12 December 2026: the judge compares pairs of Enos's answers, a preference model of the team's own is trained on those comparisons and on comparisons for helpfulness, labelled by the team by hand in part and by the judge for the rest, and the reinforcement-learning stage runs against it inside the one trainer, after a tool-task part. The supervised stage is the behaviour set, without rewritten answers. G4 stays the one release gate, and the SRS specifies the stage as FR-RLS. Still open: the judge model and its terms of use, the constitution's text, how many comparisons the team can label, and the cost, which is set after two measurements. The 10–25 hour estimate for G4 still covers fine-tuning and evaluation only
- [ ] Pass lines for the tool test, and whether its measures on tools unseen in training carry any
- [ ] Pass lines for the thinking test, and which of its measures carry one. The owner decided the design on 12 December 2026: the model decides, the caller can overrule it, and the test is part of G4

## Not verified, and sources

Nothing in this plan has been run; it rests on published figures and arithmetic.

- L4-hour estimates scale published 8×H100 times by nominal bf16 throughput with a 1.5–2× margin. No Cassandra code was timed on a T4, L4 or A100.
- Whether nanochat's depth-24 to depth-26 models fit a 22.5 GB L4 at a usable batch size was not checked. The 12 bytes per parameter figure is arithmetic.
- Ablation hours assume one L4-hour per run. The 10–25 hour figure for fine-tuning is scaled from older nanochat runs recalled from memory; the current README gives no per-stage timings.
- Colab unit rates come from one author's measurement in March 2026, in one region. Later reports put the L4 at up to 1.94 units an hour, and the rates have been rising.
- The 180–350 L4-hours for G3 and the 450–970 units are the owner's estimates of 5 December 2026. The derivation of the first is not yet in the repository. Whether a unit balance makes the L4 and the A100 selectable is not known until the first pack is bought.
- That the 3.28 and 2.92 lines use the GPT-2 tokenizer is from memory and should be confirmed in the modded-nanogpt code.
- The MoE results quoted under Out of scope come from other backbones, optimizers and hardware.
- What minimind does was read in its repository on 12 December 2026: its training scripts, its data loader, its chat template and its tool script. Its figures are its README's, and the record says which files were not read.
- The token counts for tool lists were measured once, on a CPU, with the GPT-2 vocabulary, on text written for the purpose. Enos's own tokenizer is not built.
- Whether a model at the G3 line can pass a tool test, or is more often right for thinking, is not known. The reinforcement-learning stage is designed on paper and has no cost estimate: how fast the model writes has not been measured, and no code for writing text exists.
- What the Constitutional AI paper and the paper it builds on do was read in their HTML versions on 12 December 2026, without their appendices. How well a preference model works at this size, on a few thousand comparisons, is not known.
- No prior-work survey has been done for the four ablations.
- That small refusal sets tend to cause over-refusal is general experience, not a cited result, and no model's licence terms were read for the seed expansion.
- Cassandra's own figures come from its public repositories and model card as read on 1 December 2026.
- The Qwen2.5-0.5B figures are its publisher's, from the model card and the Qwen2.5 blog as read on 2 December 2026. The 18 trillion tokens are stated for the family, not for that model. That a GPT-2 XL-grade model scores close to zero on GSM8K and HumanEval is general experience, not a measurement of ours.

Sources:

- [cassandra-200m-text8 model card](https://huggingface.co/mertefesensoy/cassandra-200m-text8), [CASSANDRA](https://github.com/mertefesensoy/CASSANDRA) and [CASSANDRA-Chorus](https://github.com/mertefesensoy/CASSANDRA-Chorus) repositories
- [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt): GPT-2 Small and Medium track records and techniques
- [nanochat](https://github.com/karpathy/nanochat): time-to-GPT-2 leaderboard, CORE target, dataset change, fine-tuning stage
- [Colab GPUs: Features and Pricing](https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/): compute-unit rates, GPU memory, nominal throughput, relative speed
- [Qwen2.5-0.5B model card](https://huggingface.co/Qwen/Qwen2.5-0.5B) and the [Qwen2.5 blog](https://qwenlm.github.io/blog/qwen2.5-llm): the comparison under Why train from scratch
- [OLMoE](https://arxiv.org/abs/2409.02060) and [Slicing and Dicing](https://arxiv.org/abs/2605.11689): the MoE evidence under Out of scope
- [minimind](https://github.com/jingyaogong/minimind): tool use, reinforcement learning and thinking in a 64M model, compared on 12 December 2026
- [Constitutional AI](https://arxiv.org/abs/2212.08073) and [the paper it builds on](https://arxiv.org/abs/2204.05862): the form of the alignment part of the reinforcement-learning stage
