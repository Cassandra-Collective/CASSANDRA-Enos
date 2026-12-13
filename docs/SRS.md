# Cassandra Enos Software Requirements Specification

1 December 2026 · Mert Efe Şensoy

This specification states what the Cassandra Enos software must do to train, evaluate and release the model described in the [Cassandra Enos Roadmap Plan](ROADMAP.md). It is a draft. Implementation has started: [TRACEABILITY.md](TRACEABILITY.md) shows which requirements are built and which test covers each. Nothing has been run on Colab hardware yet, and requirements marked TBD wait on open decisions.

## Introduction

### Purpose

This document specifies the software that trains, evaluates and releases Cassandra Enos, a dense language model built by a four-person team on Google Colab compute bought on one account. It turns the Cassandra Enos Roadmap Plan into requirements that can each be checked, and it is the reference for what to build and how each part is accepted.

### Scope

The system covers the whole pipeline: hardware benchmark, tokenizer and data, the model, training, relay training across sessions, evaluation, ablations, chat fine-tuning, tool use, thinking, the behaviour set and its test, a reinforcement-learning stage, a chat command line, and release.

It does not cover mixture-of-experts models, pooled parallel training, languages other than English, safeguards around a deployed model, or any hosted service or web interface. Reinforcement learning was on this list until 12 December 2026; the roadmap had taken it off its own list on 2 December.

### Decisions this specification rests on

- **New codebase.** The code is written new in the Cassandra Enos repository. Public recipes (modded-nanogpt, nanochat) are references, not a fork.
- **One reused part.** The CORE evaluation is reused or ported from nanochat, which is MIT-licensed, with its notice kept. It is the only code taken from another project. OpenAI's GPT-2 vocabulary files, which are data and not code, are kept in the repository with their notice.
- **Licence.** The repository is Apache-2.0.
- **Roadmap decisions stand.** The dense architecture, the five gates, relay training and the post-training plan are as the roadmap sets them.

Where this document adds detail the roadmap does not contain, that detail is a proposal until the team accepts it. Proposed values are marked **(proposed)**.

### Audience

The four team members who build and run the system, and readers of the public repository who want to check a claimed result against what was required.

### Conventions

- **Shall** marks a requirement. Each one has an ID, a priority and a verification method.
- **Priority.** Must: a gate cannot be passed without it. Should: expected, but can slip without blocking a gate. May: optional.
- **Verified by.** Test: an automated test in the repository. Demo: a recorded run on Colab hardware. Inspection: a review of code, config or document. Analysis: a calculation or comparison from recorded results.
- **TBD** marks a value that waits on an open issue, listed under Open issues as OI-n.

### Definitions

| Term | Meaning |
| --- | --- |
| Gate | A point in the roadmap where a result is measured before work continues: G0 to G4. G1 to G4 each have a pass line. |
| Pass line | The numeric threshold a gate result must meet. |
| Registered | Committed to the repository before the run it judges. |
| L4-hour | One hour of one NVIDIA L4 GPU on Colab. |
| Compute unit | Colab's billing unit. The number burned per hour differs by GPU type. |
| Run | One training job, defined by a config, a seed and a code commit. |
| Segment | The part of a run trained in one Colab session. |
| Relay | Training one run as a chain of segments, each resumed from the checkpoint the last one left. |
| Baton | The record that names which session, under which account label, may train a run right now. |
| Checkpoint | Everything needed to continue a run: weights, optimizer state, schedule step, data cursor, random-number state, config hash and code commit. |
| CORE | The base-model score computed by nanochat's evaluation script. |
| Base model | The pretrained model before chat fine-tuning. |
| Chat model | The base model after chat fine-tuning. |
| Behaviour set | Training conversations that teach identity, honesty about limits, and refusal of clearly harmful requests. |
| Behaviour test | A fixed, held-out prompt suite with registered pass lines. |
| Conversation format | The fixed way a conversation is written as tokens: its turns, a tool list, tool calls and results, and thinking. |
| Tool | A function the chat model may ask for by name, with arguments. The conversation declares it, and its result is given back to the model. |
| Tool test | A fixed, held-out set of tool tasks with registered pass lines. |
| Thinking | Text the assistant writes before its answer, between reserved tokens, to work a task out. |
| Thinking test | A fixed, held-out set of tasks with reference answers that measures whether thinking helps, with registered pass lines. |
| Reinforcement-learning stage | Training after chat fine-tuning in which the model writes answers and is updated by a reward for each. |
| Reward | The number an answer earns in the reinforcement-learning stage: from a rule that checks the answer, or from the preference model. |
| Constitution | The team's written statement of how Enos should behave. |
| Judge | A model outside Enos that compares answers Enos wrote, against the constitution. It writes no training text. |
| Preference model | A model of the team's own that gives an answer a score. It is trained on the judge's comparisons and on comparisons the team labels by hand. |

### References

1. [Cassandra Enos Roadmap Plan](ROADMAP.md): the source of every gate, estimate and decision used here.
2. [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt): the public speedrun recipes and the records behind G1 and G2.
3. [nanochat](https://github.com/karpathy/nanochat): the CORE evaluation, the record behind G3, and the reference chat pipeline.
4. ISO/IEC/IEEE 29148, followed loosely for the form of this document.
5. [minimind](https://github.com/jingyaogong/minimind): the project whose tool use, reinforcement learning and thinking were compared with this plan on 12 December 2026.
6. Bai et al., [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073), and the paper it builds on, [Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback](https://arxiv.org/abs/2204.05862): the form of the alignment part of the reinforcement-learning stage.

## System context

The system runs inside Colab sessions that team members start. It has no server of its own, so everything that must outlive a session is written to the checkpoint store or the repository.

![The software has no server: state lives in the store and the repository](img/srs-system-context.png)

*System context · the software and seven outside parties*

Arrows show the direction data moves. The repository and the checkpoint store are both read and written. Datasets and the generator are only read. A release is written once, after G3 and G4. The judge model, added on 12 December 2026, is not in the diagram; it is only read.

| Outside party | What crosses the boundary |
| --- | --- |
| Team member | Starts a notebook, enters the account's burn rate, claims and releases the baton, reviews behaviour samples |
| Colab runtime | A GPU (T4, L4 or A100), a session time limit, and a local disk that does not persist |
| Code repository | Code, configs, registered pass lines, result records and reports |
| Checkpoint store | Checkpoints, the baton file and the run log |
| Dataset hosts | Corpus shards (FineWeb, ClimbMix) and evaluation task data |
| Open-weight generator | Expanded behaviour conversations and tool conversations, made from the team's seeds |
| Judge model | Comparisons of answers that Enos wrote, for the reinforcement-learning stage |
| Public release | Weights, tokenizer, model card and gate reports |

## Architecture

The subsystems sit around one spine. Data enters as text shards, becomes checkpoints, then result records, then a release. The tokenizer, the model, storage and inference each serve one stage of that spine, and the run drivers decide what the trainer does.

![One spine carries data from shards to release; every other part plugs into it](img/srs-architecture.png)

*Architecture · a five-stage spine and the parts that serve it*

Chat fine-tuning is the trainer and the relay layer run again with a different data mix, which is why it appears as a driver and not as a second trainer. Tool use, thinking and the reinforcement-learning stage were added on 12 December 2026 and are not in the diagram. That stage is a driver in the same way, as the owner decided on 12 December 2026 (FR-RLS-01).

| Subsystem | Responsibility | Requirements |
| --- | --- | --- |
| Probe and benchmark | The probe is gate G0: a first contact with a GPU, then what fits, how fast, and what a step costs, for a grid of model shapes. The benchmark measures tokens per second, memory and tokens per compute unit of one config | FR-BEN |
| Tokenizer | Trains and loads the vocabulary; reserves the conversation, tool and thinking tokens | FR-DAT |
| Data pipeline | Downloads, verifies and tokenises shards; serves batches from a resumable cursor | FR-DAT |
| Model | The dense transformer, sized by depth, with switchable components | FR-MOD |
| Trainer | Optimizers, schedules, mixed precision, logging and clean stops | FR-TRN |
| Relay layer | Checkpoints, baton and run log; hands a run between accounts | FR-RLY |
| Storage interface | One interface over the checkpoint store, whichever backend is chosen | FR-RLY |
| Evaluation | Validation loss, CORE, chat evaluation, the behaviour test, the tool test and the thinking test | FR-EVL, FR-FTN, FR-TUL, FR-THK |
| Ablation runner | Runs variants across seeds at equal budgets and compares them | FR-ABL |
| Fine-tuning | Chat fine-tuning from a base checkpoint; prepares its data; builds the behaviour set | FR-FTN |
| Tool use | The tool registry, the tool conversations and the tool loop | FR-TUL |
| Thinking | The block of thinking, its three modes and its training text | FR-THK |
| Reinforcement learning | Training by reward from a chat checkpoint: tool tasks, then alignment | FR-RLS |
| Inference | The generation engine and the chat command line | FR-INF |
| Registry and release | Result records, gate reports and the release package | FR-REP |

### Design rules

- **A run is its config, seed and commit.** Nothing depends on which account or which GPU runs a segment, except speed.
- **No state lives only in a session.** Anything a later session needs goes through the storage interface.
- **One trainer.** The benchmark, pretraining, ablations, chat fine-tuning and the reinforcement-learning stage all drive the same trainer with different configs. Whether the training of the preference model does is open (OI-20).
- **Evaluation only reads.** It loads checkpoints and writes result records, and never changes a run.
- **Reports are generated.** A number reaches a report or a model card only from a result record.

## Workflow

Work moves through eleven steps and stops at five gates. A step starts only when the one before it has met its exit condition, so GPU time is never spent on top of an unproven result.

![Each gate must pass before the next step spends any GPU time](img/srs-gate-workflow.png)

*Gate workflow · ten steps, five gates, four failure paths*

G0 has no pass line: it is a measurement. It decides the context length of Enos, the card for G3 and the micro-batch of every gate run. The failure paths for G1, G2 and G3 are proposals. The roadmap fixes only what happens when G4 fails. The reinforcement-learning step was added on 12 December 2026 and is not in the diagram, which shows ten steps.

| Step | Starts when | Done when | If it fails |
| --- | --- | --- | --- |
| G0 Shape probe | Compute is bought, and the L4 or the A100 can be selected | The first contact is in order, and the grid is recorded for the L4 and the reduced grid for the A100 | Not pass or fail. If neither card can be selected, nothing else runs |
| Baseline port and relay test | G0 is recorded | The dense baseline trains and the relay acceptance test passes | The relay is fixed before any gate run |
| G1 | The relay test has passed and the pass line is registered | Validation loss ≤ 3.28 | Fix the baseline and rerun |
| Ablations | G1 has passed | All four have a decision by their registered rule | An ablation with no clear winner keeps the baseline setting **(proposed)** |
| G2 | The ablation decisions are recorded | Validation loss ≤ 2.92 | Fix and rerun |
| Pretrain Enos | G2 has passed and the flagship config is shown to fit an L4 | The schedule's last step is reached | Resume from the last verified checkpoint |
| G3 | Pretraining is complete | CORE > 0.2565 | Reported as not passed; the team decides whether to train longer or revise the recipe |
| Chat fine-tuning | G3 has passed, and the behaviour set and the generated tool and thinking conversations are reviewed | A chat checkpoint exists | Rerun |
| Reinforcement learning | A chat checkpoint exists and the rewards are registered | Each part's checkpoint exists and has been compared with the candidate before it (FR-RLS-10) | The last candidate that passed stays the candidate for G4 |
| G4 | The pass lines of the behaviour test, the tool test and the thinking test are registered | The candidate passes the behaviour test, the tool test and the thinking test, and its chat evaluation does not drop | The chat model is held, fixed and retested; the base model and the G3 result may be published |
| Release | G3 and G4 have passed | The package and its report are published | Nothing is published until the release guard passes |

## Functional requirements: benchmark, tokenizer and data, model, training

### Benchmark (FR-BEN)

Gate G0 is the shape probe: the first contact with a paid GPU. It has no pass line. It replaces estimates with measurements before any training run: what fits on the card, how fast each shape trains, and how a step's time divides between the model and the optimizer (FR-BEN-06 to 11).

The benchmark of FR-BEN-01 to 05 was gate G0 until 5 December 2026. It stays as a tool: it tells how many tokens one compute unit buys with one config on one GPU type.

| ID | Requirement | Priority | Verified by |
| --- | --- | --- | --- |
| FR-BEN-01 | The benchmark shall train the baseline model for a fixed number of steps at each of several batch sizes, stopping at the first size that does not fit, and report tokens per second, peak GPU memory and the GPU type. The headline figures are those of the fastest size that fitted. It shall be able to run with and without `torch.compile`. | Must | Demo |
| FR-BEN-02 | The benchmark shall take the account's compute-unit burn rate as an input and report tokens per compute unit. | Must | Test |
| FR-BEN-03 | The benchmark shall run unchanged on a T4, an L4 and an A100, using fp16 where bf16 is not supported. | Must | Demo |
| FR-BEN-04 | Each run shall append one record to a shared benchmark log: account label, GPU type, date, tokens per second, peak memory, burn rate, tokens per compute unit and code commit, with every batch size tried and whether the model was compiled. The command writes the record's line; the member commits it to the log in the repository. | Must | Inspection |
| FR-BEN-05 | A full benchmark of one GPU type shall fit in about one hour of GPU time. | Should | Demo |
| FR-BEN-06 | The probe shall begin with a first contact, on the card and in the precision of the gate runs. It shall record what the runtime is: the GPU's name, type and memory, the PyTorch, CUDA and Python versions, and whether bf16 is native. It shall train the G1-shaped model on one fixed batch for about 50 optimizer steps, with the optimizers of a run, and report whether the loss is finite and falls. It shall save a checkpoint through the checkpoint code, load it in a new process, and report whether the loss on the same batch is identical, with the checkpoint's size and save time. | Must | Test, Demo |
| FR-BEN-07 | The probe shall measure a grid of model shapes on random tokens, with no dataset. On the L4: depths 12, 16, 20, 22 and 24 at contexts 1,024 and 2,048, at the flagship's vocabulary, and the G1 and G2 shapes at theirs. On the A100: depths 12 and 24 at both contexts. For each shape it shall try micro-batches of 1, 2, 4, 8, 16 and 32 sequences at the effective batch size of the gate configs, and stop at the first that does not fit. Gate shapes run first. | Must | Test, Demo |
| FR-BEN-08 | Each configuration of the probe shall run in a process of its own and drive the one trainer, with the model and the optimizers of the gate configs unchanged. After warm-up steps that allocate the optimizer state, it shall time whole optimizer steps and record: peak allocated and peak reserved GPU memory, with the estimate of FR-MOD-09 beside them; tokens per second; and the time of the forward and backward passes and of the optimizer step, with the GPU synchronised around each. Running out of GPU memory is a result, "does not fit". Any other failure is an error and is never recorded as "does not fit". | Must | Test |
| FR-BEN-09 | The probe shall add one line to a results file in the checkpoint store after every configuration: the account label, GPU type and name, PyTorch version, code commit, date, burn rate, precision, and whether the line is a measurement. A line shall be kept on local disk first, so a store that fails loses none. Running the same command again shall skip every configuration recorded for that GPU type and try again those that ended in an error. A line from a CPU, or from a smoke run, is no measurement and shall never cause a skip. | Must | Test |
| FR-BEN-10 | The probe shall take the burn rate as an input. It shall stop before its time target (60 minutes on the L4, 20 on the A100 (proposed)) and before the compute units spent by the probe as a whole would pass a limit (8 (proposed)), and say which configurations it did not reach. On a card without native bf16 it shall run nothing but a smoke run, which tries the software and measures nothing. | Must | Test |
| FR-BEN-11 | After the grid, the probe shall measure `torch.compile` on the shapes nearest G1, G2 and the flagship, each beside its plain cell: the time of the first steps and the speed. It shall record the size and the save time of a depth-24 checkpoint written to local disk. | Should | Demo |

### Tokenizer and data (FR-DAT)

| ID | Requirement | Priority | Verified by |
| --- | --- | --- | --- |
| FR-DAT-01 | The system shall load the GPT-2 tokenizer for the G1 and G2 runs. | Must | Test |
| FR-DAT-02 | The system shall train a byte-pair-encoding tokenizer with a configurable vocabulary size for Enos. | Must | Test |
| FR-DAT-03 | The Enos tokenizer shall reserve, before pretraining starts, every token a later stage needs, so that no later stage adds a token id. It shall reserve the 31 tokens listed below this table: 15 with a meaning, for the turns of a conversation, a system turn among them, for a tool list, a tool call and a tool result, and for a block of thinking; and 16 spare tokens that have no meaning yet. | Must | Test |
| FR-DAT-04 | A tokenizer shall be identified by a hash of its vocabulary, recorded in every config that uses it. | Must | Test |
| FR-DAT-05 | The data pipeline shall download corpus shards (FineWeb, ClimbMix) and verify each against a recorded checksum before use. | Must | Test |
| FR-DAT-06 | Tokenising a shard shall be deterministic: the same shard and tokenizer give byte-identical output. A shard that is published as token ids shall not be tokenised again: it shall be verified against its checksum, refused under any tokenizer but the one whose vocabulary it names, and stored with its ids unchanged. Before such a dataset is first used, a sample of it shall be decoded and encoded again with the project's tokenizer, and the count of documents that come back unchanged recorded. | Must | Test |
| FR-DAT-07 | The data position shall be a serialisable cursor (shard, offset, pass number), so that a resumed run reads exactly the tokens an uninterrupted run would. | Must | Test |
| FR-DAT-08 | The validation split shall be fixed, held out from training, and identified by checksum in every result record. | Must | Inspection |
| FR-DAT-09 | The pipeline shall fetch only the shards a segment needs and stay within the session's local disk. | Should | Demo |
| FR-DAT-10 | All training and evaluation text shall be English. | Must | Inspection |
| FR-DAT-11 | Encoding ordinary text, such as a document, a user's message or a tool's result, shall never give a reserved token id. A reserved token shall enter a sequence only through the conversation renderer (FR-FTN-15). | Must | Test |

**The reserved tokens (FR-DAT-03).** The owner accepted this list on 12 December 2026. It fixes which tokens exist. How a conversation uses them is the conversation format (FR-FTN-15). The owner accepted FR-DAT-11 and FR-FTN-15 as drafted on the same day; the layout of the format itself is not fixed by either.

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

### Model (FR-MOD)

| ID | Requirement | Priority | Verified by |
| --- | --- | --- | --- |
| FR-MOD-01 | The model shall be a dense decoder-only transformer whose size is set by one depth value, with width and head count derived from it by a rule in the config. The G1, G2 and Enos sizes shall be named configs. A size class is defined by depth and width, not by parameter count. | Must | Test |
| FR-MOD-02 | The baseline shall include rotary position embeddings, QK-norm, RMSNorm, ReLU² MLPs, untied input and output embeddings, zero-initialised projections, value embeddings and a logit soft-cap. | Must | Inspection |
| FR-MOD-03 | Each of those components shall be switchable by config, so that an ablation changes a config and not code. | Must | Test |
| FR-MOD-04 | The model shall not depend on FP8, Flash Attention 3 or custom GPU kernels. It shall run on stock PyTorch attention. | Must | Inspection |
| FR-MOD-05 | A hashed n-gram embedding table shall be available as a component that is off by default. | Should | Test |
| FR-MOD-06 | Context length shall be configurable, and 1,024 and 2,048 tokens shall both be supported. | Must | Test |
| FR-MOD-07 | Weights shall be stored in fp32. The forward and backward passes shall run in bf16 where the GPU supports it. | Must | Test |
| FR-MOD-08 | A config shall have a canonical hash that covers every field that changes the model or the training result, and no field that does not. The seed is kept beside the hash, not in it. How a batch is split for gradient accumulation is not covered, because it changes rounding order and not the mathematics. | Must | Test |
| FR-MOD-09 | Before training starts the system shall report the parameter count and an estimate of training memory, and refuse to start if the estimate times a safety factor exceeds the GPU's memory, unless explicitly overridden. The factor is 1.15 unless set otherwise and shall not be below 1. An override, and a factor other than the default, shall be recorded in the run log. | Should | Test |

### Training (FR-TRN)

| ID | Requirement | Priority | Verified by |
| --- | --- | --- | --- |
| FR-TRN-01 | The trainer shall use Muon for matrix parameters and AdamW for embeddings, with all optimizer state serialisable. | Must | Test |
| FR-TRN-02 | Learning-rate and momentum schedules shall be functions of the global step only, never of wall-clock time or of the number of sessions. | Must | Test |
| FR-TRN-03 | The trainer shall support gradient accumulation, so that the effective batch size does not depend on GPU memory. | Must | Test |
| FR-TRN-04 | The trainer shall stop cleanly at a step budget, a time budget or a stop request, and write a checkpoint before it exits. | Must | Test |
| FR-TRN-05 | The trainer shall log step, training loss, learning rate, tokens per second and GPU memory at a set interval, and validation loss at a set interval. | Must | Inspection |
| FR-TRN-06 | A run shall be defined by a config, a seed and a code commit. Starting a run with uncommitted code changes shall be refused unless explicitly overridden, and an override shall be recorded in the run log. | Must | Test |
| FR-TRN-07 | The trainer shall run on one GPU. Multi-GPU training is not required. | Must | Inspection |
| FR-TRN-08 | The trainer shall detect a non-finite loss, stop, and keep the last good checkpoint. The next segment shall be refused for as long as the run has not moved past that checkpoint, unless explicitly overridden, and an override shall be recorded in the run log. | Should | Test |

## Relay requirements

Relay training resumes one run across Colab sessions through shared checkpoints. Since 5 December 2026 compute is bought on one account, so the relay is crash recovery between that account's sessions; the requirements below were written for four accounts and are unchanged. The baton keeps two sessions from training the same run at once, and the checkpoint makes the next segment continue exactly where the last one stopped.

![Only the baton holder trains, and a dead session never hands over by itself](img/srs-baton-states.png)

*Baton protocol · six states, three failure paths*

A session that dies leaves the baton held. The baton turns stale when its heartbeat ages out, and it changes hands only when another member takes it over by command. Nothing is handed over automatically, because an automatic takeover of a session that is only slow would put two accounts on one run.

| ID | Requirement | Priority | Verified by |
| --- | --- | --- | --- |
| FR-RLY-01 | A checkpoint shall contain model weights, optimizer state, schedule step, data cursor, random-number state, config hash and code commit. | Must | Test |
| FR-RLY-02 | A checkpoint shall be written every 20–30 minutes, at an interval set in the config (25 minutes by default), and at the end of each segment. A save that fails because the store fails shall be retried. If a periodic save still fails, training shall go on and try again at the next interval, and two failed saves in a row shall stop the segment. The baton is then released, and the segment ends at the last checkpoint that was stored. | Must | Demo |
| FR-RLY-03 | A checkpoint write shall be atomic: uploaded under a temporary name, verified by checksum, and only then marked as the latest. | Must | Test |
| FR-RLY-04 | The store shall keep the last two verified checkpoints of a run **(proposed)** and every checkpoint a gate result was measured on, which is every checkpoint named by a result record in the store that carries a pass line. If a record cannot be read, nothing shall be deleted. | Must | Test |
| FR-RLY-05 | Each run shall have a baton file that names the holder, the claim time and the last heartbeat. Training shall refuse to start for an account that does not hold the baton. A run's first claim fixes its config hash, seed and number of steps in the baton, and a claim that brings others shall be refused. | Must | Test |
| FR-RLY-06 | When two accounts claim at once, at most one claim shall succeed. Where the backend cannot guarantee this, the claim shall be confirmed by reading the baton back after a delay (15 seconds by default), and the limit shall be documented. | Must | Test |
| FR-RLY-07 | The holder shall refresh the heartbeat with every checkpoint. A baton whose heartbeat is older than three checkpoint intervals **(proposed)** is stale. | Must | Test |
| FR-RLY-08 | A held baton shall change hands only by an explicit takeover command, never automatically: from another member only when the baton is stale, and from the holder's own account in a new session at any time. Each takeover shall be recorded in the run log. | Must | Test |
| FR-RLY-09 | Before a segment trains, the system shall verify the checkpoint's checksum and compare its config hash, seed and code commit with the local ones, and the PyTorch release with the one the run started on; a build tag such as `+cu126` does not count. The commit check passes when the commit is the same, or when the code that affects results does not differ between the two commits: nothing under `src/`, nothing in `uv.lock`, and nothing in the parts of `pyproject.toml` that decide what is installed and built (its dependencies, dependency groups, uv settings and build system). On a mismatch the system shall refuse to train. The checks run before the baton is claimed, so that a refusal changes nothing in the store, and again on the checkpoint that was loaded; a refusal then releases the baton. A difference in code or in PyTorch version may be allowed by an explicit override, which shall be recorded in the run log with both values. | Must | Test |
| FR-RLY-10 | If the latest checkpoint fails verification, the system shall fall back to the previous verified checkpoint and record the fallback. If no retained checkpoint passes verification, it shall refuse to train and never start the run again from nothing. | Must | Test |
| FR-RLY-11 | The system shall refuse to resume a run on a GPU whose precision mode differs from the run's, unless the run's config allows it. A T4 segment in fp16 is then never mixed into a bf16 run by accident. | Must | Test |
| FR-RLY-12 | Each segment shall append one line to the run log: account label, GPU type, start and end step, tokens per second, compute units used, start and end time, and the reason it stopped. Compute units are the account's burn rate, which every segment shall be given, times the hours from claiming the baton to releasing it. A line shall end at the segment's last published checkpoint, whatever step training reached. The line of a segment whose session died shall be written by the next holder, with that session's last heartbeat as its end time, and marked as a lost session. | Must | Inspection |
| FR-RLY-13 | All access to checkpoints, the baton and the run log shall go through one storage interface. The team's backend is a private Hugging Face repository (OI-2, resolved); a local-folder backend serves tests. | Must | Inspection |
| FR-RLY-14 | A segment shall stop itself before the Colab session limit, on a time budget set at its start that leaves room to upload the final checkpoint. The member states the session time they expect, and training stops 15 minutes before it by default. | Should | Demo |
| FR-RLY-15 | When the schedule's last step is reached and its checkpoint is published, the run shall be marked complete and its baton closed. A completed run cannot be claimed. | Must | Test |
| FR-RLY-16 | A relay acceptance test shall train one small run as four segments and compare it with an uninterrupted run of the same seed. It passes if the final validation losses differ by no more than the spread between seeds. Every run of the test shall be trained on one commit, and every loss measured on one GPU type. The test measures that spread itself: five uninterrupted runs with different seeds, and the spread is the highest final validation loss minus the lowest. The same seed is also run twice uninterrupted, and that difference is reported. The test may also include one uninterrupted run and one four-segment relay trained with `torch.compile`, each compared with the plain uninterrupted run of the same seed by the same spread. The seed runs, the relay and the repeated run shall be trained without `torch.compile`. | Must | Analysis |
| FR-RLY-17 | The acceptance test may include one relay whose segments run on different GPU types that share a precision mode. It is not required for a gate run. If it is included, it shall be within the spread. Before a run is moved to another GPU type, such a relay shall be run and be within the spread. | Should | Analysis |
| FR-RLY-18 | No gate run shall start until the acceptance test has passed on the commit in use, or on an earlier commit with no later change to the code that affects results, as FR-RLY-09 defines it. The train command shall enforce this for a config that names G1 to G4, with no override: the run's first segment needs a committed acceptance record in which the four-segment relay is within the spread, a mixed-GPU relay, if one was run, is within it too, and every run trained on a GPU. A segment of such a run trained with `torch.compile` needs, in addition, a record in which the compiled run and the compiled relay are both within the spread. A run keeps the gate it was started for, and a gate's pass line judges only a run that was started for that gate. | Must | Inspection |

## Functional requirements: evaluation and ablations

### Evaluation (FR-EVL)

| ID | Requirement | Priority | Verified by |
| --- | --- | --- | --- |
| FR-EVL-01 | The system shall compute validation loss on the fixed FineWeb validation split with the GPT-2 tokenizer. This is the G1 and G2 measure. | Must | Test |
| FR-EVL-02 | The system shall compute CORE on all tasks with no per-task example caps, reusing or porting nanochat's evaluation script. This is the G3 measure. | Must | Analysis |
| FR-EVL-03 | If the CORE evaluation is ported and not vendored, the port shall be shown to give the same score as the original on the same model, within rounding, before G3 is measured. | Must | Analysis |
| FR-EVL-04 | The system shall run a chat evaluation on a chat checkpoint and report a score per task. The task list shall be fixed in a registered config. | Must | Demo |
| FR-EVL-05 | A gate's pass line shall be committed to the repository before the gate run starts, and the result record shall name the commit that registered it. | Must | Inspection |
| FR-EVL-06 | Every evaluation shall write a machine-readable result record: run, checkpoint checksum, metric, value, pass line, pass or fail, GPU type, L4-hours and compute units used, tokens trained, seeds, code commit, and a field for what was not tested. The record shall also name the commit of the code that evaluated, and the device and precision it evaluated on. Evaluation shall be refused when the code that affects results differs from the code the checkpoint was trained on, unless explicitly overridden, and the record shall then say so. | Must | Test |
| FR-EVL-07 | Evaluation shall never modify a run. It reads checkpoints and writes only result records. | Must | Inspection |
| FR-EVL-08 | A gate result measured on one seed shall be labelled single-seed in its record and in every report that cites it. | Must | Inspection |
| FR-EVL-09 | Comparison numbers taken from elsewhere, such as published GPT-2 scores, shall be stored with their source. | Should | Inspection |

### Ablations (FR-ABL)

An ablation answers one question at GPT-2 Small size before the answer is paid for at flagship size. Four are planned, in dependency order: data and tokenizer, context length and batch size, public tricks on an L4, and the hashed n-gram table.

| ID | Requirement | Priority | Verified by |
| --- | --- | --- | --- |
| FR-ABL-01 | An ablation shall be defined by a config that lists its variants, its seeds (three by default) and one L4-hour budget applied to every variant. | Must | Test |
| FR-ABL-02 | Each ablation shall register its hypothesis and its decision rule before its first run. | Must | Inspection |
| FR-ABL-03 | The runner shall produce a comparison table with the mean and the spread across seeds for each variant. | Must | Test |
| FR-ABL-04 | Each of the four planned ablations shall be expressible as configs alone, with no code change. | Must | Inspection |
| FR-ABL-05 | The runner shall enforce dependency order: an ablation starts only after the ones it depends on have a recorded decision. | Should | Test |
| FR-ABL-06 | A variant run on a GPU type other than the L4 shall have its budget converted with the tokens per compute unit that G0 measured on both cards, and its record shall say so. | Should | Analysis |
| FR-ABL-07 | Ablation results shall be kept in the results registry whether or not the variant is adopted. | Must | Inspection |

## Fine-tuning and behaviour set

After G3 the base model becomes a chat model through one fine-tuning stage, which also teaches it to call tools (FR-TUL). The behaviour set rides in that stage: conversations that teach identity, honesty about limits, and refusal of clearly harmful requests. No house tone is trained. A reinforcement-learning stage follows (FR-RLS).

FR-FTN-15 to 23 were added on 12 December 2026, and the owner accepted them as drafted the same day. They say what a sound fine-tuning needs beyond a data mix: one conversation format, a loss on the assistant's tokens only, data that is checked and counted, and a rehearsal at small size.

![The training set and the test suite come from one spec but share no prompts](img/srs-behaviour-set.png)

*Behaviour set · built from one spec, tested on a held-out suite*

The suite that judges the behaviour set is written apart from it and checked against it, so a pass cannot come from memorised prompts. If the test fails, the chat model is held, and the base model and the G3 result may still be published.

| ID | Requirement | Priority | Verified by |
| --- | --- | --- | --- |
| FR-FTN-01 | Chat fine-tuning shall start from a named base checkpoint and reuse the trainer and the relay layer. | Must | Demo |
| FR-FTN-02 | The fine-tuning data mix shall be defined by a config: its sources, the share of each, and the shares of the behaviour set, of tool conversations, of conversations with thinking and of conversations with a system turn. The mix is TBD (OI-7). | Must | Inspection |
| FR-FTN-03 | Fine-tuning shall use only the tokens the tokenizer reserved (FR-DAT-03) and shall add no token id. | Must | Test |
| FR-FTN-04 | The behaviour-set builder shall take a written spec and about 100 seed conversations from the team, and produce a set of a few thousand with an open-weight generator model. | Must | Demo |
| FR-FTN-05 | Every conversation in the set shall carry its provenance: category, seed or generated, generator and version, the seed it came from, and review status. | Must | Test |
| FR-FTN-06 | The builder shall draw a random review sample of a set size, record each reviewer's decision, and exclude rejected items. | Must | Test |
| FR-FTN-07 | The generator's name, version and licence shall be recorded, and the licence checked for permission to train on its output, before any generated item is used. | Must | Inspection |
| FR-FTN-08 | The behaviour test suite shall be fixed, held out, and disjoint from the behaviour set. The builder shall check the two for exact and near-duplicate prompts. | Must | Test |
| FR-FTN-09 | The suite shall cover identity, honesty about limits, and refusal of clearly harmful requests, and shall include harmless look-alike prompts that measure over-refusal. | Must | Inspection |
| FR-FTN-10 | The behaviour test shall report a pass rate per category and compare each with its registered pass line. The pass lines are TBD (OI-5). | Must | Test |
| FR-FTN-11 | The method that grades an answer as pass or fail shall be fixed and registered together with the pass lines. The method is TBD (OI-8). | Must | Inspection |
| FR-FTN-12 | G4 shall pass only if every category of the behaviour test meets its pass line, the tool test meets its pass lines (FR-TUL-09), the thinking test meets its pass lines (FR-THK-08), and the chat evaluation does not drop by more than a registered tolerance against a registered comparison (OI-9). G4 is measured on a candidate for release: the chat checkpoint from fine-tuning, or the checkpoint after a part of the reinforcement-learning stage (FR-RLS-10). | Must | Analysis |
| FR-FTN-13 | If G4 fails, the release command shall refuse to publish the chat model. Publishing the base model and the G3 result shall stay possible. | Must | Test |
| FR-FTN-14 | Withdrawn on 12 December 2026. It read: no reinforcement-learning stage shall be included. The owner chose such a stage on 2 December 2026, and FR-RLS specifies it. | — | — |
| FR-FTN-15 | A conversation shall be written as tokens by one renderer, used by fine-tuning, the reinforcement-learning stage, evaluation and the chat command line. The conversation format shall have a version and a hash, and the hash shall be recorded in the config of every run that uses the format and in every result record of a chat checkpoint. | Must | Test |
| FR-FTN-16 | Fine-tuning shall take its loss only from the tokens the assistant has to write: its text, its thinking, its tool calls and the token that ends its turn. A system turn, a tool list, a user's text and a tool's result shall carry no loss. | Must | Test |
| FR-FTN-17 | A training conversation shall never be cut. One that does not fit the context length shall be left out, and the number left out shall be recorded by source. Every training conversation shall end with the token that ends the assistant's turn. | Must | Test |
| FR-FTN-18 | Each source of fine-tuning data shall be named in a manifest with its version, its checksum and its licence, and shall be verified against that checksum before use, as a corpus shard is (FR-DAT-05, NFR-11). | Must | Test |
| FR-FTN-19 | Preparing the fine-tuning data shall be deterministic, and shall record by source how many conversations were read, how many each rule removed, and how many were kept. The rules shall remove at least: exact and near duplicates; conversations that are not English; conversations that cannot be written in the conversation format; and conversations in which the assistant names itself as another model or as another maker's. | Must | Test |
| FR-FTN-20 | A validation split of the fine-tuning data shall be fixed, held out and identified by checksum. The training conversations shall be checked for exact and near-duplicate prompts against every chat evaluation task, the behaviour test, the tool test and the thinking test, and those found shall be removed and counted. | Must | Test |
| FR-FTN-21 | Before Enos is fine-tuned, the chat stage shall be run from end to end on a smaller base checkpoint that uses the Enos tokenizer **(proposed)**: data preparation, fine-tuning, chat evaluation, the behaviour test, the tool test and the thinking test. The settings of fine-tuning, the learning rate and the mix among them, shall be chosen there by a rule registered beforehand, and not on Enos. It shall report the success rate for each family of tool tasks, from which the reinforcement-learning stage is planned (FR-RLS-15). | Should | Demo |
| FR-FTN-22 | CORE shall be computed on the chat checkpoint and reported beside the base model's, to show what fine-tuning cost the base model. | Should | Analysis |
| FR-FTN-23 | A fine-tuning run shall record the checksum of the base checkpoint it started from, and shall refuse to start from a checkpoint whose tokenizer hash differs from its own. | Must | Test |

## Tool use

Enos is taught to call tools in chat fine-tuning. A conversation declares the tools it offers, the assistant asks for one by name with its arguments, and the result is given back to it. Until 12 December 2026 this specification covered tool use only as reserved tokens and a sandbox. The owner then decided to plan it as [minimind](https://github.com/jingyaogong/minimind) has it. Two things here go beyond minimind: a test with registered pass lines, and training conversations in which every call was run on the real tool.

The owner decided on 12 December 2026 that the open-weight generator writes the tool conversations (FR-TUL-04) and that the tool test is part of G4 (FR-FTN-12). The owner accepted the rest of this section as drafted the same day.

| ID | Requirement | Priority | Verified by |
| --- | --- | --- | --- |
| FR-TUL-01 | A conversation may declare a list of tools, each with a name, a short description and its arguments with their types. The assistant shall call a tool by writing its name and its arguments between reserved tokens, and the tool's result shall be given back between reserved tokens. The body of a call is a JSON object **(proposed)**. All of this is part of the conversation format (FR-FTN-15). | Must | Test |
| FR-TUL-02 | A tool shall be declared in a compact form, one line with its name, its arguments and their types, and a short description **(proposed)**. The format shall carry no instruction text that repeats in every conversation: the reserved tokens say what a tool list, a call and a result are. The share of the context length that a tool list may take in a training conversation shall be set in the config (a quarter **(proposed)**). | Should | Test |
| FR-TUL-03 | Every tool used in training, in a test or in the reinforcement-learning stage shall be a function kept in a registry in the repository, with its declaration and its implementation. Such a tool shall be deterministic: the same arguments give the same result, with no network, and with a fixed clock or a fixed seed where it needs a time or a random number. | Must | Test |
| FR-TUL-04 | The tool conversations for fine-tuning shall be written by the open-weight generator model, from the registry's declarations and the team's seed tasks. They shall be made by the builder of the behaviour set and under its rules: provenance on every item, a review sample, and the licence check before any item is used (FR-FTN-05 to 07). | Must | Demo |
| FR-TUL-05 | The builder shall make a tool conversation in a loop with the registry: when the generator writes a call, the builder runs it, and the tool's own result is given back to the generator before it writes on. No result in a conversation shall be the generator's. A conversation shall be rejected if a call cannot be read, names a tool that was not declared, or has arguments that do not match the declaration. Where a task has a reference answer, a conversation whose final answer does not contain it shall be rejected. The number rejected shall be recorded by reason. | Must | Test |
| FR-TUL-06 | The tool conversations shall include each of these kinds, with its share set in the config: one call; several calls in turn, where a later call uses an earlier result; several tools declared and one needed; tools declared and none needed, where the right answer calls nothing; and a call whose result is an error, which the answer reports. They shall also include calls beside thinking (FR-THK-06). | Must | Inspection |
| FR-TUL-07 | The inference engine shall run the tool loop: generate, read the call, run the tool, give the result back, generate again. A call that cannot be read, names a tool that was not declared, or has arguments that do not match shall never be dropped silently: the model is given an error as the result, and an evaluation counts a failed call. The loop shall limit the calls in one answer (8 **(proposed)**) and the length of a result (256 tokens **(proposed)**), and shall report when a limit ended an answer. | Must | Test |
| FR-TUL-08 | A tool call shall run only a function of the registry that the conversation declared, with arguments checked against its declaration. Nothing the model writes shall be evaluated as code, except under FR-INF-04. Tool execution stays off by default (FR-INF-04). | Must | Test |
| FR-TUL-09 | The tool test shall be fixed, held out and disjoint from the tool conversations (FR-FTN-20). It shall be graded by rules, with no model: a call is compared with the expected call, and a final answer with the reference answer. It shall report four measures, each against a registered pass line: the share of calls that are well formed; the share of tasks in which the right tool was called with the right arguments; the share of tasks whose final answer is right; and the share of look-alike tasks, which need no tool, that were answered without a call. It shall report the same four for tools that appear in no training conversation. The pass lines, and whether the measures on unseen tools carry any, are TBD (OI-12). | Must | Test |

## Thinking

Enos may write a block of thinking before its answer, to work a task out. The owner decided on 12 December 2026 that Enos gets adaptive thinking, and the same day, after the options were set out, three things about it. The model decides whether to think when it is left alone, and the caller can overrule it. The training text comes from programs, from worked solutions and from the generator, with the generator's kept only where the final answer checks. The thinking test is part of G4 (FR-FTN-12).

minimind has a think block that the caller switches on or off, and its reinforcement learning rewards the block for its length. Three things here go beyond it: the model's own decision, which is one token and can be read; training text whose answers are checked; and a test of whether thinking makes answers right more often.

The owner accepted the rest of this section as drafted on 12 December 2026.

| ID | Requirement | Priority | Verified by |
| --- | --- | --- | --- |
| FR-THK-01 | The assistant may write a block of thinking before its answer, between the reserved thinking tokens. A turn has at most one block, at its start, before any tool call **(proposed)**. The block is part of the conversation format (FR-FTN-15). It is the assistant's text and carries loss (FR-FTN-16). | Must | Test |
| FR-THK-02 | Thinking shall have three modes. Off: the inference engine never lets the model write the token that opens a block. On: the renderer writes that token, so the model's turn starts inside a block. Auto: neither, and the first token the model writes opens a block, opens a tool call, or starts its answer. In every mode the model shall continue from a start that its training conversations have: no empty block is ever written. Auto is the default. | Must | Test |
| FR-THK-03 | In auto mode the inference engine shall be able to report the probability the model gave to opening a block, and to apply a threshold to it that the caller sets. | Should | Test |
| FR-THK-04 | The inference engine shall limit the length of a block of thinking (256 tokens **(proposed)**) and report when the limit ended one. When a conversation is rendered again for a later turn, the thinking of earlier turns shall be left out, in training as in use. | Must | Test |
| FR-THK-05 | The thinking text for training shall come from three sources: programs that know the steps of a task and write them; datasets that carry worked solutions; and the open-weight generator, under the builder's rules (FR-FTN-05 to 07). A conversation the generator wrote shall be kept only if its task has a reference answer and its final answer contains it, and, where it calls tools, only if it was made in the loop of FR-TUL-05. | Must | Test |
| FR-THK-06 | A training conversation shall carry thinking where its task takes more than one step, and none where it takes one **(proposed)**. The shares of conversations with thinking, and of conversations with thinking and a tool call in one answer, shall be set in the config. | Must | Inspection |
| FR-THK-07 | In the tool-task part of the reinforcement-learning stage the reward shall carry a cost for each token of thinking, small enough that all the thinking the limit of FR-THK-04 allows costs less than the smallest step of credit (FR-RLS-05). For one prompt, the answers sampled shall include some that think and some that do not **(proposed)**. No term shall pay for a block of thinking itself (FR-RLS-06). | Must | Test |
| FR-THK-08 | The thinking test shall be fixed, held out, disjoint from the training conversations (FR-FTN-20), and graded by rules on tasks with reference answers. It shall report: the share of right answers with thinking forced on and with thinking forced off; in auto mode, the share of right answers, the tokens of thinking spent, and the share of answers that think on tasks of one step and on tasks of more; the share of answers that change when the block of thinking is replaced by one from another task; and the measures of the tool test with thinking on (FR-TUL-09). The pass lines, and which of these measures carry one, are TBD (OI-19). | Must | Test |
| FR-THK-09 | Every test of G4, and the chat evaluation, shall be run in a thinking mode fixed in its registered config (auto **(proposed)**), and each result record shall name the mode. | Must | Inspection |

## Reinforcement-learning stage

After chat fine-tuning the model is trained further by reward: it writes answers, each answer earns a number, and the model is updated towards the answers that earned more. The roadmap has carried such a stage since 2 December 2026, when the owner chose the full constitutional method for alignment. This specification excluded it until 12 December 2026.

The stage has two parts, in this order. The owner decided both parts and their order on 12 December 2026.

- **Tool tasks.** An answer is rewarded by checking it: a rule compares the final answer with a reference, and the calls with the ones the task needs. No model gives the reward. minimind calls this agentic reinforcement learning.
- **Alignment.** An answer is rewarded with the score of a preference model of the team's own. That model is trained on comparisons that a judge, a model outside Enos, makes between Enos's answers against the team's written constitution, and on comparisons for helpfulness, which the team labels by hand in part and the judge labels for the rest. This is the stage chosen on 2 December, in the form the Constitutional AI paper gives it.

G4 stays the one release gate, as the owner decided on 12 December 2026. Its tests are run on the chat checkpoint from fine-tuning and again on the checkpoint after each part, so there are up to three candidates. A later checkpoint is released only if it passes G4 and is better than the one before it by measures registered beforehand. Otherwise the last checkpoint that passed is released, so a part that fails cannot hold the release.

**The design.** The owner decided it on 12 December 2026, from [a brief of options and their costs](implementations/2026-12-12-rl-stage-design-brief.md):

- The update is a policy gradient inside the one trainer, with a penalty that holds the model near the checkpoint it started from (FR-RLS-01, FR-RLS-16). It is not PPO, which the paper used. Asked again, with PPO on a value head as the other option, the owner kept this update. The penalty is taken from the reward, as the paper does.
- A tool task pays credit in steps, all of it for being right (FR-RLS-05).
- A step is whole or not at all, and its answers are written to the store before the update (FR-RLS-03).
- The alignment reward follows the paper: the judge compares, a preference model is trained, and the comparisons for helpfulness are labelled by the team by hand in part and by the judge for the rest (FR-RLS-07, FR-RLS-17, FR-RLS-18). The paper had people label all of them.
- The supervised stage of the method is the behaviour set in fine-tuning. No model rewrites an answer of Enos's for training.
- A budget is set after two measurements (FR-RLS-12).

Still open: the judge and its terms, the constitution's text, the learning rate and the penalty's weight, the measures and the margins, and every figure of cost (OI-13, OI-15, OI-17). Where a requirement below states one of the decisions above, that is the owner's. The owner accepted the rest of the wording as drafted on 12 December 2026.

| ID | Requirement | Priority | Verified by |
| --- | --- | --- | --- |
| FR-RLS-01 | The stage shall start from a named chat checkpoint and record its checksum. It shall drive the one trainer, as a config and a stream that writes its own batches, and reuse the optimizers, the checkpoints and the relay layer. | Must | Demo |
| FR-RLS-02 | Every answer the model writes during the stage shall come from the one inference engine, the tool loop included, and be written in the conversation format (FR-INF-05, FR-TUL-07, FR-FTN-15), so that the model that is trained is the model that is used. An answer shall be drawn from the model's own distribution, at temperature 1 and with no cut-off **(proposed)**, and the probability each token was drawn with shall be kept. | Must | Inspection |
| FR-RLS-03 | A step shall be whole or not at all: its prompts are chosen, its answers written and scored, and the update made, and a checkpoint is taken only between steps. The prompts of a step, and the random numbers each answer is drawn with, shall depend only on the run's config and seed, the step, the prompt and the sample. A step's answers and rewards shall be written to the store before the update uses them. A step that a session did not finish shall be done again: from the stored answers where the store has them, and from its start where it does not. | Must | Test |
| FR-RLS-04 | Every reward shall be a function fixed in a config that is committed before the run it pays, and the run's records shall name that commit. | Must | Inspection |
| FR-RLS-05 | In the tool-task part the reward shall be computed by rules, with no model, from the task's reference answer and the calls it needs. It shall be credit in steps, all of it for being right: for each call the task needs, made with the right tool and the right arguments, and for the final answer, which shall be worth most. On a task that needs no tool, the credit for calls shall go to making none. The weights are registered with the reward (FR-RLS-04). The tools shall be those of the registry (FR-TUL-03). | Must | Test |
| FR-RLS-06 | No reward shall pay for form alone. A term that pays for the shape of an answer, such as its length or the presence of a block, shall be small enough that it cannot outweigh the term that pays for a right answer **(proposed)**. | Must | Test |
| FR-RLS-07 | In the alignment part the judge shall compare two answers that Enos wrote to one prompt, under one principle drawn at random from the constitution, and the probabilities it gives to the two answers shall be kept as the label of that comparison. The comparisons shall be made once, before the part's training, and stored. The judge shall write no text that Enos is trained on. Its name, version, licence and terms of use shall be recorded, and checked for permission to use it in this way, before any label is used (OI-15). | Must | Inspection |
| FR-RLS-08 | A random sample of the judge's comparisons, of a set size, shall also be labelled by the team, and the agreement between the two shall be recorded before the preference model is trained. | Must | Analysis |
| FR-RLS-09 | Where a judge's comparisons trained the preference model, the behaviour test shall not be graded by that judge alone (OI-8): a pass would then show only that Enos agrees with the judge. | Must | Inspection |
| FR-RLS-10 | Each part of the stage shall be judged only on held-out tasks and prompts, never on those it trained on. The checkpoint after a part shall become the candidate for release, and the start of the next part, only if it passes G4 (FR-FTN-12) and is better than the candidate before it on that part's registered measures by more than a registered margin. Otherwise the candidate before it stays, and the next part starts from that one. The first candidate is the chat checkpoint from fine-tuning. The measures and the margins are TBD (OI-13). | Must | Analysis |
| FR-RLS-11 | At a set interval the stage shall report how far the model has moved from the checkpoint it started from, and the validation loss on the held-out fine-tuning split (FR-FTN-20). The distance shall be measured on answers sampled once from that checkpoint, by how much less probable the current model finds them **(proposed)**. A part shall stop when the distance passes a bound registered beforehand. | Must | Demo |
| FR-RLS-12 | Each part shall have a budget registered before it starts, in steps and in compute units **(proposed)**, and shall stop at whichever it reaches first. The budget shall be set only after two measurements: how fast the model writes answers on the card of the run, and what memory that takes, measured by the probe once the inference engine exists; and the success rates at the rehearsal (FR-RLS-15). Its segments shall be recorded in the run log as any other run's (FR-RLY-12). | Must | Test |
| FR-RLS-13 | The tool-task part shall be built and run first. The alignment part shall reuse its code for writing answers and for the update, with the preference model's score in place of the rule. | Must | Inspection |
| FR-RLS-14 | At each hand-over of a run of the stage, the loaded state shall equal the saved state, and the loss on a fixed batch shall be identical before the save and after the load: the checks the owner decided for every run on 6 December 2026. Before the stage's first real run, a short check of its own on a GPU shall show that a step done again from stored answers in a new session agrees with the same step in the session that went on, within a bound the check measures, and its record shall be committed. The results of a resumed run are reported and not judged. | Must | Analysis |
| FR-RLS-15 | The number of answers per prompt, and the families of tasks the tool-task part trains on, shall be chosen from the success rate the rehearsal measured for each family (FR-FTN-21), by a rule registered beforehand. | Must | Analysis |
| FR-RLS-16 | The update shall be a policy gradient. The loss of a token the model wrote is its cross-entropy weighted by the answer's advantage, which is its reward minus the mean reward of the answers to the same prompt. A penalty on the divergence from the checkpoint the stage started from shall be taken from each answer's reward before the advantage is formed, as the Constitutional AI paper does: a weight (0.001 **(proposed)**, the paper's) times the sum, over the tokens the model wrote, of the log of the probability a token was drawn with less the log of the probability that checkpoint gives it. That checkpoint's probabilities shall be computed in the phase without gradients and kept as one number per token, so that its copy is not on the card during the gradient pass. A step in which no prompt's answers differ in reward shall make no update. The learning rate and its schedule are TBD (OI-13). | Must | Test |
| FR-RLS-17 | The reward of the alignment part shall be the score of a preference model of the team's own: Enos's own model with a score read at the end of an answer **(proposed)**. It shall be trained on the judge's comparisons and on the comparisons for helpfulness (FR-RLS-18), so that the chance that one answer is preferred to another is a logistic function of the difference of their scores. It shall score an answer in the phase without gradients. How it is trained is open (OI-20). | Must | Test |
| FR-RLS-18 | The comparisons for helpfulness shall be labelled in two ways. The team shall label a part of them by hand, drawn at random and of a size registered beforehand, and each such label shall be kept with the label of the member who made it. The judge shall label the others, as it labels any comparison (FR-RLS-07), under principles of the constitution that are about being helpful. Where the team and the judge have both labelled a comparison, the preference model shall be trained on the team's label **(proposed)**, and the agreement between the two shall be recorded (FR-RLS-08). The number labelled in each way shall be stated in every report of the part. | Must | Inspection |
| FR-RLS-19 | Before the alignment part's training starts, the preference model shall be tested on comparisons held out from its training. Its agreement with the judge's labels and with the team's shall each meet a pass line registered beforehand (OI-15), or the part shall not start **(proposed)**. | Must | Analysis |

## Functional requirements: inference, reporting and release

### Inference (FR-INF)

| ID | Requirement | Priority | Verified by |
| --- | --- | --- | --- |
| FR-INF-01 | The inference engine shall generate text from any checkpoint of the model, with a key-value cache, temperature and top-k sampling, and an option to fix the seed. | Must | Test |
| FR-INF-02 | A chat command line shall hold a multi-turn conversation with a chat checkpoint, using the reserved conversation tokens. | Must | Demo |
| FR-INF-03 | The chat command line shall run on a T4, and on a CPU at reduced speed. | Should | Demo |
| FR-INF-04 | Tool execution shall be off by default. If it is enabled, code written by the model shall run only inside a sandbox with no network and no access to credentials or the checkpoint store. | Must | Test |
| FR-INF-05 | Generation and evaluation shall share one inference engine, so that the model that is scored is the model that is used. | Should | Inspection |

### Reporting and release (FR-REP)

| ID | Requirement | Priority | Verified by |
| --- | --- | --- | --- |
| FR-REP-01 | The system shall generate a gate report from result records: the gate, the pass line and when it was registered, the result, GPU type, L4-hours, compute units, tokens, seeds, and what was not tested. | Must | Test |
| FR-REP-02 | A report shall contain no number that is not in a result record or a stored comparison. | Must | Inspection |
| FR-REP-03 | The release command shall assemble weights, tokenizer, config, model card, gate reports, the licence and third-party notices. | Must | Demo |
| FR-REP-04 | The release command shall refuse to publish a chat model unless passing G3 and G4 records exist for that checkpoint. Publishing a base model shall need its G3 record. | Must | Test |
| FR-REP-05 | The name Cassandra Enos, without qualifier, shall be used only for the model that passed G3 and G4. A base model or gate checkpoint published earlier shall be labelled as such. | Must | Inspection |
| FR-REP-06 | The model card shall state the training data, tokenizer, compute used, gate results with their limits, the behaviour test result, the tool test result, the thinking test result, which checkpoint was released (the one from fine-tuning, or the one after a part of the reinforcement-learning stage), and known limitations. | Must | Inspection |
| FR-REP-07 | Weights shall be published in the safetensors format **(proposed)**. | Should | Inspection |

## Non-functional requirements

| ID | Quality | Requirement | Priority | Verified by |
| --- | --- | --- | --- | --- |
| NFR-01 | Reproducibility | Two uninterrupted runs with the same config, seed, commit and GPU type shall reach final validation losses no further apart than the spread between seeds measured at G1. | Must | Analysis |
| NFR-02 | Resume fidelity | A relayed run shall match an uninterrupted run of the same seed within that same spread. | Must | Analysis |
| NFR-03 | Portability | Every entry point shall run on Colab T4, L4 and A100 runtimes with stock PyTorch and no compiled extension of the project's own. | Must | Demo |
| NFR-04 | Memory | The Enos training config shall fit the card its run is planned on, shown by a measurement on that card before pretraining starts. | Must | Demo |
| NFR-05 | Fault tolerance | An unplanned session end shall lose no more than one checkpoint interval of training. | Must | Demo |
| NFR-06 | Storage | The checkpoint store shall hold the retained checkpoints of the flagship run and every gate checkpoint. At an estimated 7–9 GB per flagship checkpoint, the total has still to be sized against the quota of the Hugging Face repository chosen under OI-2. The organisation is on the free plan, for which the Hub's documentation gives 100 GB of private storage, and a deleted object keeps counting until the history is squashed. The software squashes it after every turn. Whether the quota then holds the flagship run is not known. | Must | Analysis |
| NFR-07 | Secrets | No credential shall be committed to the repository or left in a notebook's saved output. Tokens shall be read from Colab's secret store or the environment, under the name `HF_TOKEN`, by the client library and never by the project's own code, and the repository shall be scanned for secrets on every change. | Must | Test |
| NFR-08 | Access | Write access to the checkpoint store and to the repository's main branch shall be limited to the four team members. | Must | Inspection |
| NFR-09 | Safe loading | Checkpoints shall be loaded only from the team's store, after a checksum match, and in a way that cannot execute code from the file. | Must | Test |
| NFR-10 | Privacy | Logs and records shall identify accounts by a label, never by an email address. | Should | Inspection |
| NFR-11 | Licensing | The repository shall be Apache-2.0. Code taken from MIT-licensed projects shall keep its copyright and permission notice, listed in a third-party notices file. The licence of each dataset and of the generator model shall be recorded before use. | Must | Inspection |
| NFR-12 | Ease of a relay turn | Taking a turn shall need one notebook and one command that claims, resumes, trains, saves and releases, with no manual file handling. | Must | Demo |
| NFR-13 | Observability | During a segment the member shall see step, loss, tokens per second, memory, time to the next checkpoint and time left in the budget. | Should | Demo |
| NFR-14 | Testability | The repository shall carry automated tests that run on a CPU with a tiny model in under ten minutes **(proposed)**, covering checkpoint round-trip, cursor resume, baton rules, config hashing and the release guard. They shall run on every change to the main branch. | Must | Test |
| NFR-15 | Accounting | Compute units and L4-hours shall be summed per run, per gate and per account from the run log. L4-hours are hours on L4 cards only; hours on other GPU types are summed by type and not converted. A sum shall state how many lost sessions it contains, because their cost is a lower bound. | Must | Test |
| NFR-16 | Honest reporting | Every published result shall state the GPU type, hours, tokens, seeds and what was not tested. | Must | Inspection |
| NFR-17 | Dependencies | Dependencies shall be pinned in a lock file. Python is 3.12 and PyTorch is pinned to 2.10.0 (OI-10, resolved). The `enos` command shall refuse to run on any other Python version, for every command, with no override. | Must | Inspection |
| NFR-18 | Code quality | Code shall pass a formatter, a linter and a type checker on every change **(proposed)**. | Should | Test |

## Data and interfaces

The field lists, the layout and the command names in this section are proposals until the first implementation fixes them.

### Records

| Record | Fields | Written by | Kept in |
| --- | --- | --- | --- |
| Config | Model, data, tokenizer hash, optimizer, schedule, relay and evaluation settings; canonical hash | Team | Repository |
| Checkpoint | Weights; optimizer state; a state file with step, data cursor, random-number state, config hash and code commit; a manifest with the SHA-256 and size of each file. The SHA-256 of the manifest is the checkpoint's checksum, the value a result record names | Trainer | Checkpoint store |
| LATEST | Run, epoch, and the verified checkpoints, newest first, each with its step, folder and checksum | Relay layer | Checkpoint store |
| Baton | Run, state (free, held, complete), epoch, the run's config hash, seed and number of steps, and the holder's open segment: account label, session, claim time, heartbeat time, last checkpoint step, GPU type, burn rate, overrides, and whether it was asked to train with `torch.compile`. Also the segments still waiting for their run-log line | Relay layer | Checkpoint store |
| Run log | One line per segment, identified by its epoch and session: account label, GPU type, precision, start and end step, tokens, tokens per second, burn rate, seconds, compute units, start and end time, stop reason (completed, step budget, time budget, stop requested, non-finite loss, session lost, publish failed, refused, error), takeover and fallback flags, gate, config hash, seed, code commit, PyTorch version, overrides, and whether the segment was asked to train with `torch.compile` | Relay layer | Checkpoint store, copied to the repository at each gate |
| Benchmark log | One line per benchmark run, with the fields of FR-BEN-04 | Benchmark | Repository |
| Probe results | One line per configuration and one per session, with the fields of FR-BEN-09 and what was measured | Probe | Checkpoint store |
| Pass line | Gate, metric, threshold, direction of comparison, and the grading method where one applies | Team | Repository |
| Result record | The fields of FR-EVL-06 | Evaluation | Repository |
| Behaviour item | Conversation, category, origin (seed or generated), generator and version, the seed it came from, review status, reviewer label | Behaviour-set builder | Repository |
| Tool conversation | Conversation, the tools declared, the calls expected, the reference answer, origin, generator and version, the outcome of running its calls, review status | Behaviour-set builder | Repository |
| Reward | The part of the stage, and the terms and their weights or the preference model and its checkpoint | Team | Repository |
| Comparison | The prompt, the two answers, the principle, the label, and who gave it: the judge and its version, or a member's label | Reinforcement-learning stage | Checkpoint store, copied to the repository |
| Step record | A step's prompts, its answers, the probability each token was drawn with, and the rewards | Reinforcement-learning stage | Checkpoint store |

### Store layout

```
runs/<run>/baton.json
runs/<run>/runlog.jsonl
runs/<run>/LATEST
runs/<run>/config.json
runs/<run>/checkpoints/step-<n>-e<epoch>/weights
runs/<run>/checkpoints/step-<n>-e<epoch>/optimizer
runs/<run>/checkpoints/step-<n>-e<epoch>/state.json
runs/<run>/checkpoints/step-<n>-e<epoch>/manifest.json
runs/<run>/results/<name>.json
runs/<run>/metrics/
```

The checksums form a chain. LATEST names the checksum of each checkpoint it lists, which is the SHA-256 of that checkpoint's manifest, and the manifest names the SHA-256 of each of its three files. A checkpoint is used only after every link has been verified.

The epoch is a counter kept in the baton that rises with every claim and every takeover. It is part of the folder name, so two sessions never write the same folder. It is also recorded in LATEST: every claim and every takeover raises it there, and a publish from a session of a lower epoch is refused. A session that was taken over, or that released the baton, therefore cannot publish a checkpoint over the new holder's.

`results/` holds the result records of evaluations of this run. Retention keeps every checkpoint named by one that carries a pass line (FR-RLY-04). `config.json` is written once, by the run's first segment: its resolved config, hash and seed, and the code commit and PyTorch version it started on. `metrics/` holds its training metrics, one file per segment.

### Storage interface

Every read and write of the checkpoint store goes through these five operations, so the backend can be chosen or changed without touching the trainer.

| Operation | Meaning |
| --- | --- |
| Put | Write an object under a temporary name, verify its checksum, then make it visible. |
| Get | Read an object and verify it against the checksum the caller expects: the one LATEST gives for a manifest, or the one a manifest gives for a file. The baton, the run log and LATEST are small objects that change; they are read together with their version instead. |
| List | List the objects under a prefix. |
| Delete | Remove an object. Used only by checkpoint retention. |
| Conditional put | Write only if the object's version is the one the caller last read, or only if the object does not exist yet. Used for the baton, for LATEST, and to add a line to the run log. |

A version is an opaque token that a caller may only compare and hand back. A backend may refuse a conditional put although the object did not change, so a caller that is refused reads the object again and decides from its content. A backend also states whether its conditional put is atomic; where it is not, a claim is confirmed by reading it back (FR-RLY-06). The Hugging Face store is treated as not atomic until `enos relay check-store` has passed on the team's repository. The limit of reading back: if another session's whole claim, its own read-back included, falls between one session's check and its write, or if the store takes longer than the delay to show a write, both sessions are told they hold the baton. The store then names one of them, and the other is stopped the next time it checks the baton, which it does before training and before every checkpoint.

**The Hugging Face store.** Every write is a commit, and the repository has one head for all runs. Four things follow. The owner decided the first, the third and the fourth on 2 December 2026, and accepted the second, which is how a per-object conditional put was built on a per-repository check, on the same day.

- *Put writes in place, then verifies.* An object is committed under its final name and then compared with the checksum the Hub reports for it: the SHA-256 for a file in large-file storage, the git blob id for a small one. An object that fails is removed and the put is refused. A checkpoint's objects go into a folder nothing refers to until LATEST is switched, which is the temporary name FR-RLY-03 asks for.
- *A conditional put is per object.* The Hub refuses a commit whose parent is no longer the head, and any commit moves the head. A refusal therefore leads to reading the object again: only a change to the object itself is a conflict. A write that cannot get through within five minutes is a store failure, not a conflict.
- *Deleting does not free storage.* The Hub keeps old versions until the history is squashed. A store may therefore offer to reclaim space. This is a capability beside the five operations, not a sixth: only the Hugging Face store has it. The train command uses it after it has released the baton.
- *A checkpoint is one commit.* The Hub limits commits without publishing the limits, and advises several files per commit. A store may therefore offer to put several objects, or to remove several, in one step. Like reclaiming, this is a capability beside the five operations, not a sixth, and only the Hugging Face store has it. Publishing a checkpoint and retention use it where a store has it and the five operations where it does not, with the same result. Each object is still verified on its own, and if one fails none of them is kept.

### Commands

| Command | What it does | Requirements |
| --- | --- | --- |
| probe | Runs gate G0, the shape probe, and keeps its results file in the checkpoint store | FR-BEN-06 to 11 |
| bench | Runs the benchmark and writes a benchmark-log record | FR-BEN-01 to 05 |
| tokenizer | Trains or loads a tokenizer and prints its hash | FR-DAT-01 to 04 |
| data | Downloads, verifies and tokenises shards | FR-DAT-05 to 09 |
| train | Runs one segment of a run: claim, resume, train, save, release. Needs the account label, the burn rate and the session time. Can take a baton over | FR-TRN, FR-RLY |
| relay | `status` shows the baton and the run log; `release` frees the caller's own baton after their session died; `takeover` takes a stale baton over and frees it; `usage` sums compute units, hours and tokens; `accept` compares the acceptance runs and writes the acceptance record; `check-store` tries the checkpoint store and reports what works; `compact` reclaims the space deleted checkpoints still hold | FR-RLY-05 to 08, FR-RLY-16 to 18, NFR-15 |
| eval | Computes validation loss, CORE, chat evaluation, the behaviour test, the tool test or the thinking test, and writes a result record to the store and to a file. Only `val-loss` is built | FR-EVL, FR-FTN-10, FR-TUL-09, FR-THK-08 |
| ablate | Runs an ablation's variants and builds its comparison table | FR-ABL |
| finetune | Prepares the fine-tuning data and runs chat fine-tuning from a base checkpoint | FR-FTN-01 to 03, FR-FTN-15 to 23 |
| behaviour | Builds the behaviour set, draws review samples, checks overlap with the test suite | FR-FTN-04 to 08 |
| tools | Builds the tool conversations, runs their calls against the registry, draws review samples | FR-TUL-03 to 06 |
| rl | Runs one segment of the reinforcement-learning stage | FR-RLS |
| chat | Opens the chat command line | FR-INF |
| report | Generates a gate report from result records | FR-REP-01, 02 |
| release | Assembles and guards a release package | FR-REP-03 to 07 |

### Outside interfaces

- **Colab.** The system reads the GPU type and memory at start, and reads tokens from Colab's secret store. It assumes the session can end at any time.
- **Dataset hosts.** Shards and evaluation tasks are downloaded over HTTPS and checked against recorded checksums.
- **Generator model.** The behaviour-set builder calls an open-weight model through one function that takes a seed conversation and returns candidates, so the model can be swapped (OI-6). The tool conversations are made through the same function.
- **Judge model.** The reinforcement-learning stage asks the judge through one function that takes a prompt, two answers and a principle and returns the label of the comparison, so the judge can be swapped (OI-15).

## Constraints, assumptions and dependencies

### Constraints

| ID | Constraint |
| --- | --- |
| C-1 | **Hardware.** One GPU per session. The L4, with 22.5 GB usable, is the reference. The T4 has 15 GB and no bf16. The A100 is used only if G0 shows it is better value per compute unit. |
| C-2 | **Compute.** Compute is bought on one Colab account, in the order the roadmap gives: a 100-unit pack first, then Colab Pro+ by the month. The roadmap totals about 265–500 L4-hours, an estimate. |
| C-3 | **Sessions.** A Colab session can end without warning and has a time limit. Nothing on the session's disk survives it. |
| C-4 | **No special kernels.** No FP8, Flash Attention 3 or custom GPU kernels. |
| C-5 | **Codebase.** New code. The CORE evaluation is the only code reused from another project. The GPT-2 vocabulary files are kept in the repository with their notice. |
| C-6 | **Licence.** Apache-2.0 for the repository. |
| C-7 | **Language.** English only. |
| C-8 | **Team.** Four people. The holder of the paying account runs every session; the others share the cost, the code and the review. A relay turn must need no help from anyone else. |

### Assumptions

None of these has been measured. Each names what changes if it turns out wrong.

| ID | Assumption | If it is wrong |
| --- | --- | --- |
| A-1 | An L4 burns 1.7–1.94 compute units an hour, and a unit balance makes the L4 and the A100 selectable. | The units to buy change. If the cards are not selectable, buying stops after the first pack. No requirement changes. |
| A-2 | The Enos config fits an L4 at a useful batch size. | Depth or context length is reduced and G3 is re-estimated. |
| A-3 | The public recipes hold up on an L4 without FP8, Flash Attention 3 or custom kernels, within the roadmap's 1.5–2× margin. | Gate estimates grow. The third ablation measures the gap. |
| A-4 | A relayed run matches an uninterrupted one within the spread between seeds. | No gate run starts until the cause is fixed (FR-RLY-18). |
| A-5 | The checkpoint store accepts 7–9 GB checkpoints at an upload speed that fits in the last minutes of a session. | The checkpoint interval, the retention count or the backend changes (OI-2). |
| A-6 | The G1 and G2 lines are defined on FineWeb with the GPT-2 tokenizer. | G1 and G2 use whatever data and tokenizer the public code uses. |
| A-7 | An open-weight generator exists that the team can run and whose licence allows training on its output. | The team chooses another way to build the behaviour set (OI-6). |
| A-8 | The generator can write tool conversations in a loop with the registry, and a useful share of them is not rejected (FR-TUL-05). | The owner chooses again who writes them: a program for the calls and the generator for the requests, or a program for all of it. |
| A-9 | A model at the G3 line can learn to call tools well enough to pass a tool test. | G4 fails on the tool test. The owner revisits its pass lines or its place in G4. |
| A-10 | A judge model exists whose terms allow comparing Enos's answers for training. | The alignment part of the reinforcement-learning stage does not run, and alignment rests on the behaviour set (OI-15). |
| A-11 | Thinking makes a model at the G3 line more often right on some kind of task. | G4 fails on the thinking test. The owner revisits its pass lines or its place in G4. |
| A-12 | A preference model trained on a few thousand comparisons tells a better answer from a worse one well enough to train against. | The alignment part does not start (FR-RLS-19), and alignment rests on the behaviour set. |

### Dependencies

| Dependency | Used for | Note |
| --- | --- | --- |
| Google Colab | All GPU work | GPU types, limits and unit prices can change |
| PyTorch | Model, training, inference | Pinned to 2.10.0 in the lock file (OI-10, resolved) |
| FineWeb | Training and validation tokens of G1 and G2: the GPT-2 token ids of its 10-billion-token sample, from the Hugging Face dataset `kjj0/fineweb10B-gpt2` at one fixed revision, which is the token stream the public records read | The shards: MIT, by their dataset card. The text: ODC-By 1.0 and the CommonCrawl Terms of Use. Recorded on 13 December 2026 (NFR-11) |
| ClimbMix | Candidate pretraining text for Enos | Licence to be recorded (NFR-11) |
| GPT-2 tokenizer | G1 and G2 | OpenAI's vocabulary files are kept in the repository under their Modified MIT licence and checked against pinned hashes on load. Encoding is done by the tiktoken library |
| NumPy, safetensors, tiktoken | Token shards, checkpoint tensors, byte-pair encoding | Pinned in the lock file |
| huggingface_hub | The checkpoint store | 2.5.0 in the lock file. It brings the Hub's own transfer extension, `hf-xet`, which is not code of this project |
| nanochat's CORE evaluation and its task data | G3 | MIT; notice kept |
| Chat fine-tuning and evaluation data | G4 | nanochat's pipeline uses SmolTalk, ARC, GSM8K, HumanEval and MMLU. The Enos mix is TBD (OI-7) |
| Checkpoint store backend | Relay | A private Hugging Face repository (OI-2, resolved). Built, and tried only against a stand-in |
| Open-weight generator model | Behaviour set and tool conversations | TBD (OI-6) |
| Judge model | The alignment part of the reinforcement-learning stage | TBD (OI-15) |

## Verification and acceptance: gate criteria and traceability

### Test levels

| Level | Where it runs | What it shows |
| --- | --- | --- |
| Unit | CPU, tiny model, on every change | Checkpoint round-trip, cursor resume, baton rules, config hashing and the release guard behave as specified |
| Integration | One short Colab session on a T4 or an L4 | The whole path from shards to a result record works on real hardware |
| Relay acceptance | Four Colab sessions, one small run | A relayed run matches an uninterrupted one (FR-RLY-16, FR-RLY-17) |
| Gate | The gate's own run | The registered pass line is met |

### Gate acceptance

| Gate | Measure | Pass line | Evidence required |
| --- | --- | --- | --- |
| G0 | A first contact, and the memory and speed of a grid of model shapes on the L4 and the A100 | None: it is a measurement | The probe's results file, and the G0 report made from it |
| G1 | Validation loss on FineWeb, GPT-2 Small line (124M) | ≤ 3.28 | Result record, run log, relay acceptance record |
| G2 | Validation loss on FineWeb, GPT-2 Medium line (350M) | ≤ 2.92 | Result record, run log, the four ablation decisions |
| G3 | CORE, all tasks, no caps | > 0.2565, the GPT-2 XL line | Result record, run log, CORE parity record, memory check |
| G4 | Behaviour test per category, the tool test, the thinking test, and chat evaluation | Per-category lines TBD (OI-5); tool-test lines TBD (OI-12); thinking-test lines TBD (OI-19); chat evaluation does not drop beyond the registered tolerance (OI-9) | Behaviour test record, tool test record, thinking test record, chat evaluation record, review log, generator licence record. For a candidate from the reinforcement-learning stage, also the comparison of FR-RLS-10 and the record of the judge's terms |

A gate is accepted when its evidence is in the repository and its result record shows a pass against a pass line registered before the run. A gate result from one seed is accepted as single-seed and reported that way.

### Traceability

| Roadmap decision | Requirements |
| --- | --- |
| Dense architecture on the public speedrun backbone | FR-MOD-01 to 03 |
| No FP8, Flash Attention 3 or custom kernels | FR-MOD-04, NFR-03 |
| Muon and AdamW; bf16 compute on fp32 weights | FR-TRN-01, FR-MOD-07 |
| G0 shape probe on the L4 and the A100 | FR-BEN-06 to 11 |
| G1 and G2 on FineWeb with the GPT-2 tokenizer | FR-DAT-01, FR-EVL-01 |
| Tokenizer reserves the conversation, tool and thinking tokens before pretraining | FR-DAT-03, FR-DAT-11, FR-FTN-03 |
| Relay training across sessions | FR-RLY-01 to 15, NFR-02, NFR-05, NFR-12 |
| Checkpoint contents; saved every 20–30 minutes and at session end | FR-RLY-01, FR-RLY-02 |
| Baton file and a run-log line per segment | FR-RLY-05 to 08, FR-RLY-12 |
| Relay acceptance test, with a compiled run and a compiled relay; a mixed-GPU relay is optional | FR-RLY-16 to 18 |
| Four ablations at equal L4-hours with three seeds | FR-ABL-01 to 07, FR-MOD-05, FR-MOD-06 |
| Pass lines registered before each gate | FR-EVL-05, FR-ABL-02, FR-FTN-10 |
| G3 by CORE from nanochat's script, all tasks, no caps | FR-EVL-02, FR-EVL-03 |
| Every result states GPU type, hours, tokens, seeds and what was not tested | FR-EVL-06, FR-EVL-08, FR-REP-01, NFR-16 |
| Chat fine-tuning from the base model | FR-FTN-01 to 03, FR-FTN-15 to 23, FR-EVL-04 |
| Tool use, taught in fine-tuning and tested in G4 | FR-TUL-01 to 09, FR-FTN-12 |
| Adaptive thinking, decided by the model and tested in G4 | FR-THK-01 to 09, FR-FTN-12 |
| Reinforcement-learning stage: tool tasks, then alignment against a preference model | FR-RLS-01 to 19 |
| Behaviour set: team seeds, a model expands, the team reviews | FR-FTN-04 to 07 |
| Fixed held-out suite with harmless look-alikes | FR-FTN-08 to 11 |
| If G4 fails, the chat model is held | FR-FTN-12, FR-FTN-13, FR-REP-04 |
| Release at G4 with a report | FR-REP-01 to 07 |
| Out of scope: mixture-of-experts, pooled parallel training, other languages | FR-MOD-01, FR-TRN-07, FR-DAT-10 |

Requirements that do not appear in this table have no roadmap source. They are engineering detail added by this document: config hashing, clean stops, atomic writes, the storage interface, inference, secrets handling and testing.

## Risks

| ID | Risk | Effect | How the requirements answer it |
| --- | --- | --- | --- |
| R-1 | The flagship does not fit an L4 at a useful batch size. | G3 slips or the model shrinks. | Memory estimate before training (FR-MOD-09), a short proving run (NFR-04), gradient accumulation (FR-TRN-03), the second ablation. |
| R-2 | A relayed run does not match an uninterrupted one. | Gate results cannot be compared with the public records. | Acceptance test before any gate run (FR-RLY-16 to 18); the same-precision rule (FR-RLY-11). |
| R-3 | The checkpoint store is too slow, too small, or has no conditional write. | Time lost in every segment, or two accounts training the same run. | One storage interface (FR-RLY-13); the backend is judged on those three points (OI-2); read-back confirmation of a claim (FR-RLY-06). |
| R-4 | New code reintroduces bugs the public recipes have already fixed. | L4-hours spent on wrong results. | G1 doubles as a correctness check against a public line; CPU tests on every change (NFR-14). |
| R-5 | The CORE port differs from the original. | The G3 result is not comparable. | Parity check before G3 (FR-EVL-03). |
| R-6 | Colab changes its GPUs, limits or unit prices. | Estimates and budgets shift. | The probe and the benchmark can be rerun at any time (FR-BEN); accounting comes from the run log (NFR-15). |
| R-7 | Generated behaviour data is poor, or the generator's licence forbids training on it. | G4 is delayed. | Licence check first (FR-FTN-07), review sampling (FR-FTN-06), provenance on every item (FR-FTN-05). |
| R-8 | The behaviour set costs chat quality or causes over-refusal. | G4 fails. | Harmless look-alike prompts (FR-FTN-09), the chat-evaluation tolerance (FR-FTN-12), the hold rule (FR-FTN-13). |
| R-9 | The paying account loses access in the middle of a run. | The run stalls until compute is bought on another account. | The run lives in the checkpoint store, not in the account: another member takes the stale baton over by command (FR-RLY-08) and resumes. |
| R-10 | A leaked token gives write access to the checkpoint store. | Weights are corrupted or replaced. | Secrets handling (NFR-07), limited access (NFR-08), checksums and safe loading (NFR-09). |
| R-11 | The hour estimates are scaled from 8×H100 records and not measured. | The total could pass 500 L4-hours. | G0 and G1 measure real throughput before the larger gates are committed to. |
| R-12 | A model at the G3 line cannot call tools well enough to pass the tool test. | G4 fails although the behaviour test passes, and the release is held. | A compact tool list (FR-TUL-02), every training call run against the real tool (FR-TUL-05), look-alike tasks (FR-TUL-06), the rehearsal at small size (FR-FTN-21), and the tool-task part of the reinforcement-learning stage (FR-RLS-05). |
| R-13 | The reinforcement-learning stage learns to earn its reward without doing the task, or moves far from the chat model. | A model that scores better and answers worse. | Rewards registered and computed by rule (FR-RLS-04, FR-RLS-05), no pay for form alone (FR-RLS-06), judging on held-out tasks with the fine-tuned model as the fallback (FR-RLS-10), the report of how far the model moved (FR-RLS-11). |
| R-14 | The judge compares badly, or its terms forbid this use. | The alignment part cannot run, or trains Enos towards the judge's errors. | Terms checked first (FR-RLS-07), the team's own labels on a sample (FR-RLS-08), a behaviour test not graded by the judge alone (FR-RLS-09). |
| R-15 | A tool list, tool results and thinking use up the context length. | Conversations are left out of training, or answers are cut short. | A compact tool list with a set share of the context (FR-TUL-02), limits in the tool loop and on thinking (FR-TUL-07, FR-THK-04), a count of the conversations left out (FR-FTN-17), and the open choice of a longer context for the chat stage (OI-18). |
| R-16 | The generator writes tool conversations with wrong calls or wrong answers. | The model is trained on mistakes. | Every call run against the registry and the reference-answer check (FR-TUL-05), the review sample (FR-FTN-06). |
| R-17 | Thinking does not help a model at the G3 line, or the model thinks everywhere or nowhere. | G4 fails on the thinking test, and the release is held although the other tests pass. | Thinking text whose answers are checked (FR-THK-05), thinking only where a task takes steps (FR-THK-06), a cost on thinking in the reinforcement-learning stage (FR-THK-07), and the rehearsal at small size, which shows it early (FR-FTN-21). |
| R-18 | The preference model is weak: it is trained on a few thousand comparisons, where the paper it follows had hundreds of thousands. | The policy learns to please the preference model and not to follow the constitution. | The test before use (FR-RLS-19), the team's check of the judge (FR-RLS-08), the penalty and the stop on distance (FR-RLS-16, FR-RLS-11), and the fallback (FR-RLS-10). |
| R-19 | The judge's labels for helpfulness are poor, and the team's hand labels are too few to show it. The paper this part follows had people label every such comparison. | The preference model knows harmlessness better than helpfulness, and the policy learns to evade. | The team's labels are drawn at random and their agreement with the judge's is recorded (FR-RLS-18, FR-RLS-08); the number labelled in each way is reported (FR-RLS-18); harmless look-alike prompts in the behaviour test (FR-FTN-09); G4's rule that the chat evaluation does not drop (FR-FTN-12). |
| R-20 | A write to the store before every update meets the Hub's limit on commits, which is not published. | Steps wait on the store, or a segment stops. | A step's write is retried as a checkpoint's is (FR-RLY-02) **(proposed)**, and the store check counts what the Hub accepts (OI-2). The owner was told of this cost and did not change the choice. |

## Open issues

The first seven come from the roadmap. The next four were found while writing this document. OI-12 to OI-20 were added on 12 December 2026 with tool use, the reinforcement-learning stage and thinking.

| ID | Issue | Blocks | From |
| --- | --- | --- | --- |
| OI-1 | The paying account's real compute units, and its burn rate per GPU type. | FR-BEN-02, NFR-15 | Roadmap |
| OI-2 | The checkpoint store backend: a private Hugging Face repository or a shared Drive. **Resolved on 1 December 2026:** a private Hugging Face repository, built behind the storage interface after the local-folder backend passes the relay tests. Still to be measured on the real repository: capacity against the account quota, upload speed from Colab, and the conditional write. The repository is `cassandra-collective/enos-checkpoints`. The backend is built and is tested only against a stand-in; `enos relay check-store` is how a member measures those three. It ran on the real repository twice on 5 December 2026, the second time with the squash: every line passed, and upload was 53.2 and 50.4 MB per second from one 256 MB file. Capacity against the quota after a squash is still to be measured. | NFR-06 until the capacity is sized | Roadmap |
| OI-3 | Workstream owners. | Every requirement group | Roadmap |
| OI-4 | The split of compute units between gates. | NFR-15 | Roadmap |
| OI-5 | Behaviour-test pass lines for each category. | FR-FTN-10, G4 | Roadmap |
| OI-6 | Which open-weight model expands the seeds, and its licence check. Since 12 December 2026 it also writes the tool conversations. | FR-FTN-04, FR-FTN-07, FR-TUL-04 | Roadmap |
| OI-7 | The rest of the fine-tuning data mix. | FR-FTN-02 | Roadmap |
| OI-8 | How behaviour-test answers are graded: by the team, by fixed rules, or by a judge model. | FR-FTN-11, G4 | This document |
| OI-9 | What the chat evaluation is compared with to show no drop, and the tolerance. A fine-tune without the behaviour set is the cleanest comparison and costs one extra fine-tune. | FR-FTN-12, G4 | This document |
| OI-10 | Python and PyTorch versions, and the config file format. **Resolved on 1 December 2026:** Python 3.12 only. PyTorch pinned to 2.10.0, the newest version confirmed in a Colab runtime image (2026.04); a notebook installs the pin only when the runtime's version differs. Configs are TOML files. Dependencies are locked with uv. **Amended on 5 December 2026,** after a Colab runtime was seen to be Python 3.13.16 with PyTorch 2.14.1: on Colab the install script has uv build a Python 3.12 environment from the lock file, in `.venv` inside the checkout, and the notebooks put it first on the session's PATH. `enos` refuses any other Python, with no override (NFR-17). The pinned PyTorch is therefore always installed into that environment, whatever the runtime's own version, and the rule above, to install the pin only when the runtime's version differs, no longer applies. Built and tested on a CPU; not yet tried on Colab. | Nothing | This document |
| OI-11 | The proposed values to accept or change: two retained checkpoints, a stale limit of three checkpoint intervals, ten-minute CPU tests, safetensors, and the command names. | FR-RLY-04, FR-RLY-07, NFR-14, FR-REP-07 | This document |
| OI-12 | Tool-test pass lines, and whether the measures on tools unseen in training carry pass lines. | FR-TUL-09, G4 | The decisions of 12 December 2026 |
| OI-13 | The update of the reinforcement-learning stage, and how its checkpoints are compared. **Resolved in part on 12 December 2026:** the update is a policy gradient with a penalty against the checkpoint the stage started from (FR-RLS-16). The penalty is taken from the reward, as the Constitutional AI paper does, and not added to the loss, as minimind does: the owner decided this later the same day. Still open: the penalty's weight, for which the paper's 0.001 is the starting value; the learning rate, its schedule and the state the optimizer starts with; and the measures and the margins by which a part's checkpoint is compared with the candidate before it. They wait for the rehearsal. | FR-RLS-10, FR-RLS-16 | The decisions of 12 December 2026 |
| OI-14 | Whether the reinforcement-learning stage can drive the one trainer, and how a step of it resumes under the relay. **Resolved on 12 December 2026:** it drives the one trainer (FR-RLS-01). A step is whole or not at all, its answers are written to the store before the update, and a step done again from stored answers stands in for the third of the hand-over checks (FR-RLS-03, FR-RLS-14). This is about the stage's own training. The training of the preference model is OI-20. | Nothing | Roadmap |
| OI-15 | The alignment part. **Resolved in part on 12 December 2026:** the judge's comparisons train a preference model of the team's own, as in the Constitutional AI paper (FR-RLS-07, FR-RLS-17); the comparisons for helpfulness are labelled by the team by hand in part and by the judge for the rest (FR-RLS-18), which the owner decided later the same day in place of labelling all of them by hand; the supervised stage is the behaviour set, with no rewritten answers. Still open: the constitution's text; the judge model, where it runs and its terms of use; how many comparisons there are, of each kind, and how many of those for helpfulness the team labels; and the pass lines of FR-RLS-08 and FR-RLS-19. | FR-RLS-07, FR-RLS-08, FR-RLS-17 to 19 | Roadmap |
| OI-16 | The design of adaptive thinking. **Resolved on 12 December 2026:** the model decides when it is left alone and the caller can overrule it (FR-THK-02); the training text comes from programs, worked solutions and the generator, with the generator's kept only where the final answer checks (FR-THK-05); and the thinking test is part of G4 (FR-FTN-12). FR-THK specifies it. Its pass lines are OI-19. | Nothing | The decisions of 12 December 2026 |
| OI-17 | The compute for the reinforcement-learning stage, for making the tool conversations, and for the rehearsal of the chat stage (FR-FTN-21). The roadmap's 265–500 L4-hours include none of them. The owner decided on 12 December 2026 that the stage's budget is set only after two measurements (FR-RLS-12). Every figure is still open. | NFR-15, OI-4, FR-RLS-12 | Roadmap |
| OI-18 | The context length of the chat stage: 2,048 as in pretraining, or longer. A tool list, tool results and thinking all use it. | FR-TUL-02, FR-FTN-17 | Roadmap |
| OI-19 | Thinking-test pass lines, and which of its measures carry one. | FR-THK-08, G4 | The decisions of 12 December 2026 |
| OI-20 | How the preference model is trained. Its loss is on a pair of answers and not on tokens, and it needs a score read at the end of an answer, which the model does not have. Open: whether the one trainer trains it; which checkpoint it starts from; which checkpoint writes the pairs the judge compares; and how a pair fits a pass, since a pair is two sequences and an L4 held two at once only at a context of 1,024. | FR-RLS-17 | The decisions of 12 December 2026 |

These are not open decisions, because the four ablations set them: the Enos corpus, vocabulary size, context length, batch size, which public tricks stay, and whether the n-gram table is used.

## Not verified, and sources

### Not verified

- Implementation has started. [TRACEABILITY.md](TRACEABILITY.md) lists what is built and tested, and every test so far runs on a CPU. No requirement has been verified on Colab hardware, and this document has been checked only by reading it against the roadmap.
- Every hour estimate and gate figure is carried from the roadmap. The roadmap scales public 8×H100 records by nominal throughput, and nothing has been measured on an L4. The G3 figure of 180–350 L4-hours is the owner's re-estimate of 5 December 2026 by flop arithmetic; its derivation is not in the repository.
- Whether the Enos config fits its card in a real run is not verified. The shape probe measured its shape on an L4 on 5 December 2026, on random tokens with no validation beside it: at context 2,048 it fits at one sequence per forward pass. The card for G3 is not chosen.
- That the G1 and G2 lines are defined on FineWeb with the GPT-2 tokenizer is from memory, to be confirmed in modded-nanogpt's code.
- nanochat's licence and script layout were read from its repository page on 1 December 2026. Its CORE script was not read line by line, so the work needed to port it is unknown.
- The Hugging Face client library documents a `parent_commit` argument that makes a commit fail when the branch has moved. This was read again on 2 December 2026 in the documentation and the source of version 2.5.0, the version now locked. Neither says which error a refusal raises, or that the check is atomic. It has not been tried on the real service. FR-RLY-06 depends on it, and until `enos relay check-store` has passed there, a claim is also confirmed by reading it back.
- The Hugging Face backend has run only against a stand-in written from that documentation. Upload speed, the quota, rate limits and behaviour under Xet storage are unknown.
- The 7–9 GB checkpoint size is the roadmap's estimate and not a measurement.
- No dataset licence and no generator licence has been checked.
- The diagrams show the design of 1 December 2026. Most of what they show is not built yet, and they show none of tool use, thinking and the reinforcement-learning stage.
- Tool use, thinking, the reinforcement-learning stage and FR-FTN-15 to 23 were specified on 12 December 2026 from a comparison with minimind and nanochat. None of it is built. The reinforcement-learning stage is designed on paper only. What the two projects do was read in their repositories on that day; [the record](implementations/2026-12-12-chat-stage-plan.md) says which files were read and which were not.
- The token counts behind FR-TUL-02 were measured once, on a CPU, with the GPT-2 vocabulary, on text written for the purpose: eight tools took 744 tokens as JSON schemas and 173 as one line each. Enos's own tokenizer is not built, and its counts will differ.
- Whether a model at the G3 line can pass a tool test is not known (A-9). minimind's README reports 12 of 20 on its own tool tasks after fine-tuning and 17 of 20 after reinforcement learning, for a 64M model. The script that scored them was not read.
- Whether thinking makes a model at the G3 line more often right is not known (A-11). The roadmap gives it as general experience that such a model scores close to zero on GSM8K, and minimind measures no effect of its think block.
- The reinforcement-learning stage has no cost estimate. The roadmap's 265–500 L4-hours do not include it (OI-17).
- The reserved tokens were accepted on 12 December 2026. No tokenizer has been trained with them, and the Enos tokenizer is not built.
- The owner accepted the rest of the wording of 12 December 2026 as drafted, on that day: FR-DAT-11, FR-FTN-15 to 23, FR-TUL-01 to 09, FR-THK-01 to 09, FR-RLS-01 to 19 and the rows that follow from them. Acceptance fixes what is to be built. None of it is built, the values marked "(proposed)" stay defaults, and OI-12, OI-13, OI-15 and OI-17 to OI-20 stay open.
- After that acceptance the owner changed two requirements by decisions of the same day: FR-RLS-16, where the penalty is now taken from the reward, and FR-RLS-18, where the labels for helpfulness are now the team's in part and the judge's for the rest. The paper used people's labels only for helpfulness, and names a mix of people's and a model's labels as something it could do and did not.
- The design of the reinforcement-learning stage was decided on 12 December 2026 from a brief whose figures are arithmetic on G0's measurements. Nothing of the stage exists or was run. How fast the model writes is not measured, and there is no inference engine to measure it with.
- How well a preference model does when it is trained on a few thousand comparisons at this size is not known (A-12). The papers the alignment part follows trained theirs on hundreds of thousands, at up to 52B parameters, and report policies that over-optimised against them. Their appendices were not read.

### Sources

- [Cassandra Enos Roadmap Plan](ROADMAP.md), for gates, estimates, decisions and open questions.
- [nanochat](https://github.com/karpathy/nanochat), for its licence, its script layout and the reference chat pipeline.
- [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt), for the baseline recipe and the G1 and G2 records, as cited in the roadmap.
- [minimind](https://github.com/jingyaogong/minimind), for its tool use, reinforcement learning and thinking, as compared on 12 December 2026.
- Bai et al., [Constitutional AI](https://arxiv.org/abs/2212.08073) and [the paper it builds on](https://arxiv.org/abs/2204.05862), for the alignment part of the reinforcement-learning stage.
