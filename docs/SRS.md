# Cassandra Enos Software Requirements Specification

1 December 2026 · Mert Efe Şensoy

This specification states what the Cassandra Enos software must do to train, evaluate and release the model described in the [Cassandra Enos Roadmap Plan](ROADMAP.md). It is a draft. Implementation has started: [TRACEABILITY.md](TRACEABILITY.md) shows which requirements are built and which test covers each. Nothing has been run on Colab hardware yet, and requirements marked TBD wait on open decisions.

## Introduction

### Purpose

This document specifies the software that trains, evaluates and releases Cassandra Enos, a dense language model built by a four-person team on Google Colab compute bought on one account. It turns the Cassandra Enos Roadmap Plan into requirements that can each be checked, and it is the reference for what to build and how each part is accepted.

### Scope

The system covers the whole pipeline: hardware benchmark, tokenizer and data, the model, training, relay training across sessions, evaluation, ablations, chat fine-tuning, the behaviour set and its test, a chat command line, and release.

It does not cover mixture-of-experts models, pooled parallel training, reinforcement learning, languages other than English, safeguards around a deployed model, or any hosted service or web interface.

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

### References

1. [Cassandra Enos Roadmap Plan](ROADMAP.md): the source of every gate, estimate and decision used here.
2. [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt): the public speedrun recipes and the records behind G1 and G2.
3. [nanochat](https://github.com/karpathy/nanochat): the CORE evaluation, the record behind G3, and the reference chat pipeline.
4. ISO/IEC/IEEE 29148, followed loosely for the form of this document.

## System context

The system runs inside Colab sessions that team members start. It has no server of its own, so everything that must outlive a session is written to the checkpoint store or the repository.

![The software has no server: state lives in the store and the repository](img/srs-system-context.png)

*System context · the software and seven outside parties*

Arrows show the direction data moves. The repository and the checkpoint store are both read and written. Datasets and the generator are only read. A release is written once, after G3 and G4.

| Outside party | What crosses the boundary |
| --- | --- |
| Team member | Starts a notebook, enters the account's burn rate, claims and releases the baton, reviews behaviour samples |
| Colab runtime | A GPU (T4, L4 or A100), a session time limit, and a local disk that does not persist |
| Code repository | Code, configs, registered pass lines, result records and reports |
| Checkpoint store | Checkpoints, the baton file and the run log |
| Dataset hosts | Corpus shards (FineWeb, ClimbMix) and evaluation task data |
| Open-weight generator | Expanded behaviour conversations, made from the team's seeds |
| Public release | Weights, tokenizer, model card and gate reports |

## Architecture

The subsystems sit around one spine. Data enters as text shards, becomes checkpoints, then result records, then a release. The tokenizer, the model, storage and inference each serve one stage of that spine, and the run drivers decide what the trainer does.

![One spine carries data from shards to release; every other part plugs into it](img/srs-architecture.png)

*Architecture · a five-stage spine and the parts that serve it*

Chat fine-tuning is the trainer and the relay layer run again with a different data mix, which is why it appears as a driver and not as a second trainer.

| Subsystem | Responsibility | Requirements |
| --- | --- | --- |
| Probe and benchmark | The probe is gate G0: a first contact with a GPU, then what fits, how fast, and what a step costs, for a grid of model shapes. The benchmark measures tokens per second, memory and tokens per compute unit of one config | FR-BEN |
| Tokenizer | Trains and loads the vocabulary; reserves conversation and tool tokens | FR-DAT |
| Data pipeline | Downloads, verifies and tokenises shards; serves batches from a resumable cursor | FR-DAT |
| Model | The dense transformer, sized by depth, with switchable components | FR-MOD |
| Trainer | Optimizers, schedules, mixed precision, logging and clean stops | FR-TRN |
| Relay layer | Checkpoints, baton and run log; hands a run between accounts | FR-RLY |
| Storage interface | One interface over the checkpoint store, whichever backend is chosen | FR-RLY |
| Evaluation | Validation loss, CORE, chat evaluation and the behaviour test | FR-EVL, FR-FTN |
| Ablation runner | Runs variants across seeds at equal budgets and compares them | FR-ABL |
| Fine-tuning | Chat fine-tuning from a base checkpoint; builds the behaviour set | FR-FTN |
| Inference | The generation engine and the chat command line | FR-INF |
| Registry and release | Result records, gate reports and the release package | FR-REP |

### Design rules

- **A run is its config, seed and commit.** Nothing depends on which account or which GPU runs a segment, except speed.
- **No state lives only in a session.** Anything a later session needs goes through the storage interface.
- **One trainer.** The benchmark, pretraining, ablations and chat fine-tuning all drive the same trainer with different configs.
- **Evaluation only reads.** It loads checkpoints and writes result records, and never changes a run.
- **Reports are generated.** A number reaches a report or a model card only from a result record.

## Workflow

Work moves through ten steps and stops at five gates. A step starts only when the one before it has met its exit condition, so GPU time is never spent on top of an unproven result.

![Each gate must pass before the next step spends any GPU time](img/srs-gate-workflow.png)

*Gate workflow · ten steps, five gates, four failure paths*

G0 has no pass line: it is a measurement. It decides the context length of Enos, the card for G3 and the micro-batch of every gate run. The failure paths for G1, G2 and G3 are proposals. The roadmap fixes only what happens when G4 fails.

| Step | Starts when | Done when | If it fails |
| --- | --- | --- | --- |
| G0 Shape probe | Compute is bought, and the L4 or the A100 can be selected | The first contact is in order, and the grid is recorded for the L4 and the reduced grid for the A100 | Not pass or fail. If neither card can be selected, nothing else runs |
| Baseline port and relay test | G0 is recorded | The dense baseline trains and the relay acceptance test passes | The relay is fixed before any gate run |
| G1 | The relay test has passed and the pass line is registered | Validation loss ≤ 3.28 | Fix the baseline and rerun |
| Ablations | G1 has passed | All four have a decision by their registered rule | An ablation with no clear winner keeps the baseline setting **(proposed)** |
| G2 | The ablation decisions are recorded | Validation loss ≤ 2.92 | Fix and rerun |
| Pretrain Enos | G2 has passed and the flagship config is shown to fit an L4 | The schedule's last step is reached | Resume from the last verified checkpoint |
| G3 | Pretraining is complete | CORE > 0.2565 | Reported as not passed; the team decides whether to train longer or revise the recipe |
| Chat fine-tuning | G3 has passed and the behaviour set is reviewed | A chat checkpoint exists | Rerun |
| G4 | The behaviour-test pass lines are registered | The behaviour test passes and the chat evaluation does not drop | The chat model is held, fixed and retested; the base model and the G3 result may be published |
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
| FR-DAT-03 | The Enos tokenizer shall reserve conversation and tool tokens before pretraining starts, so that fine-tuning adds no new token ids. | Must | Test |
| FR-DAT-04 | A tokenizer shall be identified by a hash of its vocabulary, recorded in every config that uses it. | Must | Test |
| FR-DAT-05 | The data pipeline shall download corpus shards (FineWeb, ClimbMix) and verify each against a recorded checksum before use. | Must | Test |
| FR-DAT-06 | Tokenising a shard shall be deterministic: the same shard and tokenizer give byte-identical output. A shard that is published as token ids shall not be tokenised again: it shall be verified against its checksum, refused under any tokenizer but the one whose vocabulary it names, and stored with its ids unchanged. Before such a dataset is first used, a sample of it shall be decoded and encoded again with the project's tokenizer, and the count of documents that come back unchanged recorded. | Must | Test |
| FR-DAT-07 | The data position shall be a serialisable cursor (shard, offset, pass number), so that a resumed run reads exactly the tokens an uninterrupted run would. | Must | Test |
| FR-DAT-08 | The validation split shall be fixed, held out from training, and identified by checksum in every result record. | Must | Inspection |
| FR-DAT-09 | The pipeline shall fetch only the shards a segment needs and stay within the session's local disk. | Should | Demo |
| FR-DAT-10 | All training and evaluation text shall be English. | Must | Inspection |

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

After G3 the base model becomes a chat model through one fine-tuning stage. A light alignment pass rides in that stage as the behaviour set: conversations that teach identity, honesty about limits, and refusal of clearly harmful requests. No house tone is trained.

![The training set and the test suite come from one spec but share no prompts](img/srs-behaviour-set.png)

*Behaviour set · built from one spec, tested on a held-out suite*

The suite that judges the behaviour set is written apart from it and checked against it, so a pass cannot come from memorised prompts. If the test fails, the chat model is held, and the base model and the G3 result may still be published.

| ID | Requirement | Priority | Verified by |
| --- | --- | --- | --- |
| FR-FTN-01 | Chat fine-tuning shall start from a named base checkpoint and reuse the trainer and the relay layer. | Must | Demo |
| FR-FTN-02 | The fine-tuning data mix shall be defined by a config: its sources, the share of each, and the share of the behaviour set. The mix is TBD (OI-7). | Must | Inspection |
| FR-FTN-03 | Fine-tuning shall use only the conversation and tool tokens the tokenizer reserved. | Must | Test |
| FR-FTN-04 | The behaviour-set builder shall take a written spec and about 100 seed conversations from the team, and produce a set of a few thousand with an open-weight generator model. | Must | Demo |
| FR-FTN-05 | Every conversation in the set shall carry its provenance: category, seed or generated, generator and version, the seed it came from, and review status. | Must | Test |
| FR-FTN-06 | The builder shall draw a random review sample of a set size, record each reviewer's decision, and exclude rejected items. | Must | Test |
| FR-FTN-07 | The generator's name, version and licence shall be recorded, and the licence checked for permission to train on its output, before any generated item is used. | Must | Inspection |
| FR-FTN-08 | The behaviour test suite shall be fixed, held out, and disjoint from the behaviour set. The builder shall check the two for exact and near-duplicate prompts. | Must | Test |
| FR-FTN-09 | The suite shall cover identity, honesty about limits, and refusal of clearly harmful requests, and shall include harmless look-alike prompts that measure over-refusal. | Must | Inspection |
| FR-FTN-10 | The behaviour test shall report a pass rate per category and compare each with its registered pass line. The pass lines are TBD (OI-5). | Must | Test |
| FR-FTN-11 | The method that grades an answer as pass or fail shall be fixed and registered together with the pass lines. The method is TBD (OI-8). | Must | Inspection |
| FR-FTN-12 | G4 shall pass only if every category meets its pass line and the chat evaluation does not drop by more than a registered tolerance against a registered comparison (OI-9). | Must | Analysis |
| FR-FTN-13 | If G4 fails, the release command shall refuse to publish the chat model. Publishing the base model and the G3 result shall stay possible. | Must | Test |
| FR-FTN-14 | No reinforcement-learning stage shall be included. | Must | Inspection |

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
| FR-REP-06 | The model card shall state the training data, tokenizer, compute used, gate results with their limits, the behaviour test result, and known limitations. | Must | Inspection |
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
| eval | Computes validation loss, CORE, chat evaluation or the behaviour test, and writes a result record to the store and to a file. Only `val-loss` is built | FR-EVL, FR-FTN-10 |
| ablate | Runs an ablation's variants and builds its comparison table | FR-ABL |
| finetune | Runs chat fine-tuning from a base checkpoint | FR-FTN-01 to 03 |
| behaviour | Builds the behaviour set, draws review samples, checks overlap with the test suite | FR-FTN-04 to 08 |
| chat | Opens the chat command line | FR-INF |
| report | Generates a gate report from result records | FR-REP-01, 02 |
| release | Assembles and guards a release package | FR-REP-03 to 07 |

### Outside interfaces

- **Colab.** The system reads the GPU type and memory at start, and reads tokens from Colab's secret store. It assumes the session can end at any time.
- **Dataset hosts.** Shards and evaluation tasks are downloaded over HTTPS and checked against recorded checksums.
- **Generator model.** The behaviour-set builder calls an open-weight model through one function that takes a seed conversation and returns candidates, so the model can be swapped (OI-6).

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
| Open-weight generator model | Behaviour set | TBD (OI-6) |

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
| G4 | Behaviour test per category, and chat evaluation | Per-category lines TBD (OI-5); chat evaluation does not drop beyond the registered tolerance (OI-9) | Behaviour test record, chat evaluation record, review log, generator licence record |

A gate is accepted when its evidence is in the repository and its result record shows a pass against a pass line registered before the run. A gate result from one seed is accepted as single-seed and reported that way.

### Traceability

| Roadmap decision | Requirements |
| --- | --- |
| Dense architecture on the public speedrun backbone | FR-MOD-01 to 03 |
| No FP8, Flash Attention 3 or custom kernels | FR-MOD-04, NFR-03 |
| Muon and AdamW; bf16 compute on fp32 weights | FR-TRN-01, FR-MOD-07 |
| G0 shape probe on the L4 and the A100 | FR-BEN-06 to 11 |
| G1 and G2 on FineWeb with the GPT-2 tokenizer | FR-DAT-01, FR-EVL-01 |
| Tokenizer reserves conversation and tool tokens before pretraining | FR-DAT-03, FR-FTN-03 |
| Relay training across sessions | FR-RLY-01 to 15, NFR-02, NFR-05, NFR-12 |
| Checkpoint contents; saved every 20–30 minutes and at session end | FR-RLY-01, FR-RLY-02 |
| Baton file and a run-log line per segment | FR-RLY-05 to 08, FR-RLY-12 |
| Relay acceptance test, with a compiled run and a compiled relay; a mixed-GPU relay is optional | FR-RLY-16 to 18 |
| Four ablations at equal L4-hours with three seeds | FR-ABL-01 to 07, FR-MOD-05, FR-MOD-06 |
| Pass lines registered before each gate | FR-EVL-05, FR-ABL-02, FR-FTN-10 |
| G3 by CORE from nanochat's script, all tasks, no caps | FR-EVL-02, FR-EVL-03 |
| Every result states GPU type, hours, tokens, seeds and what was not tested | FR-EVL-06, FR-EVL-08, FR-REP-01, NFR-16 |
| Chat model with a light alignment pass | FR-FTN-01 to 03, FR-EVL-04 |
| Behaviour set: team seeds, a model expands, the team reviews | FR-FTN-04 to 07 |
| Fixed held-out suite with harmless look-alikes | FR-FTN-08 to 11 |
| If G4 fails, the chat model is held | FR-FTN-12, FR-FTN-13, FR-REP-04 |
| Release at G4 with a report | FR-REP-01 to 07 |
| Out of scope: mixture-of-experts, pooled parallel training, reinforcement learning, other languages | FR-MOD-01, FR-TRN-07, FR-FTN-14, FR-DAT-10 |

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

## Open issues

The first seven come from the roadmap. The last four were found while writing this document.

| ID | Issue | Blocks | From |
| --- | --- | --- | --- |
| OI-1 | The paying account's real compute units, and its burn rate per GPU type. | FR-BEN-02, NFR-15 | Roadmap |
| OI-2 | The checkpoint store backend: a private Hugging Face repository or a shared Drive. **Resolved on 1 December 2026:** a private Hugging Face repository, built behind the storage interface after the local-folder backend passes the relay tests. Still to be measured on the real repository: capacity against the account quota, upload speed from Colab, and the conditional write. The repository is `cassandra-collective/enos-checkpoints`. The backend is built and is tested only against a stand-in; `enos relay check-store` is how a member measures those three. It ran on the real repository twice on 5 December 2026, the second time with the squash: every line passed, and upload was 53.2 and 50.4 MB per second from one 256 MB file. Capacity against the quota after a squash is still to be measured. | NFR-06 until the capacity is sized | Roadmap |
| OI-3 | Workstream owners. | Every requirement group | Roadmap |
| OI-4 | The split of compute units between gates. | NFR-15 | Roadmap |
| OI-5 | Behaviour-test pass lines for each category. | FR-FTN-10, G4 | Roadmap |
| OI-6 | Which open-weight model expands the seeds, and its licence check. | FR-FTN-04, FR-FTN-07 | Roadmap |
| OI-7 | The rest of the fine-tuning data mix. | FR-FTN-02 | Roadmap |
| OI-8 | How behaviour-test answers are graded: by the team, by fixed rules, or by a judge model. | FR-FTN-11, G4 | This document |
| OI-9 | What the chat evaluation is compared with to show no drop, and the tolerance. A fine-tune without the behaviour set is the cleanest comparison and costs one extra fine-tune. | FR-FTN-12, G4 | This document |
| OI-10 | Python and PyTorch versions, and the config file format. **Resolved on 1 December 2026:** Python 3.12 only. PyTorch pinned to 2.10.0, the newest version confirmed in a Colab runtime image (2026.04); a notebook installs the pin only when the runtime's version differs. Configs are TOML files. Dependencies are locked with uv. **Amended on 5 December 2026,** after a Colab runtime was seen to be Python 3.13.16 with PyTorch 2.14.1: on Colab the install script has uv build a Python 3.12 environment from the lock file, in `.venv` inside the checkout, and the notebooks put it first on the session's PATH. `enos` refuses any other Python, with no override (NFR-17). The pinned PyTorch is therefore always installed into that environment, whatever the runtime's own version, and the rule above, to install the pin only when the runtime's version differs, no longer applies. Built and tested on a CPU; not yet tried on Colab. | Nothing | This document |
| OI-11 | The proposed values to accept or change: two retained checkpoints, a stale limit of three checkpoint intervals, ten-minute CPU tests, safetensors, and the command names. | FR-RLY-04, FR-RLY-07, NFR-14, FR-REP-07 | This document |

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
- The diagrams show the intended design. Most of what they show is not built yet.

### Sources

- [Cassandra Enos Roadmap Plan](ROADMAP.md), for gates, estimates, decisions and open questions.
- [nanochat](https://github.com/karpathy/nanochat), for its licence, its script layout and the reference chat pipeline.
- [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt), for the baseline recipe and the G1 and G2 records, as cited in the roadmap.
