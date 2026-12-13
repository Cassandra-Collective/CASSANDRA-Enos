# Working rules for Cassandra Enos

Cassandra Enos is a dense language model that a four-person team trains on
Google Colab compute bought on one account, on an L4 or an A100. A Colab
session can end without warning, so one training run is resumed across
sessions from shared checkpoints (relay training). The relay was built to
hand a run between four pooled accounts; since 5 December 2026 it is crash
recovery between one account's sessions.

Compute is scarce. A bug found on Colab costs hours the team does not have, so
everything must first be proven on a CPU with a tiny model.

Read these before changing anything:

- `docs/SRS.md` is the specification. Every requirement has an ID such as FR-RLY-05.
- `docs/ROADMAP.md` is the reason behind it.
- `docs/TRACEABILITY.md` shows what is built and which test covers it.

## How to make decisions

- Ask before you commit to a plan or an ordering. Put each decision to the
  project owner as a multiple-choice question with your recommendation first,
  and wait for the answer. If there is no answer, do not proceed on a default.
- The SRS lists open issues (OI-1 to OI-20). Do not settle them yourself.
  Raise one when it starts to block you. Until then, build behind an interface
  so the answer can change later.
- Values the SRS marks "(proposed)" are defaults. Make them configurable and
  use them unless the owner says otherwise.
- If a requirement looks wrong or cannot be met, stop and say so. When the
  owner agrees to a change, update `docs/SRS.md` in the same commit as the code.
- Work in milestones. Stop at the end of each one and wait for review.

## Engineering rules

- Write new code. modded-nanogpt and nanochat are references to read, not
  sources to copy. If copying a piece seems justified, ask first, because its
  licence notice must then be recorded in `THIRD_PARTY_NOTICES.md`.
- No FP8, no Flash Attention 3, no custom GPU kernels. Stock PyTorch only.
- One trainer. The benchmark, pretraining, ablations and fine-tuning all drive
  the same trainer through configs.
- Nothing a later session needs may live only on local disk. It goes through
  the storage interface.
- Every module ships with tests that run on a CPU with a tiny model and a
  small synthetic corpus kept in the repository. No test downloads a dataset.
  The whole suite stays under ten minutes.
- Do not download datasets or model weights without asking.
- No credentials in the repository or in notebook output. Logs name accounts
  by label, never by email address.
- The model is called Cassandra Enos. Do not invent other model or tier names.
- Keep `docs/TRACEABILITY.md` current: one row per requirement ID in scope,
  with its status (not started, implemented, tested) and the test that covers it.
- Each reviewed piece of work gets a document in `docs/implementations/`,
  named `YYYY-MM-DD-<slug>.md` and written from `_TEMPLATE.md`: the problem,
  what changed, how, the decisions and who made them, and how it was verified.
- Commit in small steps, with messages that name the requirement IDs covered.
- Commits are authored only as `mertefesensoy
  <mertefesensoy@users.noreply.github.com>`. Never add a co-author line, a
  generated-by line or a session link to a commit message, under any
  circumstances.
- Do not push unless the owner asks.

## How to report

An AI session has no GPU and no Colab access. Everything it runs is on a CPU
with a tiny model, and its reports must say so. At the end of each milestone,
report:

1. What was built, by requirement ID.
2. How each part was verified: the command, the platform, the model size.
3. What was not verified. At the least: anything on a T4, L4 or A100, bf16 and
   fp16 behaviour, memory on an L4, real Colab session limits, the notebooks
   themselves, and any real checkpoint store.
4. The questions that are now blocking.

Never write that a gate is passed, that the relay acceptance test is passed on
real hardware, or that performance is known. The team measures those on Colab.
The job is to make them runnable and to say exactly how to run them.

## Decisions already made

| Decision | Answer |
| --- | --- |
| Python (OI-10) | 3.12 only. Colab's runtime is 3.13, so on Colab the project brings its own: uv creates a Python 3.12 environment from `uv.lock` in `.venv` inside the checkout, and the notebooks' install cell puts its `bin` folder first on the session's PATH, so every `!enos` line stays as it is. Decided by the owner on 5 December 2026. Built the same day and tested on a CPU; not yet tried on Colab. See `docs/implementations/2026-12-05-python-312-on-colab.md` |
| Python guard | `enos` refuses to run on any Python other than 3.12, for every command, with no override. Decided by the owner on 5 December 2026. Built the same day: `pyguard.py`, checked first in `entry.py`, where the installed command starts, and again in `cli.main` |
| PyTorch (OI-10) | Pinned to 2.10.0. On Colab it is always installed into the project's own Python 3.12 environment from `uv.lock`, whatever the runtime's own version. Until 5 December 2026 a notebook installed the pin only when the runtime's version differed |
| Config format (OI-10) | TOML |
| Dependency manager | uv, with `uv.lock` |
| CI | GitHub Actions, `.github/workflows/ci.yml` |
| Package | import name `cassandra_enos`, distribution `cassandra-enos`, command `enos` |
| Copyright line | The Cassandra Enos Authors |
| Config hash (FR-MOD-08) | Covers model, tokenizer hash, dataset manifest hash, effective batch size, optimizer, schedules, total steps, precision mode and validation tokens. Not the seed, the accumulation split, intervals or descriptions. Declare every new field with `hashed(...)` or `unhashed(...)` |
| GPT-2 vocabulary | OpenAI's two files are vendored under `src/cassandra_enos/tokenizer/assets/gpt2` with their notice |
| FineWeb source and G1, G2 pass lines | Decided and registered when G1 is prepared. Until then `g1` and `g2` are provisional |
| Enos config | Provisional: depth 24 and 32,768 tokens are placeholders. Context 2,048 with micro-batch 1 since 5 December 2026, the shape the probe measured to fit an L4. It cannot train |
| Memory check (FR-MOD-09) | Refuses by default when 1.15 times the estimate exceeds the card (`train.memory_factor`, not hashed, at least 1). An explicit override is allowed and must be recorded, and so is a factor other than the default |
| Model class | Defined by shape (depth and width), not by parameter count. Depth 12 is 277.9M parameters in total, depth 16 is 458.6M |
| The benchmark (`enos bench`) | Sweeps batch sizes per GPU and reports the fastest that fits; runs with and without `torch.compile`. A member commits the record's line to `registry/benchmark_log.jsonl`. It was gate G0 until 5 December 2026, when the shape probe became G0; the command and `bench` stay as tools |
| `torch.compile` | Optional, off by default, not in the config hash. Snapshots always come from the plain model. A run-log line says whether its segment was asked to compile. A gate segment may compile only under an acceptance record whose two compiled runs passed |
| Pushing | The owner asked for each finished milestone to be pushed to `main` |
| Checkpoint store (OI-2) | A private Hugging Face repository, built behind the storage interface after the local-folder backend passes the relay tests |
| Implementation documents | One per reviewed piece of work, in `docs/implementations/`. No `memory/` folder: this file is the project's memory |
| Checksums in the store | Chained. LATEST names the checkpoint's step and the SHA-256 of its manifest; the manifest names the SHA-256 and size of each file. Get takes the checksum the caller expects. The baton, the run log and LATEST are small JSON read with a version number |
| Run-log append | Read, add the line, conditional put, retry on a lost race. The five storage operations stay five |
| Dead sessions (FR-RLY-12) | The baton holds the open segment's details. Whoever next claims or takes over writes the dead session's run-log line, ending at its last checkpoint, with the reason `session_lost` |
| Taking over (FR-RLY-08) | The baton records a session id beside the label. The holder's own new session may take over at once by the explicit command. Any other member may only when the baton is stale. Every takeover is recorded |
| Publish guard | The baton carries an epoch that rises with every claim and takeover. A takeover rewrites LATEST with the new epoch, and publishing is a conditional put on LATEST, so a session that was taken over cannot publish. The holder also re-reads the baton first |
| Retention (FR-RLY-04) | The last two verified checkpoints, plus every checkpoint named by a result record in the store that carries a pass line. Evaluation writes its result record to `runs/<run>/results/` as well as to a local file. The store layout also gains `runs/<run>/config.json` and `runs/<run>/metrics/` |
| When verification fails | If a result record cannot be read, retention deletes nothing (FR-RLY-04). If no retained checkpoint passes verification, training is refused and the run is never started again from nothing (FR-RLY-10). The owner accepted both sentences in the SRS on 2 December 2026 |
| Commit check on resume (FR-RLY-09) | Passes when the commit is the same, or when nothing under `src/`, in `uv.lock`, or in the parts of `pyproject.toml` that decide what is installed and built differs between the checkpoint's commit and the local one. Otherwise refused unless explicitly overridden; the override is written to the run log with both commits |
| PyTorch version during a run | A segment is refused when `torch.__version__` differs from the run's. An explicit override is written to the run log with both versions |
| Gate-run guard (FR-RLY-18) | `enos train` enforces it with no override. For a config that names G1 to G4, the first segment needs an acceptance record in the repository, committed by a member after the real test on Colab, for this commit or an earlier one with no later change under `src/`, in `uv.lock`, or in the parts of `pyproject.toml` that decide what is installed and built. The CPU test in CI never counts. Since 5 December 2026 it has two verdicts: a plain segment needs the relay within the range; every segment asked to train with `torch.compile` needs the compiled run and the compiled relay within it as well, and is asked before the claim |
| Acceptance tolerance (NFR-01, NFR-02) | The test measures its own spread: five uninterrupted runs, seeds 0 to 4, and the tolerance is the highest final validation loss minus the lowest. The relay and the mixed-GPU relay use seed 0. Seed 0 is also run twice uninterrupted and that difference is reported |
| Acceptance run | A new `accept` config: the depth-12 benchmark model on the synthetic corpus, with a step count set from measured numbers so one run takes about ten minutes on an L4; the `accept` step count row says how |
| Mixed-GPU relay (FR-RLY-17) | Optional since 5 December 2026: see "The mixed-GPU relay is dropped" below. If one is run it needs two card types of one precision, and no T4 |
| L4-hours (FR-EVL-06, NFR-15) | Wall-clock hours on L4 cards only. Hours on every type are reported by type, and compute units are the total across types. No conversion |
| `eval` in milestone 4 | Validation loss only, through a read-only view of the store that can write nothing but result records |
| Checkpoint folders | Named `step-<n>-e<epoch>`, so a session that was taken over can never write into the new holder's folder |
| Where milestone 4 is built | On the branch `milestone-4-relay` with one pull request, so CI gives the Linux result of each piece. The owner merges at the end of the milestone |
| Claim read-back (FR-RLY-06) | On a store without an atomic conditional write a claim or takeover is confirmed by reading the baton back after `relay.claim_confirm_seconds`, 15 by default |
| Checkpoint interval (FR-RLY-02) | 25 minutes by default, so a baton is stale after 75 |
| Burn rate (FR-RLY-12) | Required for every segment, as for the benchmark. 0 on a CPU |
| A segment's hours | From claiming the baton to releasing it, so fetching and uploading checkpoints are counted. Tokens per second stays the trainer's own figure. A lost session is counted to its last heartbeat and flagged, and its end step is the last checkpoint it published |
| Epoch in LATEST | Raised by every claim, not only by a takeover |
| Where a segment ends (FR-RLY-12, FR-RLY-15) | At its last published checkpoint, read from LATEST, for a normal and a lost line alike. A run is complete only when the checkpoint of its last step is published. The owner accepted both phrases in the SRS on 2 December 2026 |
| Run identity (FR-RLY-05) | The baton fixes the run's config hash, seed and total steps at the first claim. A claim that brings others is refused |
| A save the store refuses (FR-RLY-02) | Retried for `relay.save_retry_minutes` (5, proposed). A periodic save that still fails does not stop training; two in a row do. The baton is released with `publish_failed` |
| When the resume checks run (FR-RLY-09) | Before the claim, so a refusal changes nothing in the store, and again on the checkpoint that was loaded. That later refusal releases the baton and leaves an empty line marked `refused` |
| Time budget (FR-RLY-14) | `--hours` is required. Training stops `relay.final_save_minutes` (15) before it |
| `enos relay takeover` and `release` | Both take the baton over and free it at once, without training. `release` is for the caller's own baton; `takeover` also for another member's once stale. `enos train --takeover` takes over and trains |
| After a non-finite loss (FR-TRN-08) | The next turn is refused until the run has a newer checkpoint, unless `--resume-after-non-finite` is given, which is recorded |
| An error while training | The baton is released with the reason `error`, and the error is raised again |
| Acceptance record (FR-RLY-16 to 18) | `enos relay accept` writes it under `registry/relay_acceptance/` for a member to commit. The gate-run guard needs the relay within the range, a mixed relay within it if one was run, every run on a GPU, and no change under `src/`, in `uv.lock`, or in the parts of `pyproject.toml` that decide what is installed and built since. The record's schema is 2: it also holds a compiled run and a compiled relay, each against the plain seed 0. The runs that set and use the tolerance must be plain and the compiled runs compiled in every segment, or the comparison is refused |
| A run's gate | Recorded by its first segment. A later segment that names another gate is refused, and a gate's pass line judges only a run started for that gate, so `--set meta.gate=` cannot sidestep the gate-run guard. The owner accepted this in FR-RLY-18, and the progress-based guard in FR-TRN-08, on 2 December 2026 |
| Burn rate on a GPU | Must be greater than zero. Zero is for a CPU only |
| Which records protect a checkpoint (FR-RLY-04) | Only a result record that carries a pass line |
| Store for the real acceptance test | The Hugging Face store, after piece 5. The notebooks take any store named by `ENOS_STORE`. A one-account rehearsal on Colab's own disk comes first and does not count as the test |
| `accept` step count | 1,200, a guess: nobody has measured a GPU. A member sets it once from the rehearsal, with the notebook's `SEGMENT_STEPS`, in one commit before the test |
| What counts as a code change | Anything under `src/`, anything in `uv.lock`, and the parts of `pyproject.toml` that decide what is installed and built: dependencies, dependency groups, uv settings, build system. Linter, type-checker and test settings in that file do not count. `provenance.result_code_differs` is the one definition, used by the resume check, the gate-run guard and evaluation |
| PyTorch build tag | Only the release counts (2.10.0). The build tag (`+cu126`) does not; the full string is still written in every run-log line |
| Evaluating code (FR-EVL-06) | A result record names the commit that evaluated. Evaluation is refused when the code that affects results differs from the training commit, unless overridden, and the record then says so |
| Notebooks | `relay_turn.ipynb` for a turn and nothing else; `relay_acceptance.ipynb` for a part of the acceptance test. The first cell of each, and of `g0_probe.ipynb`, has `EXPECT_GPU` and stops the notebook before the install when Colab connected another card |
| Checkpoint repository | `cassandra-collective/enos-checkpoints`, a private model repository on Hugging Face. The organisation is on the free plan: 100 GB of private storage by the Hub's documentation |
| Token (NFR-07) | The Colab secret and the environment variable are both named `HF_TOKEN`. The client library reads it. The project's code never handles a token, and a notebook copies the secret to the environment without printing it |
| `huggingface_hub` | A normal dependency, 2.5.0 in the lock file. No test uses the network: `tests/conftest.py` forces the library offline |
| `enos relay check-store` | Tries a store in a scratch folder and reports. It is how the team measures the real repository, since no AI session can |
| Put on Hugging Face | Writes in place, then verifies against the checksum the Hub reports. An object that fails is removed |
| Reclaiming storage | Deleted objects count against the quota until the history is squashed. `enos train` squashes after it releases the baton (`relay.compact_after_turn`); `enos relay compact` does it by hand. It is a capability beside the five storage operations, not a sixth |
| One commit per checkpoint | Decided by the owner on 2 December 2026. `storage.Batched` (`put_files`, `delete_many`) is a second capability beside the five storage operations, and only the Hugging Face store has it. Publishing and retention use it where a store has it. See `docs/implementations/2026-12-02-relay-one-commit-per-checkpoint.md` |
| SRS wording from piece 5 | The owner accepted all four additions on 2 December 2026: on the Hugging Face store a conditional put is per object and fails as a store failure after five minutes; a checkpoint is one commit; NFR-06 names the quota and the squash after every turn; NFR-07 says the client library reads `HF_TOKEN` and the project's code never handles a token |
| Free T4 runtimes | The owner said on 5 December 2026 that every member's account is a free one: a T4, no compute units. The flagship is not trained on them; see the next rows. The findings are in `docs/implementations/2026-12-05-t4-only-replan.md` and the brief written for an expert, `2026-12-05-t4-findings-brief.md`, both partly superseded |
| Compute | Bought on one Colab account, which carries the flagship run; the others share the cost. Decided by the owner on 5 December 2026. Every decision of that day is in `docs/implementations/2026-12-05-paid-compute-decisions.md` |
| Purchase order | (a) One Pay As You Go pack, 100 units, ₺165.60: first check that the L4 and the A100 become selectable, and if they do not, stop and report. (b) Colab Pro+, ₺826.80 a month for 600 units, when the ablations and G2 are ready to start. (c) A second Pro+ month only if G3 is still running. Units expire after 90 days, so nothing is bought ahead of need. Google AI Ultra, Google AI Pro, and Colab Pro or plain packs for the long runs were rejected |
| What the relay is for | With one account, crash recovery between sessions, not a way to pool accounts. The relay test has to show that a resumed run matches an uninterrupted one. Nothing in the relay's code changes |
| Context length of Enos | The longest that can be held on the chosen card. The reference is 2,048, the context of the public records that define the G3 line. The final value comes from the shape probe |
| Precision of gate runs | Native bf16 on the L4 or the A100, as the gate configs declare. The fp16 path on a T4 is off the critical path: `bench` is kept as it is and fp16 training is not hardened now. Confirmed by the owner on 5 December 2026 |
| First work on a GPU | A shape probe on the L4 and once on the A100, then the relay test and G1 on the rest of the first pack. Before any unit is spent, the install and the probe's smallest cell run once on a free T4 as a smoke run, which measures nothing and is not G0. Confirmed by the owner on 5 December 2026. The probe is specified in the decision record and not built |
| The shape probe is G0 | G0 is no longer a benchmark by each member on three cards. The benchmark command and `bench` stay as tools. FR-BEN changes with the probe's code. Decided by the owner on 5 December 2026 |
| Who runs sessions | The holder of the paying account, every session. The others share the cost, the code and the review. If that account loses access, the run resumes from the store on another account once compute is bought there. C-8 and R-9 in the SRS say so |
| Context of G1 and G2 | 1,024, so they stay comparable with the public lines. Only Enos moves to the probe's context |
| Effective batch size | 32 sequences stays the baseline. The second ablation compares token batches, with the learning rate rescaled as the public records do, and its registered rule picks the batch |
| G3 pass rule | CORE above 0.2565 on one seed, labelled single-seed, with the published seed spread stated beside the result. No margin |
| Kaggle | Its free GPU quota is not used now. To be raised again only if the unit budget runs short |
| Mixed-GPU relay stays (FR-RLY-17) | Withdrawn later on 5 December 2026: see "The mixed-GPU relay is dropped" below |
| SRS wording from the store check | The owner accepted the sentence added to OI-2 on 5 December 2026: the check ran on the real repository twice, with the two upload speeds, and capacity against the quota after a squash is still to be measured |
| Trusting the Hub's conditional write | Not until `check-store` has passed on the real repository. `relay.hub_conditional_write_atomic` is false, so every claim also reads back after 15 seconds. The check passed on 5 December 2026, and the owner decided the same day to keep the setting false, to be looked at again after the acceptance test on the real store |
| A trial run on a free T4 | A trial of the software only: the account is free and shows no usage rate, so the burn rate is a placeholder and no record's line is committed. Decided by the owner on 5 December 2026 for a T4 trial of G0; it now applies to the probe's smoke run, which replaced that trial as the first run on a GPU. It waits for the Python 3.12 environment on Colab |
| `accept` checkpoint interval | 5 minutes, so the acceptance test uploads about 56 GiB and not 89 |
| Local-folder backend | Two modes: one with an atomic conditional write, one without, as a shared mounted Drive behaves, so the read-back claim of FR-RLY-06 is tested |
| Relay test in CI | A four-segment relay on a CPU in fp32 must be bit-identical to an uninterrupted run, and the five-seed comparison of the real test also runs, with the tiny model |
| Checkpoint writing | The safetensors library writes the tensors straight to files, with no serialised copy in memory (measured: 1 MiB extra for 256 MiB). Each file is then hashed by reading it back in chunks. The trainer's snapshot is the one copy of the state in host memory |
| G0 work order | The Python 3.12 environment and the guard first, as a piece with its own review, then the probe. Decided by the owner on 5 December 2026, from three options |
| The G0 task and the record's probe spec | The owner's task of 5 December 2026 is the review of the spec the engineer proposed in the decision record, and supersedes it in five places: micro-batch 1 to 32, stopping at the first that does not fit; under 1 hour on the L4 and 20 minutes on the A100, with a reduced grid there (depths 12 and 24, both contexts); a checkpoint save; `torch.compile` measured on three configurations after a grid without it; one result line per configuration, appended after each, with a rerun skipping what is recorded. G0 also gains a part A before the grid: a first-contact smoke at depth 12 on the L4 in bf16, with about 50 steps on one fixed batch and a checkpoint loaded in a fresh process. The free T4 smoke run of decision 7 still comes before any unit is spent |
| Probe vocabulary | The whole grid at 32,768, so cells differ in shape only, plus two rows at the real G1 and G2 shapes: depths 12 and 16, context 1,024, vocabulary 50,257 |
| Probe cell order | Gate shapes first: part A, the flagship rows (depth 24 at 2,048, then 1,024), the G1 and G2 rows, then depths 20, 22 and the rest. Within a row the micro-batch rises. The `torch.compile` cells and the depth-24 save run last, each in its own process |
| Probe results file | Appended locally and put to the store named by `ENOS_STORE`, under a prefix of the probe's own, after every configuration. A rerun reads it back and skips what is recorded. Needs `HF_TOKEN` in the session |
| Depth-24 save time | A publish through the real checkpoint code to a local-folder store on Colab's disk: snapshot, write, hash, size. No upload to the real store. Upload time stays an estimate from the speeds measured on 5 December 2026 |
| T4 smoke run | It also runs part A in fp16, with the smallest grid cell, all marked as a smoke run that never counts as a measurement and never causes a skip. An fp16 failure alone is recorded and does not hold the purchase |
| Trainer hooks for the probe | Two additions to the one trainer, both off by default: an injectable token stream (seeded random tokens, or one fixed batch) that survives a restore, and an optional step timer that synchronises the GPU around forward-backward and around the optimizer step. No change to the model, the optimizer or a gate config |
| G0 budget | If the run is on course to pass 8 compute units in total, stop and report. If the L4 or the A100 cannot be selected, stop; nothing else runs. The owner's task of 5 December 2026 |
| G0 wording in the SRS | The owner accepted FR-BEN-06 to 11 and the G0 rows of the SRS and the roadmap as drafted, on 5 December 2026. The benchmark of FR-BEN-01 to 05 stays as a tool |
| Part A not in order | On a paid card the probe stops before the grid. `--past-first-contact` runs the grid regardless, and is the owner's call. A smoke run records it and goes on. Decided by the owner on 5 December 2026, from three options |
| The A100's session | The grid of four shapes, then `torch.compile` on depth 24 at 2,048 and depth 12 at 1,024. No Part A, no G1 or G2 rows and no checkpoint: those are measured once, on the L4. Decided by the owner on 5 December 2026, from four options |
| The smoke run's last cell | One cell that cannot fit on any card (depth 24, context 2,048, micro-batch 32), so the out-of-memory path meets a real GPU before a unit is spent. Kept by the owner on 5 December 2026 |
| What "does not fit" means | Only PyTorch's own out-of-memory error. Any other failure of a configuration is an error, is tried again by a rerun, and is never recorded as "does not fit". The engineer's, within the rules; see the probe's implementation document for the other defaults of that kind |
| The reload check of Part A | Its status follows the loss on the same batch, forward only, bit for bit. The losses of two steps trained after the load are reported and do not decide it: a trained step on a GPU is not known to repeat bit for bit |
| The mixed-GPU relay is dropped (FR-RLY-17) | Decided by the owner on 5 December 2026, after the expert's answer and because Colab gave no A100. The acceptance test is a relay across sessions on one card type, and the gate-run guard stops requiring a second card. If a run ever moves to another card, that relay is tested then, as its own short check. This withdraws the rows "Mixed-GPU relay stays" and "Mixed-GPU relay (FR-RLY-17)" above. **Built** on the branch `unblock-relay-test`: `--mixed` stays as an optional part, and a mixed relay that was run and is outside the range still fails the record, as the owner chose from three options |
| The G4 for G0 | One clean try for an A100, given up after a minute, then the reduced probe on the "G4 GPU". The card's memory and usage rate are read and shown to the owner before anything runs, and nothing runs on a card that is not the one chosen. G0's limit of 8 units stands. Decided by the owner on 5 December 2026, from three options |
| Enos config (CFG-1) | Context 2,048 with micro-batch 1, as measured on the L4. It stays provisional and cannot train. NFR-04's wording follows in the same commit. Decided by the owner on 5 December 2026, from three options. **Applied** on the branch `unblock-relay-test` |
| Memory check (FR-MOD-09), the margin | Refuse when 1.06 times the estimate plus 1 GiB exceeds the card. Both numbers are settings with these defaults; the explicit override stays. On the L4's 49 plain cells the rule refuses all 12 that failed and none of the 37 that fitted. Decided by the owner on 5 December 2026, from three options. **Not built, and replaced the same day by the next row:** on the G4, measured later, the rule would not have refused two depth-24 cells that ran out of memory |
| Memory check (FR-MOD-09), the rule that stands | Refuse when 1.15 times the estimate exceeds the card. The factor is a setting with that default, and the explicit override stays. On the 72 plain cells measured on the L4 and the G4 any factor from 1.08 to 1.17 refuses all 14 that ran out of memory and none of the 58 that fitted; 1.15 is the cautious end, since validation beside training is unmeasured. A flat added GiB is what failed on the large card. Decided by the owner on 5 December 2026, from three options. **Built** on the branch `unblock-relay-test`, as `train.memory_factor` |
| The card for G3 | Chosen after G1 and G2, together with G3's budget. G1 and G2 run on the L4. Each session tries a G4 once and notes whether it connects, so the choice is made with its availability known. Decided by the owner on 5 December 2026, from three options |
| The next piece of work | "Unblock the relay test", one reviewed piece on a branch with a pull request: the mixed relay leaves FR-RLY-17, FR-RLY-18 and the gate-run guard; the memory rule above; the Enos config at 2,048 with micro-batch 1 and NFR-04's wording; a check in the notebooks that stops when the connected card is not the one chosen; and the compiled runs of the next row. Then the relay test on L4s on Colab, then G1's preparation. Background checkpoints and lighter validation come after G1. Decided by the owner on 5 December 2026, from three options |
| `torch.compile` for gate runs | Allowed once the relay acceptance test has shown it: the test gains one compiled run from seed 0 and one resumed compiled run, and both must fall within the range of the five uninterrupted seeds, the tolerance of 2 December 2026, with the same-seed difference reported beside it. The expert's test, compiled between two plain runs, was not taken: a run that is exactly as good passes it one time in three. Decided by the owner on 5 December 2026, from three options. **Built** on the branch `unblock-relay-test`: enforced at every compiled gate segment, with no override, as the owner chose from three options |
| SRS wording of the piece "unblock the relay test" | The owner accepted FR-MOD-09, NFR-04 and FR-RLY-16 to 18 as drafted, on 5 December 2026. FR-RLY-17 keeps its ID and is now optional, a "should" |
| The card check | In the first cell of each notebook, before the install, with `nvidia-smi`. Not in the commands. Decided by the owner on 5 December 2026, from three options |
| After the rehearsal's first try | Settle the acceptance test's design first: no paid session until the owner has decided what the test compares. The engineer drafts the options with their costs, as a brief that can also go to the expert. Decided by the owner on 6 December 2026, from three options (the others: a short session for the relay's mechanics, and a full rehearsal again). The brief is `docs/implementations/2026-12-06-acceptance-test-design-brief.md` |
| The acceptance test's pass rule | Exact checks at each hand-over, as the expert advised: the loaded state equals the saved state, the loss on a fixed batch is identical before the save and after the load, and the first steps after a resume agree with the same steps continued, within a bound the test measures. With them: tests that break a resume on purpose and show each check catches it; the state hash and the fixed-batch loss kept on in real runs; and a CPU relay long enough to wrap the data. Final losses are reported and not judged. One departure from the expert: in real runs the fixed-batch loss warns and is recorded, and does not refuse, until it has been measured across two machines. The new words of FR-RLY-16, FR-RLY-18, NFR-01 and NFR-02 are drafted for the owner's acceptance. Until the compile rule of the row after next is built, a compiled gate segment stays refused. Decided by the owner on 6 December 2026, from three options. **Not built** |
| A trial of deterministic mode | First, as a small piece of its own with its own review: one setting in the trainer, off by default, tested on a CPU; then two short L4 sessions, about 1.5 units (estimate). The first shows whether a run repeats bit for bit on one machine and after a resume; the second, on another machine, whether that holds across sessions, and it measures the fixed-batch loss across machines in normal mode. The owner is told the minute each session finishes and how to end it. Decided by the owner on 6 December 2026, from three options. **Not built** |
| `torch.compile` for gate runs, the rule that replaces the compiled runs | A comparison of the plain and the compiled loss, and of the gradients tensor by tensor, on one set of weights and one batch, at the start and at a trained checkpoint. Its bound is measured on an L4 first. It replaces the compiled run and the compiled relay in the acceptance record, and the guard stays at every compiled gate segment. G1 is not relied on as the test, which departs from the expert. This withdraws the judging rule of the row "`torch.compile` for gate runs" above. Decided by the owner on 6 December 2026, from three options. **Not built** |
| The trial's plan | A new plan of the shape probe, `enos probe --grid repeat --part 1` and `--part 2`, with a results file of its own (`probe/repeat/results.jsonl`). The model is the acceptance run's (the `accept` config) on the repository's corpus. Each task in its own process: 40 steps in deterministic mode, the same again, a resume from step 20 in a new process, a normal-mode pair that should differ; every step's exact loss and a hash of the whole training state. Session 2 repeats it on another machine and compares with session 1's lines from the store. The switch is one trainer argument, off by default; `enos train` does not change. A free T4 run comes first. Decided by the owner on 6 December 2026, from two options. **Built** on the branch `deterministic-trial`; not run on a GPU |
| The trial's checkpoint | Through the real store: one checkpoint of 2.79 GiB under the run `probe-repeat`, which session 2 fetches, then removes, and squashes the history. Decided by the owner on 6 December 2026, from two options |
| The trial's results file | With the self-ending cell on, the file does not reach the browser. The owner fetches `probe/repeat/results.jsonl` from the store's page and hands it over, and the notebook is fixed in the next piece. Decided by the owner on 6 December 2026, from two options |
| How a paid session of the trial ends | The owner is told the minute it is finished and how to end it, and the probe's own unit limit stops it early. The notebook's last cell also ends its own runtime (`runtime.unassign()`, found in a forum post only): tried on the free T4 first and relied on only if it worked there. Decided by the owner on 6 December 2026, from two options |
| The A100 that came unasked | At the start of the rehearsal's session Colab connected an A100 when an L4 was asked for. The owner chose to run G0's reduced probe on it at once, with G0's limit raised from 8 to 10 units for that session, then to end it and go on to the rehearsal on an L4. Decided by the owner on 6 December 2026. It changes no other decision: the mixed-GPU relay stays dropped and the card for G3 is still chosen after G1 and G2 |
| Reinforcement learning is in scope | Decided by the owner on 12 December 2026. It settles the difference between the roadmap, where the owner had taken it in on 2 December, and the SRS, which still excluded it. FR-FTN-14 is withdrawn and keeps its ID. The stage is specified as FR-RLS; its design was decided the same day, in the rows "RL design" below. Every decision of that day is in `docs/implementations/2026-12-12-chat-stage-plan.md` |
| The parts of the reinforcement-learning stage | Two, tool tasks first: there a rule checks the answer and no model gives the reward. Then alignment, where the judge of the constitutional method scores the answer. Decided by the owner on 12 December 2026, from three options (the others: tool tasks only; alignment only) |
| The reinforcement-learning stage and G4 | G4 stays the one release gate. Its tests run on the fine-tuned chat checkpoint and on the checkpoint after the stage. The later one is released only if it passes G4 and beats the earlier one on registered measures; otherwise the fine-tuned model is released. The engineer's wording in FR-RLS-10 makes that comparison after each of the two parts; the owner accepted it with the rest of the day's wording. Decided by the owner on 12 December 2026, from three options (the others: a new gate G5; G4 measured only after the stage) |
| Tool use | Planned as minimind has it: tools declared in the conversation, calls and results between reserved tokens, a tool loop. Decided by the owner on 12 December 2026, after a comparison with minimind. Specified as FR-TUL. **Not built** |
| Who writes the tool conversations | The open-weight generator model, as minimind did. Decided by the owner on 12 December 2026, from three options; the engineer had recommended a program. The engineer then proposed that the conversations are written in a loop with the registry, where each call is run and the tool's own result goes back to the generator before it writes on (FR-TUL-05); the owner accepted it with the rest of the day's wording |
| The tool test | Part of G4, beside the behaviour test and the chat evaluation. Decided by the owner on 12 December 2026, from two options; the engineer had recommended reporting it without holding the release. A-9 and R-12 in the SRS say what follows if a model at the G3 line cannot pass it |
| Adaptive thinking | Enos gets it: decided by the owner on 12 December 2026. After the options were explained, the owner decided three things the same day. The model decides whether to think when it is left alone, and the caller can force thinking on or off (from three options). The training text comes from programs, worked solutions and the generator, with the generator's kept only where the final answer checks (from three options). The thinking test is part of G4 (from two options; the engineer had recommended releasing with thinking off if it did not help). Specified as FR-THK. A-11 and R-17 in the SRS say what follows if thinking does not help a model at the G3 line. **Not built** |
| SRS and roadmap wording of 12 December 2026 | Drafted and committed on the branch `chat-stage-plan`, which the owner had pushed as a pull request into `main` on 12 December 2026: FR-DAT-03 and 11, FR-FTN-02, 03, 12 and 15 to 23, FR-TUL-01 to 09, FR-THK-01 to 09, FR-RLS-01 to 19, FR-REP-06, OI-12 to 20, and the roadmap's sections on the chat stage. Whatever the owner did not decide that day was a proposal until the owner accepted it: see the row "SRS wording of 12 December 2026, accepted" |
| Reserved tokens (FR-DAT-03) | 31 tokens: a beginning-of-sequence token; a start and an end token each for the system, user and assistant turns, for a tool list, a tool call and a tool result, and for a block of thinking; and 16 spare tokens with no meaning yet. Accepted by the owner on 12 December 2026. The list, with the tokens' names, is in the SRS under the FR-DAT table. It fixes which tokens exist, not how a conversation uses them |
| The order of acceptance | The reinforcement-learning stage is designed first. The rest of the wording drafted on 12 December 2026 (FR-DAT-11, FR-FTN-15 to 23, FR-TUL, FR-THK, FR-RLS and the amended rows) is accepted only after that design. Decided by the owner on 12 December 2026, when asked whether the acceptance of the tokens covered the rest; the engineer had recommended accepting the tokens only and reading the rest in the SRS |
| RL design: the update | A policy gradient with the mean reward of a prompt's answers as baseline, plus a penalty against a frozen copy of the checkpoint the stage started from, inside the one trainer. The copy gives each sampled token one number in the phase without gradients and leaves the card before the gradient pass. Decided by the owner on 12 December 2026, from three options; the engineer had recommended the form without the penalty. Asked again against PPO on a value head, the paper's algorithm, the owner kept it. The Constitutional AI paper has such a penalty too, taken from the reward and not added to the loss. The owner decided later the same day that Enos follows the paper in this: the penalty is taken from the reward, and the paper's weight of 0.001 is the starting value, a proposal (FR-RLS-16). Every decision on the stage's design is in `docs/implementations/2026-12-12-rl-stage-design-brief.md` |
| RL design: what a tool task pays | Credit in steps, all of it for being right: the calls the task needs, their arguments, the final answer, which is worth most. The number of answers per prompt is chosen after the rehearsal has measured the success rates. Decided by the owner on 12 December 2026, from two options |
| RL design: resume | A step is whole or not at all. The state and the fixed-batch loss are checked exactly at a hand-over, a step done again from stored answers stands in for the third check and is shown once on a GPU, and every step's answers and rewards are written to the store before the update. Decided by the owner on 12 December 2026, from two options; the engineer had recommended keeping them in the next checkpoint only. With a preference model this no longer saves judge calls and costs one commit a step; the owner was told and did not change it |
| RL design: the alignment reward | A preference model of the team's own, trained on the judge's comparisons of pairs of Enos's answers, as in the Constitutional AI paper. Decided by the owner on 12 December 2026, from three options; the engineer had recommended the judge's score used directly. The owner asked whether this is the accurate choice for following the paper; it is, and the brief sets out where Enos still departs from the paper. How the preference model itself is trained is open (OI-20) |
| RL design: labels for helpfulness | Hybrid: the team labels a part of the helpfulness comparisons by hand, and the judge labels the rest. Decided by the owner on 12 December 2026, in place of the owner's answer of earlier that day, which was every comparison by hand, as the paper had people do. The engineer had recommended the judge's labels with a sample by the team, which this comes close to. Where both have labelled one, the team's label counts, a proposal. How many the team labels is open (OI-15) |
| RL design: the supervised stage | The behaviour set as planned, with no rewritten answers. Decided by the owner on 12 December 2026, from two options (the other: the paper's criticism and rewriting of Enos's own answers) |
| RL design: the budget | Set only after two measurements: how fast the flagship writes on an L4, as a cell of the probe once the inference engine exists, and the success rates at the rehearsal. Decided by the owner on 12 December 2026, from two options |
| SRS wording of 12 December 2026, accepted | The owner accepted all of it as drafted on 12 December 2026, after the reinforcement-learning stage was designed: FR-DAT-11, FR-FTN-02, 03, 12 and 15 to 23, FR-TUL-01 to 09, FR-THK-01 to 09, FR-RLS-01 to 19, FR-REP-06, and the rows and open issues that follow from them. From three options (the others: to read the SRS first, which the engineer had recommended; all except the reinforcement-learning stage). Values marked "(proposed)" stay defaults, and OI-12, OI-13, OI-15 and OI-17 to OI-20 stay open |
| Two requirements changed after that acceptance | By the owner's decisions of the same day, 12 December 2026: FR-RLS-16, where the penalty is taken from the reward, and FR-RLS-18, where the labels for helpfulness are hybrid. See the rows "RL design: the update" and "RL design: labels for helpfulness" |
| Compute stays on Colab | Decided by the owner on 13 December 2026, after three more requests for an L4 gave none and after a comparison of rented cards and academic programmes at that day's prices. No other provider is used for the project's runs. The two free academic routes found that day stay open as a side option for the doctoral teammate to apply for, which changes no project work: Google Cloud research credits, and the MareNostrum 5 call, whose last listed cut-off was 20 December 2026 (the owner's answer, from three options). What was found: Colab's capacity is short on every plan, by Google's own pinned notice of 2 December 2026 ("access is not guaranteed on any tier"), and Pro and Pro+ accounts report the same downgrades; whether Pro+ raises the chance of an L4 is not known. The purchase order is unchanged |
| G1's data | The token shards of the Hugging Face dataset `kjj0/fineweb10B-gpt2` at one fixed revision: the token stream every public record behind the 3.28 line reads. The raw FineWeb sample they were made from was replaced on 31 January 2025, so tokenising it again gives other tokens. Decided by the owner on 13 December 2026, from three options. **Built**, and its pull request was merged into `main` the same day, on the owner's word; see `docs/implementations/2026-12-13-g1-data-path.md` |
| G1's validation split and pass line | The first 10,485,760 tokens of the one validation shard, the public definition; at most 3.28, registered in `registry/pass_lines/g1.toml`. The split follows from the data the owner chose; the pass line was already in the SRS |
| SRS wording of G1's data path | The owner accepted the sentences added to FR-DAT-06 as drafted, on 13 December 2026, from three options: a shard published as token ids is verified, refused under another tokenizer and stored unchanged, and a sample is decoded and encoded again before first use |
| The Colab MCP server | Not used. The owner looked at Google's `googlecolab/colab-mcp` on 13 December 2026 and chose to keep driving Colab through the browser. It could not make a card connect, and it would run code in the runtime that holds `HF_TOKEN` |
| Dataset downloads for G1's preparation | The validation shard and the first training shard, 200 MB each, to a folder beside the repository on the owner's laptop. Allowed by the owner on 13 December 2026, from three options. Nothing else was downloaded |
| G1's length | 20,000 steps of 32 sequences: 655,360,000 tokens. Decided by the owner on 13 December 2026, from three options; the engineer had recommended asking the doctoral teammate or the expert first. The owner was told that it is about 9.8 L4-hours plain or 5.3 with `torch.compile` (estimates) against the roadmap's 3 to 6, and that public records with a similar recipe used 1.6 to 3.3 billion tokens at a batch of 512. The engineer's note, written afterwards: only the plain figure applies while a compiled gate segment is refused, and it leaves out 40 validations of 10,485,760 tokens each, so a G1 run is 27 units or more |

## Where the work stands

Milestones 0 to 3 are finished and on `main`: foundation, core (config,
tokenizer, data, model, trainer, validation loss, result records) and the
benchmark that was then gate G0. `docs/TRACEABILITY.md` has the status of every requirement.
Everything was run on a CPU only. The G0 notebook has not yet been run on
Colab by anyone.

**Now: milestone 4, the relay** (FR-RLY-01 to 18, with NFR-01, 02, 05, 09,
12, 15). The owner answered the open questions on 2 December 2026; the answers
are in the table above. Where an answer changes a requirement, `docs/SRS.md`
is updated in the same commit as the code that implements it.

The milestone is built in five pieces. Stop after each one and wait for the
owner's review:

1. The storage interface, the local-folder backend and checkpoints: atomic
   write, chained checksums, retention, fallback. **Built**, on the branch
   `milestone-4-relay`; see
   `docs/implementations/2026-12-02-relay-storage-and-checkpoints.md`.
2. The baton, the run log and accounting. **Built**, on the same branch; see
   `docs/implementations/2026-12-02-relay-baton-and-run-log.md`.
3. `enos train`, `enos relay`, `enos eval`, the resume checks and the relay
   acceptance test on a CPU in CI. **Built**, on the same branch; see
   `docs/implementations/2026-12-02-relay-turn-and-commands.md`.
4. The relay notebook and the written steps for the real acceptance test on
   Colab, including the mixed-GPU relay. **Built**, on the same branch; see
   `docs/implementations/2026-12-02-relay-notebooks-and-colab-steps.md`.
   Of the notebooks, only `relay_acceptance.ipynb` has been opened on Colab,
   and only its settings, install, token and check cells have run. No
   training part of it, and nothing of `relay_turn.ipynb`, has run there.
5. The Hugging Face backend, only after the local backend passes every relay
   test. **Built**, on the same branch; see
   `docs/implementations/2026-12-02-relay-hugging-face-store.md`. The tests
   run it only against a stand-in and force the client library offline. An AI
   session has no token and must never hold one. An addition, one commit per
   checkpoint, is **built** on the same branch; see
   `docs/implementations/2026-12-02-relay-one-commit-per-checkpoint.md`.

All five pieces are built and reviewed, and the owner merged the pull request
into `main`. What is left is on Colab, on the paying account: the shape
probe, which is G0 since 5 December 2026, the rehearsal and the real
acceptance test.

**The shape probe is built, and the owner merged its pull request into
`main`** on 5 December 2026; see
`docs/implementations/2026-12-05-g0-shape-probe.md`. The run sheet is
`docs/G0_PROBE.md` and the notebook is `notebooks/g0_probe.ipynb`. It ran
on a CPU with tiny shapes only, on a Windows laptop and then on Linux in
the pull request's CI: 832 passed in 2 minutes 21 seconds
(measured once, GitHub's ubuntu-24.04 runner, Python 3.12.3, PyTorch
2.10.0+cpu, 5 December 2026). That validates the harness (fields,
resume, a simulated out-of-memory error) and no number about a GPU.

**The smoke run ran on a free T4 on 5 December 2026**, in the owner's Colab
session; an AI session set the notebook's two values and pressed run in
the app's browser, the owner answered Colab's dialogs, and the results
file came back. It is a trial of the software: by the probe's own rule
none of its lines is a measurement, and nothing below is a figure about an
L4 or an A100. Everything in this list was seen once, on a Tesla T4 in
fp16, with PyTorch 2.10.0+cu128, at commit `53fdceb`:

- The install works on Colab. The runtime's Python is 3.13.16; uv built
  the environment on a CPython 3.12.3 the runtime already has at
  `/usr/bin/python3.12`, so it fetched none. 49 packages were prepared in
  1 minute 20 seconds. The lock's PyTorch saw the GPU, and the PATH lines
  made `!enos` run from `.venv`.
- Part A was in order: the loss fell from 10.83 to 0.051 in 50 steps, the
  checkpoint of the depth-12 `bench` model was 2.79 GiB and took 62.4
  seconds to save to Colab's disk, and the loss on the same batch after a
  load in a new process was identical bit for bit. The first trained step
  after the load differed by 2.0e-6, which is why the status does not
  follow it.
- The one real cell (depth 12, context 1,024, micro-batch 1) fitted: 4.33
  GB peak allocated against the project's estimate of 4.31 GB, 9,877
  tokens per second, the optimizer 5.3% of a step.
- The cell that cannot fit ended in PyTorch's own out-of-memory error,
  was recorded as `does_not_fit`, and the session went on.
- The store took all five lines; the command ran 3.9 minutes with no
  error.
- A T4 line says `precision: bf16`, the plan's, beside
  `segment_precision: fp16`, what was computed. Read the second.
- The runtime dialog showed the L4, the A100 and a G4 as radio buttons
  that were not greyed out, before any unit was bought. Whether one
  connects is still purchase step (a)'s to show.

**G0 ran on the L4 on 5 December 2026**, after the owner bought the first
pack; an AI session drove the notebook in the app's browser and the owner
answered Colab's dialogs. The results file is in the store at
`probe/g0/results.jsonl` (61 lines: 5 from the T4, 56 from the L4) and the
owner holds a copy. It is not committed. Everything in this list is
measured, once each, on an NVIDIA L4 in bf16, PyTorch 2.10.0+cu128, commit
`53fdceb`, unless it says otherwise. **The G0 report is written, from the
L4 alone,** by the owner's choice of 5 December 2026:
`docs/implementations/2026-12-05-g0-report.md`. It has every figure with
its label, the options on the four open choices, and the list of what G0
did not measure. It waits for the owner's review.

**A brief for an expert** was written the same day, at the owner's
request, and the owner has it to send:
`docs/implementations/2026-12-05-g0-findings-brief.md`. It gives the
findings so far and thirteen questions, the A100 first.

**The expert answered the same day.** The answer, and what an AI session
could check of it, are in
`docs/implementations/2026-12-05-expert-answer-after-g0.md`. In short: the
A100 shortage is Colab-wide, so stop depending on it and drop the
mixed-GPU relay as a requirement; one sequence per pass at context 2,048
is sound; use `torch.compile` after a check; move checkpoints to the
background and lighten validation; probe the "G4 GPU". The record adds
four cautions of the engineer's. None of it is a decision until the owner
makes it, and each decision is entered in the table above.

**The reduced probe ran on the "G4 GPU" on 5 December 2026**, by the
owner's decision; see
`docs/implementations/2026-12-05-g0-g4-session.md`. Measured once each, on
an NVIDIA RTX PRO 6000 Blackwell Server Edition in bf16, PyTorch
2.10.0+cu128, commit `b35d589`:

- The card has 94.97 GiB by PyTorch, native bf16, and costs about 12.35
  units an hour by Colab's panel. One clean request took about seven
  minutes to connect it.
- The flagship at context 2,048 holds micro-batch 8 and runs at 30,260
  tokens a second plain and 46,850 with `torch.compile`: 6.2 and 7.5 times
  the L4. Speed is flat from micro-batch 2.
- Per compute unit it is 1.38 times the L4 plain and 1.67 times compiled
  (estimates). G3 from the decision record's token budget is 58 to 80
  hours and 720 to 993 units plain, 38 to 52 hours and 465 to 641 units
  compiled (estimates), before validation and checkpoints.
- The memory estimate gave two more false "fits", and **the rule the
  owner adopted the same day (1.06 times the estimate plus 1 GiB) would
  not have refused them.** The shortfall grows with the micro-batch. The
  rule goes back to the owner before it is built.
- No A100 in three more requests. Colab waits about five minutes,
  connects an L4, says so in a notice, and rewrites the notebook's
  runtime type to L4.
- The store's results file has 87 lines. G0 has spent about 6.05 of its 8
  units, about 2.7 of them on L4 sessions that ran nothing. The balance
  was 93.8 units when last read.
- Not measured on the G4: a first contact, a checkpoint, the G1 and G2
  shapes, and whether a G4 can be had for a long run.

- Purchase step (a) answered its question: with 100 units and no
  subscription the L4 connects. Colab shows its usage rate as about 2.73
  units an hour, not the 1.7 to 1.94 of the third-party figures. The
  runtime has 53 GB of host memory, 12 CPUs and 112.6 GB of disk.
- The session: 55 tasks, no error, 33.7 minutes in the command, install 30
  seconds. By Colab's balance it cost 1.80 units (99.85 to 98.05); the
  probe's own count was 1.53.
- Part A in order: loss 10.81 to 0.082, checkpoint 2.79 GiB saved in 37.7
  seconds, reload identical bit for bit, the step after it off by 6.5e-5.
- Largest micro-batch that fits, with tokens per second at it. Depth 24:
  1 at context 2,048 (17.93 GiB, 4,847), 2 at 1,024 (4,680). Depth 22: 2
  and 4 (6,000 and 5,830). Depth 20: 2 and 4 (7,907 and 7,677). Depth 16:
  4 and 8 (12,863 and 12,814). Depth 12: 8 and 16 (22,047 and 21,991).
  The G1 shape: 8 (13.23 GiB, 18,619). The G2 shape: 8 (19.12 GiB,
  11,161).
- The memory estimate against the measured peak, over the 37 plain cells
  that fit: from 5.2% below to 0.9% above. It is low for the deep shapes.
- The optimizer's share of a step: 3% to 11%, highest at depth 24 and
  context 1,024.
- `torch.compile`: 1.85 times the plain speed on the G1 shape (34,518
  tokens per second), 1.67 on the G2 shape (18,688), 1.28 on depth 24 at
  2,048 (6,216), each with a lower peak; the first step took 43 to 76
  seconds.
- The depth-24 checkpoint: 8.46 GB (7.88 GiB), written to Colab's disk in
  106.6 seconds. No upload.

**The A100 session did not run on those tries; it ran later that night,
see below.** The dialog lets the A100 be chosen, but
Colab did not give one on 5 December 2026: the first try stayed on
"Allocating runtime" for about eight minutes, and the second, after a
reload, connected after about five minutes to an L4 (22.5 GB) although the
A100 was the saved type. That L4 was ended without running anything. The
balance is 97.9 units, so 1.95 are gone since the first reading of 99.85.
Two things to know for the next session on Colab:

- Changing the runtime type did not end the L4 session. It went on
  charging until it was ended by hand under *Runtime → Manage sessions*.
  Look there after every session.
- Before *Run all*, read the GPU's memory in the Resources panel. The card
  Colab connects is not always the one that was chosen.

**The reduced probe ran on an A100 at 21:21 UTC on 5 December 2026**,
which was 6 December where the owner is, by the owner's decision; see
`docs/implementations/2026-12-06-g0-a100-session.md`. Measured once each,
on an NVIDIA A100-SXM4-40GB in bf16, PyTorch 2.10.0+cu128, commit
`e5ed1e1`:

- Nobody asked for it. A request for a G4 gave nothing in eight minutes;
  the type was changed to L4 with that request pending, and Colab
  connected an A100 and said so in a notice. The requests for an A100
  had given none, so nothing shows that one comes when asked for.
- The card has 39.49 GiB by PyTorch and costs about 9.59 units an hour
  by Colab's panel, not the 5.3 to 7 of the third-party figures.
- 23 tasks, no error, 10.5 minutes in the command. The flagship at
  context 2,048 holds micro-batch 4 and runs at 20,866 tokens a second
  plain and 31,391 with `torch.compile`: 4.3 and about 5 times the L4.
- Per compute unit it is 1.23 times the L4 plain and 1.44 times compiled,
  and behind the G4 on every shape (estimates). At micro-batch 1 it gives
  the same tokens per unit as the L4. G3 from the decision record's
  token budget is 85 to 117 hours and 811 to 1,118 units plain, 56 to 78
  hours and 539 to 743 units compiled (estimates).
- The memory rule of 1.15 is right for all 21 plain cells, and over the
  93 plain cells of the three cards the factors that are right for every
  cell are still 1.08 to 1.17.
- The card check of the notebooks ran on Colab for the first time and
  named the card.
- The store's results file has 111 lines. G0 has spent about 8.86 units
  against the limit the owner raised to 10. The balance was 90.99 units
  after the session.
- Not measured on the A100: a first contact, a checkpoint, the G1 and G2
  shapes, and whether an A100 can be had when asked for.

**What the L4 session changes, for whoever plans next.** All four are in
the report, and none is acted on:

- The L4's rate is 2.73 units an hour, so A-1, C-2, the roadmap's unit
  budget and the purchase order's arithmetic are stale. At 2.73 the
  roadmap's 265 to 500 L4-hours are 723 to 1,365 units (estimate), and
  the first pack holds 37 L4-hours, not 52 to 59.
- G3 on an L4, from the decision record's token budget and the measured
  speed, is 364 to 502 hours plain or 284 to 391 with `torch.compile`
  (estimates), against a plan of 180 to 350.
- The memory estimate is about 4% low for deep shapes and said "fits" for
  two depth-24 configurations that ran out of memory. One is
  `configs/enos.toml` as it stands: context 1,024 with micro-batch 4.
  Neither the config nor the check of FR-MOD-09 was changed.
- An A100 is needed before any gate run, not only for G0: FR-RLY-17 and
  the gate-run guard require a relay across an L4 and an A100.

**The store check ran on the real repository on 5 December 2026**, in the
owner's Colab session with the owner's token; an AI session pressed run in
the owner's browser and read the output. Every line passed. It is a store
check, not a gate and not the acceptance test. See
`docs/implementations/2026-12-05-store-check-on-colab.md`. What that first
run on Colab showed:

- A fresh Colab runtime is Python 3.13.16 with PyTorch 2.14.1+cu130. The
  install script replaces PyTorch with the pin in about two minutes. It does
  not refuse Python 3.13, because uv ignores an upper bound on the Python
  version. So the project ran on a Python that no test covers.
- The owner's Colab account offers only a T4. L4 and A100 are premium. The
  `accept` config refuses a T4, because it is bf16 only.
- The account is not subscribed and has zero compute units. Colab shows no
  usage rate for it, and says the runtime may last up to 3 hours 10
  minutes.
- Colab's runtime dialog offers older runtime versions (2026.01, 2026.04,
  2026.07, 2026.10). Which Python each has was not looked up.
- Two samples of one 256 MB file: upload 53.2 and 50.4 MB per second,
  download 29.6 and 80.3.
- The check ran a second time with `--compact`, on the owner's word. The
  owner's token may squash. The repository held none of the project's
  objects, so that a squash keeps a checkpoint is still unshown. The store
  held 0.60 GiB of deleted check files before the squash and the same
  straight after; Hugging Face says the figure can take 36 hours to fall.
- `relay.hub_conditional_write_atomic` is still false, by the owner's
  decision.
- Never use Colab's "Save in GitHub": it commits to `main`. One such commit,
  `045ba79`, is there already and changed only the notebook's layout.
- A Colab secret cannot be renamed. It must be created as `HF_TOKEN`.

**What T4s only would mean** was worked out on 5 December 2026, as
estimates; see `docs/implementations/2026-12-05-t4-only-replan.md`. In
short: a T4 reports 15.64 GB and has no native bf16 (both seen on Colab).
By the project's memory arithmetic G1 and G2 fit a T4 and the flagship at
depth 24 does not, even at one sequence. The roadmap's 215 to 410 L4-hours
become 400 to 1,148 T4-hours by published ratios. Free runtimes have no
stated allowance, so the calendar cannot be computed. By reading the code,
Muon's orthogonalisation would run in fp16 on a T4, on unscaled
gradients. Nothing in `docs/ROADMAP.md`, `docs/SRS.md` or the configs was
changed.

**The owner then decided, the same day, to buy compute on one account.**
The decisions are in the table above and in
`docs/implementations/2026-12-05-paid-compute-decisions.md`, which also
holds the findings that came with them, the budget (265 to 500 L4-hours
and 450 to 970 compute units, both estimates), the list of every place
in the roadmap, the SRS and the configs that is now stale, and the spec
of the shape probe. The stale places are in three classes. **Class A,
wording only, is applied** to `docs/ROADMAP.md` and `docs/SRS.md` with
the owner's approval. **Of class B, the G0 rows and FR-BEN are applied** (SRS-10 and SRS-11),
with the probe's code and the owner's approval. **The rest of classes B
and C is not:** NFR-04 still names the L4's 22.5 GB, and
`configs/enos.toml` still has a context of 1,024. Each changes with the
probe's result, and none without the owner's approval. `docs/RELAY_TURN.md`, `docs/RELAY_ACCEPTANCE.md`,
`docs/G0_BENCHMARK.md` and the notebooks still speak of members and
accounts. Every gate config except `bench` still refuses a T4, which is
now intended.

The order of work, set by the owner's answers of 5 December 2026: the
Python 3.12 environment and the guard, **built, reviewed and merged**; the
probe with its run sheet, **built, reviewed and merged**; the smoke run
on a free T4, **done**; purchase step (a), **done**, and the check
that the L4 and the A100 are selectable; G0 on the L4, then the reduced
grid on the A100; the G0 report; the relay acceptance test and G1.

**The piece "unblock the relay test" is built, and the owner merged its
pull request into `main`** on 5 December 2026; see
`docs/implementations/2026-12-05-unblock-the-relay-test.md`. It is the
owner's decisions of 5 December 2026 after the expert's answer: the
memory check's factor of 1.15, the Enos config at context 2,048, the
mixed-GPU relay dropped as a condition, compiled runs judged by the
acceptance test and guarded at every compiled gate segment, and a card
check in the notebooks. It ran on a CPU only: on a Windows laptop, and on
Linux in the pull request's CI, where 863 passed and none skipped in
1 minute 56 seconds (measured once, GitHub's ubuntu-24.04 runner, Python
3.12.3, PyTorch 2.10.0+cpu, 5 December 2026). The two tests that
really compile a model ran there for the first time. Nothing of the piece
has run on a GPU. Next, on Colab, by the owner: the rehearsal and then the
relay acceptance test, on L4s, by `docs/RELAY_ACCEPTANCE.md`; then G1's
preparation.

**The rehearsal's first try ran on 6 December 2026 and was not finished;
the real test must not start until the owner has decided what it
compares.** See
`docs/implementations/2026-12-06-relay-rehearsal-first-try.md`. Measured
once each, on an NVIDIA L4 in bf16, PyTorch 2.10.0+cu128, commit
`e5ed1e1`, 21:45 to 23:08 UTC on 5 December 2026:

- The seven uninterrupted runs completed. The session was then lost
  with Colab's disk, so the relay, the stop button, the compiled relay
  and the comparison did not run, and no record exists.
- **The same seed twice differed by more than the five seeds do.** Final
  validation loss, as the trainer printed it: seeds 0 to 4 from 5.2012
  to 5.2565, so a tolerance of 0.0553; seed 0 again 5.1300, which is
  0.1265 from seed 0; seed 0 compiled 5.1116, which is 0.1449 from it.
  The run sheet says to stop there: the comparison cannot tell a broken
  relay from noise. At steps 300, 600 and 900 the repeat was within
  0.03 of seed 0.
- The validation loss rises through the whole run, 2.8 to 5.2, while the
  training loss falls to 0.0015: the model learns the corpus by heart,
  and the test compares what is left.
- A plain run: about 16,060 tokens a second between checkpoints, 13,580
  over the segment, 12.18 GiB peak allocated, a little over twelve
  minutes, three checkpoints and not two. With `torch.compile`: it
  compiled, 25,550 tokens a second, 7.75 GiB, 0.14 hours.
- A checkpoint to Colab's disk costs about 37 seconds (estimate).
- With three checkpoints a plain run, the real test would upload about
  78 GiB, not the 63 of the run sheet (estimate). The run sheet and
  `configs/accept.toml` were not changed.
- The session cost 6.68 units, about 2.8 of them for an hour of an idle
  L4 after the AI session stopped. The balance was 84.31 when last read.
- Not done on a GPU: any resumed run, the stop button, `enos eval`,
  `enos relay accept`.

**A brief on the test's design is written and waits for the owner:**
`docs/implementations/2026-12-06-acceptance-test-design-brief.md`. It
gives the findings, how often the present rule fails honest runs (about
three tests in ten, by simulation, if same-seed noise is like seed
noise), four options with their costs, and questions for an expert. The
options: run again as it is; judge the final loss by an interval from
same-seed runs; exact checks at each hand-over; PyTorch's deterministic
mode and bit-identity on the GPU. It decides nothing. The owner chose on
6 December 2026 to send it to the expert first.

**The expert answered the same day.** The answer, and what an AI session
could check of it, are in
`docs/implementations/2026-12-06-expert-answer-on-the-acceptance-test.md`.
In short: try deterministic mode in one short session first; then make
exact checks at each hand-over the pass rule, prove by broken resumes that
the checks can fail, keep the state hash and the fixed-batch loss on in
real runs, and make the CPU relay long enough to wrap the data; report the
final loss and do not judge by it; admit `torch.compile` by comparing loss
and gradients on one set of weights, with G1 as the real test; shrink the
acceptance run. The record adds five cautions of the engineer's.

**The owner decided the same day,** and the three decisions are in the
table above: exact checks at each hand-over as the pass rule; a trial of
deterministic mode first, in two short L4 sessions; and a comparison of
loss and gradients as the rule for `torch.compile`. The order of work:
the trial, as a small piece on the branch `deterministic-trial`; then the
pass rule, with the new words of the SRS. The acceptance run's data and
length are settled in that second piece's plan. Until the second piece is
built and accepted, `docs/RELAY_ACCEPTANCE.md` describes a test that is
not to be run.

**The trial of deterministic mode is built, and the owner merged its pull
request into `main`** on 6 December 2026; see
`docs/implementations/2026-12-06-deterministic-mode-trial.md`. The run
sheet is `docs/REPEAT_TRIAL.md` and the notebook is
`notebooks/repeat_trial.ipynb`. It ran on a CPU with the tiny model only,
where every run repeats whatever the mode: that validates the trial's
code and its comparisons, and says nothing about a GPU. That was on a
Windows laptop, and on Linux in the pull request's CI: 899 passed and
none skipped in 2 minutes 11 seconds (measured once, GitHub's
ubuntu-24.04 runner, Python 3.12.3, 6 December 2026). Next, on Colab,
by the owner: both parts as a smoke run on a T4, then part 1 and
part 2 on two L4 runtimes, about 1.3 units in all (estimate). The run
sheet says, before anything runs, what each outcome leads to.

**The trial's smoke run ran on 6 December 2026,** both parts, on two T4
runtimes, with no error; see
`docs/implementations/2026-12-06-deterministic-trial-smoke-run.md`. A
smoke run measures nothing: it was ten steps in fp16 at micro-batch 4.
Seen once each, PyTorch 2.10.0+cu128, commit `a3216fd`:

- PyTorch refused no operation in deterministic mode. The listing run
  named one thing that is nondeterministic in normal mode: the backward
  pass of memory-efficient attention.
- In deterministic mode everything was identical bit for bit: twice on
  one T4, after a resume in a new process, from the seed on a second T4
  (another card by the driver's id), and resumed there from the first
  one's checkpoint. Two normal-mode runs of one seed differed within ten
  steps, as they should.
- The forward loss of a loaded checkpoint was identical on the two
  machines in normal mode too.
- The checkpoint crossed the real store (136 seconds up, 143 down) and
  was removed and squashed (five objects; from the results file, which
  the owner fetched from the store's page). Straight after the squash
  the store still counted the deleted checkpoint, 2,995,338,260 bytes.
  The 0.60 GiB that the store check left on 5 December 2026 was no
  longer in that figure: what a squash frees does leave the count,
  within a day.
- **A T4 is not free on an account with a balance:** about 1.32 units an
  hour. The smoke run cost 0.50 units; the balance was 83.81 after it.
- `runtime.unassign()` works: the notebook's last cell ended the runtime
  both times. But the results file does not reach the browser then, and
  a cell that fails earlier leaves the runtime connected: it happened
  once, when Colab's question about the `HF_TOKEN` secret timed out.
- Not shown: anything in bf16 or on an L4. That is the two L4 sessions,
  which have not run.

**The L4 sessions of the trial could not start on 6 December 2026.**
From 10:41 to 12:43 UTC eight requests went to Colab: seven for an L4
and one for an A100, which the owner suggested in the hope that it would
fall back to an L4. Every one that was seen ended in a T4, after six to
thirteen minutes, with Colab's notice that the selected type was not
available; one was lost sight of, and a CPU-only runtime was found in
its place. Each was deleted at once; together they cost about 0.07 units.
The owner judged it a busy hour across Colab and chose to try again
later. The rows are in `registry/card_availability.md`. The balance was
83.74 units, and the trial's results file holds the smoke run only.

**They could not start on 13 December 2026 either.** Three requests for
an L4 went out from 11:47 to 12:02 UTC, two from the app's browser pane
and one from the owner's Chrome. None gave an L4. Two ended in a T4, the
second with Colab's notice that the selected type was not available, and
each was deleted within minutes; one was not seen to land, because the
pane was closed while it allocated, and *Manage sessions* showed nothing
from it afterwards. Nothing ran. Seen once each that day:

- **The notebook file names no card.** Its metadata says only
  `"accelerator": "GPU"`, and a freshly loaded notebook showed the T4 as
  its runtime type. A reload emptied the settings cell. Whether a reload
  also drops the chosen card is not known: after the reload of 11:49 UTC
  a T4 connected, and the dialog still showed the L4 afterwards. Check
  the card and the settings cell after every load, and do not reload
  while a request allocates.
- The settings cell is filled fastest with *Edit → Find and replace*,
  one value at a time; the cell's editor closes quotes by itself.
- The Resources panel showed 82.2 units at 11:50 UTC. The last reading
  on record was 83.74 on 6 December; nothing on record accounts for the
  difference of about 1.5.
- Every miss on record was asked between 10:41 and 12:43 UTC, on 6 and
  13 December. The two L4s that connected were asked at 16:55 and
  21:40 UTC on 5 December. That is few samples and no rule.

A dated snapshot of where everything stood that day is
`docs/status/2026-12-13-status.md`.

**After the results file comes back**, three things are owed, and none can
be written before: the G0 report (measured memory against the estimate at
every point, the largest micro-batch for each depth, context and card,
tokens per second and per unit on both cards, the optimizer's share of a
step by depth, and projected hours and units for G1, G2 and G3 with the
token budget shown as an estimate); options, not decisions, on the context
of Enos, the card for G3, the micro-batch of each gate and the effective
batch of 32; and the list of what G0 did not measure. Every number carries
its label (measured, estimate, plan, third party) and, when measured, the
card, the PyTorch version and the date.

**The chat stage's plan was widened on 12 December 2026**, after the owner
asked for a comparison with minimind. No code changed. The SRS gained tool
use (FR-TUL), thinking (FR-THK), a reinforcement-learning stage (FR-RLS) and
nine requirements on fine-tuning (FR-FTN-15 to 23). The owner's decisions
are in the table above, and the record is
`docs/implementations/2026-12-12-chat-stage-plan.md`. None of it is built
or designed in detail, and none of it comes before G3. **One thing does
come before pretraining:** the Enos tokenizer has to reserve every token
these stages need (FR-DAT-03). The owner accepted that list the same day:
31 tokens, 16 of them spare. It is committed on the branch
`chat-stage-plan`, pushed as a pull request into `main` for the owner to
merge.

**The design of the reinforcement-learning stage was decided on
12 December 2026**, from a brief of options and their costs:
`docs/implementations/2026-12-12-rl-stage-design-brief.md`. The decisions
are in the table above, and FR-RLS-01 to 19 state them. It was work on
paper and displaced nothing on the path to G1: the trial's L4 sessions,
the acceptance test and G1's preparation stay where they were. The owner
then accepted that day's wording as drafted. None of it is built, and none
of it comes before G3 except the reserved tokens, which the Enos tokenizer
needs when it is first trained. Still to ask the owner, when each starts
to block: the open issues OI-12, OI-13, OI-15 and OI-17 to OI-20.

Notes for whoever builds the chat stage, from that brief:

- Two changes are owed before any of it, and chat fine-tuning needs them
  as much as the reinforcement-learning stage does: a batch that carries a
  weight for each token, and a run that starts from another run's
  checkpoint. Today the loss is the mean cross-entropy over all tokens, and
  a restore refuses another run's checkpoint.
- No inference engine exists. The model has no generate method and no
  key-value cache, and the speed of a forward pass alone was never
  measured.
- Muon scales each update to a fixed size, whatever the gradient's. A step
  with no signal would still move the weights by momentum, so such a step
  makes no update (FR-RLS-16), and the learning rate is what bounds how far
  the model moves.
- Changes under `src/` for the chat stage void the relay's acceptance
  record, like any others. They can land freely before the real acceptance
  test; after it the test is owed again before the next gate run.

**G1's data path is built, and its pull request was merged into `main`**
on 13 December 2026, by the owner's decisions of that day; see
`docs/implementations/2026-12-13-g1-data-path.md`. A manifest may now hold
shards that are already token ids; the FineWeb manifest names all 104
public shards with their checksums; `configs/g1.toml` reads it; and G1's
pass line is registered. It ran on a CPU only: on a Windows laptop, and
on Linux in the pull request's CI, where 916 passed and none skipped in
2 minutes 44 seconds (measured once, GitHub's ubuntu-24.04 runner,
13 December 2026). Two real shards were fetched
to the owner's laptop and matched their checksums, and every whole document
in them re-encodes to the same ids with our GPT-2 tokenizer. No loss has
been computed on FineWeb, and nothing of it has run on Colab. **The g1
config is still provisional:** its optimizer and schedule values are the
schema's defaults and wait for the owner, as does how often G1 validates.
The owner accepted the wording added to FR-DAT-06.

Still to ask the owner, when it starts to block:

- Whether G0 is closed, now that the L4, the G4 and the A100 have each
  been measured.
- After the piece "unblock the relay test": the card for G3, after G1 and
  G2, from `registry/card_availability.md` and G3's budget; when
  background checkpoints and lighter validation are built (after G1, by
  the owner's answer); the budget and the purchase order at 2.73 units an
  hour; and G1's preparation: the FineWeb source, its validation split
  and the pass line's registration. The questions of the two lists below
  about the A100, the mixed relay, the memory check, the Enos config and
  `torch.compile` are answered in the table above.
- From the G0 report of 5 December 2026, in the order they block:
  whether an A100 can be had at all, since the mixed-GPU relay of
  FR-RLY-17 stands before G1; whether to try the A100 again for G0 or to
  close G0 without it; the budget and the purchase order at 2.73 units an
  hour; the Enos config's context and micro-batch (CFG-1, NFR-04), and
  whether the memory check gets a margin; whether gate runs use
  `torch.compile`; and G3's hours against its plan.
- From the decisions of 5 December 2026: L4 or A100 for G3, from the
  probe's tokens per unit; and whether the store can hold two flagship
  checkpoints of 8.46 GB each.
- The edits in classes B and C of the stale list, each when its code or
  the probe's result is ready.
- The derivations of two figures the owner gave: G3 at 180 to 350
  L4-hours, and Muon's orthogonalisation at about 20% of the arithmetic
  at depth 24.

- Until the Python 3.12 environment and the guard have been tried on
  Colab, no training run starts there. Both are built and merged; see
  `docs/implementations/2026-12-05-python-312-on-colab.md`.
  The free T4 smoke run of 5 December 2026 was that trial, and it passed:
  see the smoke run's paragraph above. The guard's refusal on another
  Python was not exercised there.
- Whether a balance of compute units makes an L4 selectable. Google's
  pricing page and the runtime dialog disagree. Purchase step (a) is the
  test. The `accept` config and the acceptance test are written for L4
  and A100 in bf16.
- What the repository holds from 7 December 2026 on, when the 36 hours are
  over: whether the 0.60 GiB was freed. It decides whether the 100 GB quota
  follows a squash. **Seen on 6 December 2026, once:** the store's own
  count no longer held it; see the trial's smoke run above. Nobody has
  looked at the organisation's storage page.
- `relay.hub_conditional_write_atomic`, again, after the acceptance test on
  the real store.
- Whether the Hub's unpublished limit on commits is met. A turn makes five
  commits per checkpoint, about 60 an hour in the acceptance test. The check
  made about twenty in 40 seconds and met none.
- Two changes to `relay_acceptance.ipynb`: its check part should not need an
  account label and a burn rate, and the upload progress bars bury the
  report.
- The trial's two L4 sessions: when to try again for an L4, and what to do
  if none can be had for days (another card type for the trial changes
  it, and is the owner's). Whether Colab Pro+ raises the chance of an L4
  is not known; the purchase order buys it when the ablations and G2
  start.
- After the decisions of 6 December 2026 on the acceptance test: the
  design of the trial piece; then the new words of NFR-01, NFR-02 and
  FR-RLY-16 to 18; the acceptance run's data and length (the
  repository's corpus, a larger one written by the corpus tool, or a
  generated stream), with the step count and checkpoint interval of
  `accept`; and the bound of the compile comparison, once measured.
  Still not seen: whether the stop button stops a segment cleanly.

Notes for whoever builds it:

- A dataset is text, which the pipeline tokenises, or token ids that
  somebody published (`format = "token-bin"`). After the local cache the
  two are the same kind of file: add nothing downstream that asks which.
  A manifest of token ids names its vocabulary, and that is part of its
  hash; a text manifest's hash must stay as it is, or every config hash
  moves.
- `data/fineweb10b-gpt2/manifest.toml` is written by
  `tools/make_fineweb_manifest.py` from the host's listing. Do not edit it
  by hand: a test renders it again and compares. It lists all 104 shards;
  a run fetches only those its cursor reaches.
- A pass line's file must not change once its gate has run. It is
  registered by the commit that last touched it.
- The secret scan reads commits, not the working tree. `scripts/check.sh`
  before a commit says nothing about what is about to be committed: run
  `scripts/secret_scan.sh --staged` first, or the check again afterwards.
  CI scans every branch on the remote, so a finding on one branch fails
  every open pull request, and it stays until the commit that holds it is
  rewritten. The scanner's general rule fires on "token" or "key"
  followed, a few words on, by a separator and a name in backticks: on
  13 December 2026 it took a dataset's name for a key, in a commit that
  had passed the check while still uncommitted.

- PyTorch's deterministic switch belongs to the whole process. Only the
  trial's child processes turn it on, through `Trainer(deterministic=True)`.
  A test that turns it on must turn it off again:
  `tests/test_probe_repeat.py` has a fixture that fails any test that
  leaves it on.
- The keys of the trial's tasks hold the part (`repeat/p1/...`), so the
  second session is never skipped for the first one's lines. Its
  comparisons are made by the harness from the results file, which needs
  no PyTorch. Do not move them into a child.
- A child process opens a store with `relay.stores.open_named_store`,
  never through the command.
- A training state's digest covers the code's commit, so the trial's two
  sessions must run one commit: the notebook takes a full hash, and part 2
  refuses another commit than part 1's. In part 1 the normal-mode pair runs
  before the resumed run, so that its state can be the checkpoint when
  PyTorch refuses the deterministic run. Keep that order.
- A folder's listing on the Hugging Face store is recursive. A delete whose
  keys lie in a folder and in one under it once named a file twice; found by
  the trial's test against the stand-in on 6 December 2026, and fixed in
  `HubStorage._present`.
- A paid Colab session is not started unless its end does not depend on
  the AI session: tell the owner when it will be done and how to end it,
  or let the notebook end its own runtime after the last cell. On
  6 December 2026 an L4 idled for about an hour after the AI session
  stopped, and the rehearsal's store went with it.
- The probe's parent (`probe/harness.py`) must never import PyTorch or
  touch the GPU, and `enos probe` must never initialise CUDA: each configuration is measured by a child that meets an
  empty card. `probe/plan.py` imports no PyTorch either. A change to the
  grid, its order or a session's contents is a change to `build_plan` and
  to nothing else.
- A line of the probe's results file is written to local disk before the
  store is asked, and a session id holds random characters. Both came from
  failures: do not undo either.
- A run-log line's `compiled` is what the session asked for, and it travels
  in the baton's open segment so that a lost session's line has it. The
  acceptance comparison trusts it: do not set it from a compile that
  succeeded, and do not let a path start a segment without passing it on.
- The acceptance guard is called twice in `run_turn`, both before the claim:
  at a run's first segment, and at every segment asked to compile. A new
  way to start a segment must keep both.
- Notebook scripts with a backslash in them must be written with the Write
  tool, not through a shell heredoc: on this Windows shell a heredoc turns
  a doubled backslash-n into a real newline. It broke two edits on
  5 December 2026. `relay_acceptance.ipynb` is laid out with an indent of
  2 and no final newline, since Colab's own save; the other notebooks with
  1 and a newline. Keep each as it is.
- `run_turn` in `relay/turn.py` is the whole turn, and `enos train` only
  parses arguments for it. A notebook should call the command, not rebuild
  the steps.
- On a laptop a long check can appear to hang when the machine sleeps. The
  clock jumps and the tests go on afterwards. It happened twice on
  2 December 2026.

- The trainer hands a `Snapshot` to a checkpoint hook and restores from one.
  `relay/checkpoint.py` publishes a snapshot to the store and loads one back,
  with fallback. The hook that joins the two, under the baton, is piece 3.
- Run-log lines reach the log only through the baton: `release` puts the
  finished line into the baton and `settle` writes it. Do not append to the
  run log from a holder. After a fallback, pass the rejected checksums as
  `drop` to the next publish and call `amend_segment` with the real start
  step; piece 3 must test both.
- The order for every checkpoint is `require_holder`, then
  `publish_checkpoint`, then `heartbeat`. A segment ends, for the run log and
  for completion, at its last published checkpoint, so `release` takes no
  step from the trainer. If a claim fails after the baton was written, the
  retry must be a takeover.
- `prepare_run` reports when the uncommitted-code or memory override was
  used. FR-TRN-06 and FR-MOD-09 require both to be written to the run log.
- `tests/test_checkpoint.py` runs every test against both stores, because
  they take different paths in `relay/checkpoint.py`: a folder stores a
  checkpoint's objects one at a time, the Hugging Face store in one commit.
  A new checkpoint test should use the `storage` fixture and nothing that
  only one of the two has.
- Time, the device and storage are injected everywhere, so heartbeat ages,
  time budgets and crashes can be tested on a CPU without sleeping.
- Account labels go through `accounts.validate_account_label`.

## Commands

```bash
uv sync --frozen        # install the locked environment (CPU build of PyTorch)
scripts/check.sh        # everything CI runs: lock, format, lint, types, secret scan, tests
uv run pytest           # the CPU tests only
uv run ruff format .    # apply the formatter
```

On Windows, run `scripts/check.sh` from Git Bash, not from PowerShell, where
`bash` can be the WSL launcher. `uv run pytest` works from either. The
`torch.compile` test is skipped on Windows unless the Microsoft C++ compiler
(`cl`) is on PATH, which needs a shell where Visual Studio's `vcvars64.bat`
has been called. `.gitattributes` keeps every checkout on Unix line endings.

PyTorch is installed through one of two dependency groups that cannot be
combined: `cpu` (the default, for tests and CI) and `cuda` (for Colab). To
change the pin, edit both groups in `pyproject.toml`, run `uv lock`, and update
`docs/SRS.md` and the notebooks in the same commit.

## Layout

```
docs/                 ROADMAP, SRS, diagrams, TRACEABILITY, G0_PROBE, G0_BENCHMARK, RELAY_TURN,
                      RELAY_ACCEPTANCE, CHECKPOINT_STORE, REPEAT_TRIAL
docs/implementations/ one document per reviewed piece of work, and its template
docs/status/          dated snapshots of where the work stood, one file a day
configs/              named configs: tiny (tests), bench (the benchmark), accept (the relay
                      acceptance test), g1, g2, enos (provisional)
notebooks/            g0_probe, g0_benchmark, relay_turn, relay_acceptance, repeat_trial;
                      committed without outputs
registry/             benchmark_log.jsonl, the shared benchmark log; card_availability.md,
                      which cards Colab connected and when; relay_acceptance/,
                      the acceptance records the gate-run guard reads; pass_lines/,
                      one registered pass line for each prepared gate
data/synthetic-english/  the small generated corpus that tests train on
data/fineweb10b-gpt2/  the manifest of the FineWeb token shards of G1 and G2; no shard is kept here
src/cassandra_enos/
  config.py           schema, TOML loading, canonical hash
  tokenizer/          interface, GPT-2 loader with vendored vocabulary, byte tokenizer
  data/               manifest, verified fetch, token shards, cache, cursor and streams
  model/              the dense transformer, parameter counts, memory estimate
  optim/              Muon, AdamW groups, step-only schedules
  trainer.py          the one trainer
  run.py              everything checked before a run may start
  state.py            tensors and JSON for checkpoints, no pickle
  relay/              storage interface, local-folder backend, checkpoints in the store,
                      baton, run log, accounting, resume checks, the relay turn,
                      the acceptance record and the gate-run guard, the
                      Hugging Face store (hub.py is the only code that talks
                      to Hugging Face), the store check, and stores.py, which
                      opens a store from its name
  eval/               validation loss, pass lines, result records, evaluating a run
  bench.py            the benchmark: a batch-size sweep driving the trainer
  probe/              gate G0, the shape probe: plan (what runs, as data), worker (one
                      task in one process), results (the file in the store), harness
                      (one session, its budgets and its resume), repeat (one task
                      of the trial of deterministic mode)
  accounts.py         account labels; an email address is refused
  pyguard.py, entry.py  the Python 3.12 guard, and where the `enos` command starts
  device.py, provenance.py, clock.py, metrics.py, cli.py
tests/                CPU tests, one file per module; fake_hub.py stands in for
                      Hugging Face
tools/                make_synthetic_corpus.py, colab_install.py, make_fineweb_manifest.py,
                      check_token_shards.py
scripts/              check.sh, secret_scan.sh
.github/workflows/    CI
```
