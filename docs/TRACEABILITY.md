# Traceability

One row for every requirement of [the SRS](SRS.md) that is in scope for the
build from an empty repository to a runnable relay acceptance test.

**Status** is one of:

- **not started**: no code yet.
- **implemented**: the code exists, but no automated test covers it, or the
  requirement is verified by inspection, demo or analysis and not by a test.
- **tested**: an automated CPU test in this repository covers it.

"Tested" here always means a test on a CPU with a tiny model or no model at
all. No row in this file says anything about a T4, an L4, an A100 or a real
Colab session. Requirements the SRS verifies by Demo or Analysis still need
their recorded run on Colab hardware, whatever this file says.

Milestones: 1 foundation, 2 core, 3 benchmark, 4 relay.

## Foundation

| ID | Requirement, in short | SRS verifies by | Milestone | Status | Covered by |
| --- | --- | --- | --- | --- | --- |
| NFR-07 | No credentials in the repository or in notebook output; scan on every change | Test | 1 | tested | `tests/test_secret_scan.py`; `tests/test_repo_hygiene.py::test_committed_notebooks_carry_no_saved_output`; CI step "secret scan". Reading tokens from Colab's secret store is not built yet (milestone 4, with the first backend that needs a token) |
| NFR-11 | Apache-2.0; third-party notices kept; dataset and generator licences recorded before use | Inspection | 1 | implemented | `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`; `tests/test_repo_hygiene.py::test_licence_is_the_official_apache_2_0_text`. No dataset licence is recorded yet because none is used yet |
| NFR-14 | CPU tests with a tiny model in under ten minutes, on every change to main | Test | 1 to 4 | implemented | `.github/workflows/ci.yml` runs the suite with a ten-minute limit. The listed subjects (checkpoint round-trip, cursor resume, baton rules, config hashing) arrive with milestones 2 and 4. The release guard is out of scope for this build |
| NFR-17 | Dependencies pinned in a lock file | Inspection | 1 | tested | `uv.lock`; `tests/test_repo_hygiene.py` pin tests; `uv lock --check` in `scripts/check.sh` |
| NFR-18 | Formatter, linter and type checker on every change | Test | 1 | tested | `scripts/check.sh` (ruff format, ruff check, mypy strict), run by CI and by pre-commit |

## Tokenizer and data

| ID | Requirement, in short | SRS verifies by | Milestone | Status | Covered by |
| --- | --- | --- | --- | --- | --- |
| FR-DAT-01 | Load the GPT-2 tokenizer | Test | 2 | not started | |
| FR-DAT-04 | Tokenizer identified by a vocabulary hash, recorded in every config | Test | 2 | not started | |
| FR-DAT-05 | Download shards and verify each against a recorded checksum | Test | 2 | not started | |
| FR-DAT-06 | Tokenising a shard is deterministic, byte for byte | Test | 2 | not started | |
| FR-DAT-07 | Serialisable data cursor (shard, offset, pass) for exact resume | Test | 2 | not started | |
| FR-DAT-08 | Fixed held-out validation split, identified by checksum in every result record | Inspection | 2 | not started | |
| FR-DAT-09 | Fetch only the shards a segment needs; stay within local disk | Demo | 2 | not started | |
| FR-DAT-10 | All training and evaluation text is English | Inspection | 2 | not started | |

## Model

| ID | Requirement, in short | SRS verifies by | Milestone | Status | Covered by |
| --- | --- | --- | --- | --- | --- |
| FR-MOD-01 | Dense decoder-only transformer sized by one depth value; named configs | Test | 2 | not started | |
| FR-MOD-02 | Baseline components: rotary positions, QK-norm, RMSNorm, ReLU² MLP, untied embeddings, zero-initialised projections, value embeddings, logit soft-cap | Inspection | 2 | not started | |
| FR-MOD-03 | Each component switchable by config | Test | 2 | not started | |
| FR-MOD-04 | No FP8, Flash Attention 3 or custom kernels | Inspection | 2 | not started | |
| FR-MOD-06 | Configurable context length; 1,024 and 2,048 supported | Test | 2 | not started | |
| FR-MOD-07 | fp32 weights; bf16 compute where the GPU supports it | Test | 2 | not started | |
| FR-MOD-08 | Canonical config hash over exactly the fields that change the result | Test | 2 | not started | |
| FR-MOD-09 | Report parameter count and a memory estimate; refuse if it exceeds GPU memory | Test | 2 | not started | |

## Training

| ID | Requirement, in short | SRS verifies by | Milestone | Status | Covered by |
| --- | --- | --- | --- | --- | --- |
| FR-TRN-01 | Muon for matrices, AdamW for embeddings; optimizer state serialisable | Test | 2 | not started | |
| FR-TRN-02 | Schedules are functions of the global step only | Test | 2 | not started | |
| FR-TRN-03 | Gradient accumulation | Test | 2 | not started | |
| FR-TRN-04 | Clean stop at a step budget, time budget or stop request, with a checkpoint | Test | 2 and 4 | not started | |
| FR-TRN-05 | Log step, loss, learning rate, tokens per second, memory; validation loss at an interval | Inspection | 2 | not started | |
| FR-TRN-06 | A run is a config, a seed and a commit; refuse uncommitted changes unless overridden | Test | 2 and 4 | not started | |
| FR-TRN-07 | One GPU | Inspection | 2 | not started | |
| FR-TRN-08 | Detect a non-finite loss, stop, keep the last good checkpoint | Test | 2 and 4 | not started | |

## Benchmark

| ID | Requirement, in short | SRS verifies by | Milestone | Status | Covered by |
| --- | --- | --- | --- | --- | --- |
| FR-BEN-01 | Train the baseline for fixed steps; report tokens per second, peak memory, GPU type | Demo | 3 | not started | |
| FR-BEN-02 | Take the burn rate as input; report tokens per compute unit | Test | 3 | not started | |
| FR-BEN-03 | Run unchanged on T4, L4 and A100; fp16 where bf16 is not supported | Demo | 3 | not started | |
| FR-BEN-04 | Append one record per run to a shared benchmark log | Inspection | 3 | not started | |
| FR-BEN-05 | A member's full benchmark fits in about one hour | Demo | 3 | not started | |

## Evaluation

| ID | Requirement, in short | SRS verifies by | Milestone | Status | Covered by |
| --- | --- | --- | --- | --- | --- |
| FR-EVL-01 | Validation loss on the fixed FineWeb split with the GPT-2 tokenizer | Test | 2 | not started | |
| FR-EVL-05 | Pass line committed before the gate run; result record names that commit | Inspection | 2 | not started | |
| FR-EVL-06 | Machine-readable result record with the listed fields | Test | 2 | not started | |
| FR-EVL-07 | Evaluation never modifies a run | Inspection | 2 | not started | |
| FR-EVL-08 | Single-seed results labelled as such | Inspection | 2 | not started | |

## Relay

| ID | Requirement, in short | SRS verifies by | Milestone | Status | Covered by |
| --- | --- | --- | --- | --- | --- |
| FR-RLY-01 | Checkpoint contents: weights, optimizer, step, cursor, random state, config hash, commit | Test | 4 | not started | |
| FR-RLY-02 | Checkpoint every 20–30 minutes and at segment end | Demo | 4 | not started | |
| FR-RLY-03 | Atomic checkpoint write | Test | 4 | not started | |
| FR-RLY-04 | Keep the last two verified checkpoints and every gate checkpoint | Test | 4 | not started | |
| FR-RLY-05 | Baton file; no training without holding it | Test | 4 | not started | |
| FR-RLY-06 | At most one of two simultaneous claims succeeds | Test | 4 | not started | |
| FR-RLY-07 | Heartbeat with every checkpoint; stale after three intervals | Test | 4 | not started | |
| FR-RLY-08 | Stale baton changes hands only by explicit takeover, recorded | Test | 4 | not started | |
| FR-RLY-09 | Resume verifies checksum, config hash and commit; refuses and releases on mismatch | Test | 4 | not started | |
| FR-RLY-10 | Fall back to the previous verified checkpoint and record it | Test | 4 | not started | |
| FR-RLY-11 | Refuse a precision mismatch unless the config allows it | Test | 4 | not started | |
| FR-RLY-12 | One run-log line per segment | Inspection | 4 | not started | |
| FR-RLY-13 | One storage interface for checkpoints, baton and run log | Inspection | 4 | not started | |
| FR-RLY-14 | A segment stops itself before the session limit | Demo | 4 | not started | |
| FR-RLY-15 | Completed run: baton closed, cannot be claimed | Test | 4 | not started | |
| FR-RLY-16 | Relay acceptance test: four segments against an uninterrupted run | Analysis | 4 | not started | |
| FR-RLY-17 | Acceptance test includes a mixed-GPU relay | Analysis | 4 | not started | |
| FR-RLY-18 | No gate run before the acceptance test has passed on the commit | Inspection | 4 | not started | |

## Quality requirements these touch

| ID | Requirement, in short | SRS verifies by | Milestone | Status | Covered by |
| --- | --- | --- | --- | --- | --- |
| NFR-01 | Reproducibility: two identical runs agree within the seed spread | Analysis | 4 | not started | |
| NFR-02 | Resume fidelity: a relayed run matches an uninterrupted one within the seed spread | Analysis | 4 | not started | |
| NFR-03 | Runs on Colab T4, L4 and A100 with stock PyTorch | Demo | 2 to 4 | not started | |
| NFR-04 | The Enos config fits 22.5 GB on an L4 | Demo | 2 | not started | |
| NFR-05 | An unplanned session end loses at most one checkpoint interval | Demo | 4 | not started | |
| NFR-09 | Safe loading: from the team's store, after a checksum match, without executing code | Test | 4 | not started | |
| NFR-10 | Accounts identified by label, never by email address | Inspection | 3 and 4 | not started | |
| NFR-12 | A relay turn is one notebook and one command | Demo | 4 | not started | |
| NFR-13 | Step, loss, tokens per second, memory, time to next checkpoint and budget left are visible | Demo | 2 and 4 | not started | |
| NFR-15 | Compute units and L4-hours summed per run, gate and account from the run log | Test | 4 | not started | |

## Not in scope for this build

FR-DAT-02 and FR-DAT-03 (training the Enos tokenizer), FR-MOD-05 (the n-gram
table), FR-EVL-02 to 04 and FR-EVL-09 (CORE, chat evaluation, stored
comparisons), FR-ABL, FR-FTN, FR-INF, FR-REP, NFR-06, NFR-08 and NFR-16. They
have no row above. Nothing built here may block them.
