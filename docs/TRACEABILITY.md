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

Milestones: 1 foundation, 2 core, 3 benchmark, 4 relay. Milestone 4 is built in five pieces:
storage and checkpoints; baton, run log and accounting; the commands and the
acceptance test on a CPU; the notebook and the Colab steps; the Hugging Face
backend.

## Foundation

| ID | Requirement, in short | SRS verifies by | Milestone | Status | Covered by |
| --- | --- | --- | --- | --- | --- |
| NFR-07 | No credentials in the repository or in notebook output; scan on every change | Test | 1 | tested | `tests/test_secret_scan.py`; `tests/test_repo_hygiene.py::test_committed_notebooks_carry_no_saved_output`; `tests/test_colab.py::test_a_notebook_holds_no_credential_and_no_email_address`; CI step "secret scan". Reading tokens from Colab's secret store is not built yet (milestone 4, with the first backend that needs a token) |
| NFR-11 | Apache-2.0; third-party notices kept; dataset and generator licences recorded before use | Inspection | 1 | implemented | `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`; `tests/test_repo_hygiene.py::test_licence_is_the_official_apache_2_0_text`; a manifest without a licence is refused (`tests/test_data.py::test_a_dataset_without_a_recorded_licence_is_refused`). The GPT-2 vocabulary's licence is recorded. No FineWeb or ClimbMix licence is recorded yet because neither is used yet |
| NFR-14 | CPU tests with a tiny model in under ten minutes, on every change to main | Test | 1 to 4 | implemented | `.github/workflows/ci.yml` runs the suite with a ten-minute limit; the suite takes about a minute on 4 CPU cores, and its first run on GitHub passed. Covered so far: config hashing (`tests/test_config.py`), cursor resume (`tests/test_data.py`), snapshot round-trip and exact resume (`tests/test_trainer.py`). Checkpoint storage is covered by `tests/test_storage.py` and `tests/test_checkpoint.py`. Baton rules are covered by `tests/test_baton.py`. The release guard is out of scope for this build |
| NFR-17 | Dependencies pinned in a lock file | Inspection | 1 | tested | `uv.lock`; `tests/test_repo_hygiene.py` pin tests; `uv lock --check` in `scripts/check.sh` |
| NFR-18 | Formatter, linter and type checker on every change | Test | 1 | tested | `scripts/check.sh` (ruff format, ruff check, mypy strict), run by CI and by pre-commit |

## Tokenizer and data

| ID | Requirement, in short | SRS verifies by | Milestone | Status | Covered by |
| --- | --- | --- | --- | --- | --- |
| FR-DAT-01 | Load the GPT-2 tokenizer | Test | 2 | tested | `tests/test_tokenizer.py`: vocabulary size, known ids, round trip, pinned file hashes, a changed file is refused. No download happens |
| FR-DAT-04 | Tokenizer identified by a vocabulary hash, recorded in every config | Test | 2 | tested | `tests/test_tokenizer.py::test_vocabulary_hash_identifies_the_vocabulary`; `tests/test_run.py::test_a_tokenizer_other_than_the_recorded_one_is_refused`; `tests/test_config.py::test_a_ready_config_must_record_tokenizer_and_dataset_hashes` |
| FR-DAT-05 | Download shards and verify each against a recorded checksum | Test | 2 | tested | `tests/test_data.py`: verified fetch from local files and from an HTTP server on this machine; a wrong checksum is deleted and refused. No FineWeb or ClimbMix manifest exists yet: their checksums are recorded when G1 is prepared, and nothing was downloaded |
| FR-DAT-06 | Tokenising a shard is deterministic, byte for byte | Test | 2 | tested | `tests/test_data.py::test_tokenising_is_byte_identical` with the byte and GPT-2 tokenizers on the synthetic corpus |
| FR-DAT-07 | Serialisable data cursor (shard, offset, pass) for exact resume | Test | 2 | tested | `tests/test_data.py::test_a_resumed_stream_reads_exactly_what_an_uninterrupted_one_would`, `::test_how_batches_are_split_does_not_change_the_stream`; `tests/test_trainer.py::test_a_run_resumed_from_snapshots_is_bit_identical_to_an_uninterrupted_one` |
| FR-DAT-08 | Fixed held-out validation split, identified by checksum in every result record | Inspection | 2 | tested | `tests/test_data.py::test_the_validation_set_is_fixed_and_separate_from_training`, `::test_a_shard_in_both_train_and_val_is_refused`; `tests/test_records.py::test_a_result_record_carries_every_required_field`. The FineWeb validation split itself is chosen when G1 is prepared |
| FR-DAT-09 | Fetch only the shards a segment needs; stay within local disk | Demo | 2 | tested | `tests/test_data.py::test_shards_are_prepared_on_demand_and_dropped_when_left` on the synthetic corpus. The Colab demo with real shard sizes is outstanding |
| FR-DAT-10 | All training and evaluation text is English | Inspection | 2 | tested | `tests/test_data.py::test_a_dataset_that_is_not_english_is_refused`, `::test_the_committed_corpus_is_plain_english_text`. A manifest must declare English to load |

## Model

| ID | Requirement, in short | SRS verifies by | Milestone | Status | Covered by |
| --- | --- | --- | --- | --- | --- |
| FR-MOD-01 | Dense decoder-only transformer sized by one depth value; named configs | Test | 2 | tested | `tests/test_config.py::test_size_follows_from_depth_by_the_rule`, `::test_the_named_configs_exist`. `g1`, `g2` and `enos` are provisional and cannot train yet |
| FR-MOD-02 | Baseline components: rotary positions, QK-norm, RMSNorm, ReLU² MLP, untied embeddings, zero-initialised projections, value embeddings, logit soft-cap | Inspection | 2 | tested | `src/cassandra_enos/model/gpt.py`; `tests/test_model.py`. Initialisation scales are starting points not validated by a GPU run |
| FR-MOD-03 | Each component switchable by config | Test | 2 | tested | `tests/test_model.py::test_each_baseline_component_can_be_switched_by_config`, one case per component |
| FR-MOD-04 | No FP8, Flash Attention 3 or custom kernels | Inspection | 2 | tested | `tests/test_model.py::test_the_model_code_uses_stock_pytorch_only` |
| FR-MOD-06 | Configurable context length; 1,024 and 2,048 supported | Test | 2 | tested | `tests/test_model.py::test_context_lengths_of_1024_and_2048_are_supported` (a one-layer model on a CPU); `tests/test_config.py::test_both_context_lengths_are_valid_configs` |
| FR-MOD-07 | fp32 weights; bf16 compute where the GPU supports it | Test | 2 | tested | `tests/test_model.py::test_weights_stay_fp32_while_the_forward_pass_runs_in_bf16`; `tests/test_trainer.py::test_training_in_bf16_keeps_fp32_weights_and_still_learns`. Both use bf16 on a CPU: bf16 and fp16 on a GPU are not verified |
| FR-MOD-08 | Canonical config hash over exactly the fields that change the result | Test | 2 | tested | `tests/test_config.py`: every field is classified; each hashed field changes the hash and each unhashed field does not |
| FR-MOD-09 | Report parameter count and a memory estimate; refuse if it exceeds GPU memory | Test | 2 | tested | `tests/test_model.py` memory tests; `tests/test_run.py::test_a_run_that_does_not_fit_the_gpu_is_refused_unless_overridden`; `enos config show`. The estimate is arithmetic and not calibrated against any GPU. Writing the override into the run log arrives with milestone 4 |

## Training

| ID | Requirement, in short | SRS verifies by | Milestone | Status | Covered by |
| --- | --- | --- | --- | --- | --- |
| FR-TRN-01 | Muon for matrices, AdamW for embeddings; optimizer state serialisable | Test | 2 | tested | `tests/test_optim.py::test_matrices_go_to_muon_and_everything_else_to_adamw`, `::test_all_optimizer_state_survives_serialisation` |
| FR-TRN-02 | Schedules are functions of the global step only | Test | 2 | tested | `tests/test_optim.py` schedule tests; `tests/test_trainer.py::test_schedule_position_comes_from_the_step_not_from_the_session` |
| FR-TRN-03 | Gradient accumulation | Test | 2 | tested | `tests/test_trainer.py::test_gradient_accumulation_gives_the_same_training_as_one_large_batch` |
| FR-TRN-04 | Clean stop at a step budget, time budget or stop request, with a checkpoint | Test | 2 and 4 | implemented | Stop on a step budget, a time budget and a stop request, each handing a snapshot to the checkpoint hook: `tests/test_trainer.py`. Storing that checkpoint arrives with milestone 4 |
| FR-TRN-05 | Log step, loss, learning rate, tokens per second, memory; validation loss at an interval | Inspection | 2 | tested | `tests/test_trainer.py::test_log_records_carry_what_a_member_watches`, `::test_validation_runs_at_its_interval_and_at_the_last_step`. GPU memory reads as absent on a CPU |
| FR-TRN-06 | A run is a config, a seed and a commit; refuse uncommitted changes unless overridden | Test | 2 and 4 | implemented | Refusal and override: `tests/test_run.py::test_uncommitted_code_is_refused_unless_overridden`, `tests/test_support.py` provenance tests. Writing the override into the run log arrives with milestone 4 |
| FR-TRN-07 | One GPU | Inspection | 2 | tested | `tests/test_trainer.py::test_the_trainer_uses_one_device` |
| FR-TRN-08 | Detect a non-finite loss, stop, keep the last good checkpoint | Test | 2 and 4 | tested | `tests/test_trainer.py::test_a_non_finite_loss_stops_without_touching_weights_or_checkpointing` |

## Benchmark

| ID | Requirement, in short | SRS verifies by | Milestone | Status | Covered by |
| --- | --- | --- | --- | --- | --- |
| FR-BEN-01 | Train the baseline for fixed steps; report tokens per second, peak memory, GPU type | Demo | 3 | tested | `tests/test_bench.py::test_the_benchmark_times_each_size_and_reports_the_fastest`, `::test_the_sweep_stops_at_the_first_size_that_does_not_fit` (out of memory is simulated). The benchmark model was trained for a few steps on a CPU. The demo on a GPU is outstanding: no speed or memory figure exists yet |
| FR-BEN-02 | Take the burn rate as input; report tokens per compute unit | Test | 3 | tested | `tests/test_bench.py::test_tokens_per_compute_unit_follows_from_the_burn_rate`; `--burn-rate` is a required input of `enos bench` |
| FR-BEN-03 | Run unchanged on T4, L4 and A100; fp16 where bf16 is not supported | Demo | 3 | implemented | The same config resolves to bf16 on an L4 or A100 and fp16 on a T4: `tests/test_bench.py::test_the_same_config_is_accepted_on_every_gpu_type`, checked with described devices and no training. Nothing has run on any GPU, and the fp16 path with loss scaling has never executed |
| FR-BEN-04 | Append one record per run to a shared benchmark log | Inspection | 3 | tested | `tests/test_bench.py::test_a_benchmark_record_carries_every_required_field`, `::test_the_shared_benchmark_log_in_the_repository_is_valid`; `tests/test_cli.py::test_bench_writes_a_record_and_prints_the_log_line`. `registry/benchmark_log.jsonl` is empty until members add their lines |
| FR-BEN-05 | A member's full benchmark fits in about one hour | Demo | 3 | implemented | Each pass has a time budget (10 minutes plain, 15 compiled): `tests/test_bench.py::test_the_time_budget_bounds_the_sweep`. Whether three GPU types fit in about an hour is unknown until it is run |

## Evaluation

| ID | Requirement, in short | SRS verifies by | Milestone | Status | Covered by |
| --- | --- | --- | --- | --- | --- |
| FR-EVL-01 | Validation loss on the fixed FineWeb split with the GPT-2 tokenizer | Test | 2 | implemented | Validation loss is tested on the synthetic split: `tests/test_val_loss.py`. It has not been computed on FineWeb with the GPT-2 tokenizer, and the `eval` command arrives with milestone 4 |
| FR-EVL-05 | Pass line committed before the gate run; result record names that commit | Inspection | 2 | tested | `tests/test_records.py::test_a_pass_line_is_registered_by_the_commit_that_added_it`, `::test_a_pass_line_must_be_registered_before_the_run_it_judges`. No real pass line is registered yet; G1 and G2 are registered when G1 is prepared |
| FR-EVL-06 | Machine-readable result record with the listed fields | Test | 2 | tested | `tests/test_records.py::test_a_result_record_carries_every_required_field`; `tests/test_val_loss.py::test_a_record_built_from_a_real_tiny_run`. Hours and compute units are inputs until the run log exists |
| FR-EVL-07 | Evaluation never modifies a run | Inspection | 2 | implemented | Validation changes nothing about a run: `tests/test_val_loss.py::test_validation_changes_nothing_about_the_run`. The read-only view of the store arrives with milestone 4 |
| FR-EVL-08 | Single-seed results labelled as such | Inspection | 2 | tested | `tests/test_records.py::test_a_single_seed_result_is_labelled_and_says_so_in_not_tested` |

## Relay

| ID | Requirement, in short | SRS verifies by | Milestone | Status | Covered by |
| --- | --- | --- | --- | --- | --- |
| FR-RLY-01 | Checkpoint contents: weights, optimizer, step, cursor, random state, config hash, commit | Test | 4 | tested | `tests/test_checkpoint.py::test_a_checkpoint_holds_everything_needed_to_continue`, `::test_a_loaded_checkpoint_is_the_snapshot_that_was_published`, `::test_a_run_resumed_through_the_store_is_bit_identical_to_an_uninterrupted_one` (four sessions, tiny model, fp32, local-folder store) |
| FR-RLY-02 | Checkpoint every 20–30 minutes and at segment end | Demo | 4 | not started | |
| FR-RLY-03 | Atomic checkpoint write | Test | 4 | tested | `tests/test_checkpoint.py::test_a_publish_that_dies_at_any_stage_leaves_the_previous_checkpoint_latest` (five stages); `tests/test_storage.py::test_put_file_verifies_the_checksum_before_anything_is_visible`, `::test_a_write_that_went_wrong_leaves_no_trace`. On the local-folder backend only: a real upload has not been tried |
| FR-RLY-04 | Keep the last two verified checkpoints and every gate checkpoint | Test | 4 | tested | `tests/test_checkpoint.py::test_retention_keeps_the_last_two_checkpoints`, `::test_a_checkpoint_a_result_record_names_is_never_deleted`, `::test_a_result_record_that_cannot_be_read_stops_all_deletion`. The result records in these tests are placed by hand: evaluation writes them to the store in piece 3 |
| FR-RLY-05 | Baton file; no training without holding it | Test | 4 | implemented | The baton and its refusals: `tests/test_baton.py::test_the_first_claim_creates_the_baton_and_names_its_holder`, `::test_training_is_refused_for_an_account_that_does_not_hold_the_baton`, `::test_a_run_keeps_the_config_seed_and_length_of_its_first_claim`. Nothing ties the trainer to the baton yet: the train command arrives in piece 3 |
| FR-RLY-06 | At most one of two simultaneous claims succeeds | Test | 4 | tested | Atomic store: `tests/test_baton.py::test_of_many_sessions_claiming_at_once_exactly_one_holds_the_baton` (twelve threads), with `tests/test_storage.py::test_of_several_processes_claiming_at_once_exactly_one_succeeds`. Store without an atomic write: `tests/test_baton.py::test_without_an_atomic_write_a_claim_is_confirmed_by_reading_it_back`, and the documented limit in `::test_the_limit_of_reading_back_is_caught_before_the_first_checkpoint`. On the local-folder backend only; the Hugging Face conditional write is untried |
| FR-RLY-07 | Heartbeat with every checkpoint; stale after three intervals | Test | 4 | implemented | The heartbeat and the stale limit, on a fake clock: `tests/test_baton.py::test_a_heartbeat_records_the_time_and_the_checkpoint_step`, `::test_a_baton_is_stale_after_three_checkpoint_intervals_without_a_heartbeat`. Nothing sends a heartbeat with a checkpoint yet: that is wired in piece 3 |
| FR-RLY-08 | A held baton changes hands only by explicit takeover, recorded | Test | 4 | implemented | The rules and the record: `tests/test_baton.py::test_a_stale_baton_changes_nothing_by_itself`, `::test_another_member_may_take_over_only_a_stale_baton`, `::test_a_member_may_take_back_their_own_baton_at_once_from_a_new_session`, `::test_after_a_takeover_the_old_session_can_do_nothing`, `::test_the_next_holder_writes_the_line_of_a_session_that_died`. The takeover command a member types arrives in piece 3 |
| FR-RLY-09 | Resume verifies checksum, config hash and commit; refuses and releases on mismatch | Test | 4 | not started | |
| FR-RLY-10 | Fall back to the previous verified checkpoint and record it | Test | 4 | implemented | Fallback and refusal: `tests/test_checkpoint.py::test_a_damaged_object_is_caught_and_the_previous_checkpoint_is_used` (each of the four objects), `::test_a_missing_object_is_caught_like_a_damaged_one`, `::test_when_every_checkpoint_is_damaged_the_run_is_refused`, `::test_an_unreachable_store_is_not_mistaken_for_a_damaged_checkpoint`. The loader reports what it rejected, and the baton carries a fallback flag into the run-log line (`tests/test_baton.py::test_what_a_segment_learns_after_claiming_reaches_its_line`). Joining the two is the train command's job in piece 3 |
| FR-RLY-11 | Refuse a precision mismatch unless the config allows it | Test | 4 | not started | |
| FR-RLY-12 | One run-log line per segment | Inspection | 4 | implemented | The line and the log: `tests/test_runlog.py::test_a_line_carries_everything_the_requirement_lists`, `::test_lines_added_at_the_same_moment_are_all_kept`, `::test_adding_a_line_that_is_already_there_changes_nothing`; `tests/test_baton.py::test_a_release_frees_the_baton_and_writes_the_line`, `::test_a_segment_ends_at_its_last_published_checkpoint_not_where_training_got_to`, `::test_a_taker_that_dies_before_writing_the_log_leaves_nothing_lost`. No real segment has written a line: the figures in these tests are given by hand until the train command of piece 3 |
| FR-RLY-13 | One storage interface for checkpoints, baton and run log | Inspection | 4 | implemented | `src/cassandra_enos/relay/storage.py` and its local-folder backend, `tests/test_storage.py`. Checkpoints, the baton and the run log all go through it and nothing else. The Hugging Face backend arrives in piece 5 |
| FR-RLY-14 | A segment stops itself before the session limit | Demo | 4 | not started | |
| FR-RLY-15 | Completed run: baton closed, cannot be claimed | Test | 4 | implemented | `tests/test_baton.py::test_a_run_that_reached_its_last_step_is_closed_for_good`, `::test_a_segment_that_stops_short_of_the_last_step_does_not_complete_the_run`. A run is completed only when the checkpoint of its last step is in the store. No real run has been completed through the train command yet (piece 3) |
| FR-RLY-16 | Relay acceptance test: four segments against an uninterrupted run | Analysis | 4 | not started | |
| FR-RLY-17 | Acceptance test includes a mixed-GPU relay | Analysis | 4 | not started | |
| FR-RLY-18 | No gate run before the acceptance test has passed on the commit | Inspection | 4 | not started | |

## Quality requirements these touch

| ID | Requirement, in short | SRS verifies by | Milestone | Status | Covered by |
| --- | --- | --- | --- | --- | --- |
| NFR-01 | Reproducibility: two identical runs agree within the seed spread | Analysis | 4 | implemented | On a CPU the same config and seed give bit-identical weights: `tests/test_trainer.py::test_the_same_seed_reproduces_and_another_seed_differs`. The requirement itself is an analysis of GPU runs, which is outstanding |
| NFR-02 | Resume fidelity: a relayed run matches an uninterrupted one within the seed spread | Analysis | 4 | not started | |
| NFR-03 | Runs on Colab T4, L4 and A100 with stock PyTorch | Demo | 2 to 4 | implemented | No compiled extension: `tests/test_model.py::test_the_model_code_uses_stock_pytorch_only`. `notebooks/g0_benchmark.ipynb` and `tools/colab_install.py` are checked for form and for their install decisions in `tests/test_colab.py`. Nothing has run on a T4, L4 or A100, and the notebook has never been opened on Colab |
| NFR-04 | The Enos config fits 22.5 GB on an L4 | Demo | 2 | not started | `enos config show enos --gpu-memory-gb 22.5` gives an uncalibrated estimate only. The short proving run on an L4 is outstanding, and the Enos config is provisional |
| NFR-05 | An unplanned session end loses at most one checkpoint interval | Demo | 4 | not started | |
| NFR-09 | Safe loading: from the team's store, after a checksum match, without executing code | Test | 4 | tested | Weights and optimizer state are safetensors and everything else is JSON, with no pickle: `tests/test_support.py::test_saved_tensors_are_not_pickle_and_garbage_does_not_load`. A checkpoint is parsed only after its manifest matched LATEST and each file matched the manifest: `tests/test_checkpoint.py::test_nothing_is_parsed_before_its_checksum_matched`. Tested against the local-folder store only |
| NFR-10 | Accounts identified by label, never by email address | Inspection | 3 and 4 | tested | An account is named by a validated label and an email address is refused, by the benchmark, the baton and the run log: `tests/test_bench.py::test_an_email_address_is_never_accepted_as_an_account`, `tests/test_baton.py::test_an_account_is_a_label_and_a_session_has_an_id`, `tests/test_runlog.py::test_an_account_is_a_label_never_an_email_address` |
| NFR-12 | A relay turn is one notebook and one command | Demo | 4 | not started | |
| NFR-13 | Step, loss, tokens per second, memory, time to next checkpoint and budget left are visible | Demo | 2 and 4 | implemented | The log line carries step, loss, tokens per second, memory, time to the next checkpoint and budget left: `tests/test_trainer.py::test_log_records_carry_what_a_member_watches`. Seeing it during a Colab segment is outstanding |
| NFR-15 | Compute units and L4-hours summed per run, gate and account from the run log | Test | 4 | tested | `tests/test_runlog.py::test_sums_are_per_run_per_gate_and_per_account`, `::test_l4_hours_are_hours_on_l4_cards_only`, `::test_a_sum_says_when_it_is_a_lower_bound`, `::test_the_sums_are_read_from_the_run_logs_in_the_store`, `::test_a_result_record_takes_its_hours_and_units_from_the_run_log`. Sums of lines written by hand: no real burn rate or GPU hour is in them (OI-1) |

## Not in scope for this build

FR-DAT-02 and FR-DAT-03 (training the Enos tokenizer), FR-MOD-05 (the n-gram
table), FR-EVL-02 to 04 and FR-EVL-09 (CORE, chat evaluation, stored
comparisons), FR-ABL, FR-FTN, FR-INF, FR-REP, NFR-06, NFR-08 and NFR-16. They
have no row above. Nothing built here may block them.
