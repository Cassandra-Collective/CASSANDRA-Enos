# A trial of PyTorch's deterministic mode, ready to run

6 December 2026 · NFR-01, NFR-02, FR-RLY-16, FR-RLY-01, FR-TRN-01, NFR-12 ·
branch `deterministic-trial`

**Everything here ran on a Windows laptop's CPU with the tiny model. Nothing
of it has run on a GPU or on Colab.** On a CPU in fp32 a run repeats bit for
bit whatever the mode, so the tests show that the trial's code works and
that its comparisons can come out both ways. They show nothing about the
question the trial asks. This piece makes the trial runnable and says how to
run it; the two sessions on Colab are the owner's.

## Problem / Motivation

The rehearsal of the relay acceptance test, on 5 December 2026 (UTC), trained
seed 0 twice on one L4 and the two runs ended 0.1265 apart in final
validation loss, where five different seeds spanned 0.0553. The test's pass
rule compares final losses, so it could not have told a broken resume from
that noise. See
[the record of the rehearsal](2026-12-06-relay-rehearsal-first-try.md),
[the design brief](2026-12-06-acceptance-test-design-brief.md) and
[the expert's answer](2026-12-06-expert-answer-on-the-acceptance-test.md).

The owner decided on 6 December 2026 that the acceptance test will rest on
exact checks at each hand-over, and that PyTorch's deterministic mode is
tried first, in two short L4 sessions. If a run on a GPU repeats exactly in
that mode, on one machine, after a resume and on a second machine, the test
on a GPU can ask for what the test on a CPU already asks: a relayed run
identical to an uninterrupted one. If it does not, the trial says where the
exactness ends, and the pass rule is built with that known.

The trial also measures one thing the owner's decision left open: whether the
loss on fixed tokens, forward only, is the same on two machines in normal
mode. That decides whether the check of that loss in real runs may refuse a
run or may only warn.

## What Changed

| File | Change |
| --- | --- |
| `src/cassandra_enos/state.py` | `tensor_digest`: a SHA-256 over named tensors, bit for bit |
| `src/cassandra_enos/trainer.py` | `Snapshot.digest()`, and the argument `deterministic` of the trainer, off by default |
| `src/cassandra_enos/relay/stores.py` | New. `open_named_store`: a store from its name, for the command and for a child process |
| `src/cassandra_enos/cli.py` | `_open_store` uses it; `enos probe` gains `--part` and three plans for `--grid` |
| `src/cassandra_enos/probe/plan.py` | The plans `repeat`, `repeat-smoke` and `repeat-tiny`, and the tasks of the trial's two parts, as data |
| `src/cassandra_enos/probe/repeat.py` | New. What one child process does: the listing run, a run, a forward loss, the checkpoint to and from the store |
| `src/cassandra_enos/probe/worker.py` | Dispatches the four new kinds of task; the environment records the card's id |
| `src/cassandra_enos/probe/harness.py` | Runs a part of the trial, compares its runs, and gives a child the environment its task asks for |
| `src/cassandra_enos/probe/results.py` | The status `not_deterministic`, which a rerun does not try again |
| `src/cassandra_enos/relay/hf.py` | A fault found by the trial's tests: `delete_many` named a file twice when its keys lay in a folder and in a folder under it |
| `notebooks/repeat_trial.ipynb` | New. One session of the trial; its last cell can end the runtime |
| `tests/test_probe_repeat.py` | New. 28 tests |
| `tests/test_hf.py` | One test: a delete that spans a folder and one under it |
| `tests/test_colab.py` | The new notebook under the tests every notebook passes, and one of its own |
| `docs/REPEAT_TRIAL.md` | New. The run sheet, with what each outcome leads to |
| `docs/TRACEABILITY.md` | NFR-01 and NFR-02: the trial, and what covers it |
| `CLAUDE.md` | The decisions of 6 December 2026, where the work stands, the layout, notes |

`docs/SRS.md` is not changed. The trial is an investigation in the service of
NFR-01, NFR-02 and FR-RLY-16, not a requirement of its own, and the new words
of those requirements come with the pass rule's piece.

## Implementation Approach

**The vehicle is the shape probe's harness.** It already runs each task in a
process of its own, writes a line for each to a results file in the store,
and reads earlier sessions' lines back. The trial is three more plans for it
and four more kinds of task. `enos probe --grid repeat --part 1 --name
repeat` runs the first session; `--part 2`, on another runtime, the second.
The trial has a results file of its own, `probe/repeat/results.jsonl`, so
G0's is untouched.

**The run is the acceptance run's own.** The `accept` config with one
override, a log line for every step, which is not part of the config's hash:
the hash a task records is `accept`'s (tested). The data is the repository's
corpus through the manifest, the shards, the cache and the cursor, not a
generated stream, because the data position is part of what a resume must
restore.

**What a task returns is exact.** Every step's loss as a hexadecimal float.
At step 20 and at step 40, `Snapshot.digest()`: one SHA-256 over every
tensor of the weights, one over every tensor of the optimizers' state, one
over the rest of the state (the step, the data cursor, the random-number
state, the optimizers' other values), and one over the three. And the loss
on the config's 10,240 validation tokens, forward only, as the fixed-data
check.

**The resumed run hashes what the trainer rebuilt.** It loads the checkpoint
in a new process, restores the trainer from it, and takes the digest of a
snapshot of the live trainer. That is compared with the digest the saving
process took of its live trainer at the same step. It is the check the
expert named: "hash the rebuilt state at save, verify it at every load."

**The switch.** `Trainer(deterministic=True)` calls
`torch.use_deterministic_algorithms(True)`. It is off by default and no
command sets it: only the trial's tasks do. The switch is PyTorch's and
belongs to the whole process, which is why each task is a process. The
harness puts `CUBLAS_WORKSPACE_CONFIG=:4096:8` into the child's environment
before the child starts, since the harness's own process never starts CUDA.
That value, and that PyTorch needs the variable, are relayed by the expert
and from memory; if either is wrong, PyTorch's own error says so and the
task records it.

**A refusal is a finding.** In deterministic mode PyTorch raises an error
that names an operation with no deterministic form (PyTorch's documentation
for 2.10). The task catches it and returns the status `not_deterministic`
with the message; the results file keeps it and a rerun does not try it
again. Before the strict runs, a listing run trains three steps with
`warn_only=True`, so one run names every such operation and not only the
first.

**A refusal does not take the rest of the trial with it.** If PyTorch
refuses the deterministic run, no checkpoint is saved by it. The normal-mode
run then saves its own state at step 20, and it runs before the resumed run
for that reason. The forward loss in normal mode, across two machines,
needs no deterministic mode and is still measured. A refusal that names
`CUBLAS_WORKSPACE_CONFIG` is not treated as a finding: it is a fault of the
setup, recorded as an error and tried again.

**One commit for both sessions.** The state's digest covers the commit the
code was at, with everything else a checkpoint's `state` holds. So a state
is compared in three parts, the weights, the optimizers' tensors and the
rest; the notebook takes a 40-character commit hash and no branch; and part
2 refuses to start on another commit than part 1's.

**A fault in the Hugging Face store, found on the way.** `HubStorage` lists
which keys are present with one listing for each folder, and a folder's
listing is recursive, in the stand-in and in the client code alike. Keys in
a folder and in a folder under it were therefore listed twice, and
`delete_many` asked for the same file's removal twice in one commit. The
relay's own calls, by reading them, name keys in one folder or in folders
side by side. The trial removes a whole run. The listing is now a set, and
the store's own tests cover it. How the real Hub
treats a commit that names a file twice is not known and no longer
matters.

**A difference has a name.** The digest of the rest of the state covers
about fifteen fields at once, and one of them, the GPU's random-number
state, is empty on a CPU and so has never been through a restore in a
test. Each point of a run therefore also records a short digest of every
field, and a comparison that differs lists the fields that do.

**A part is one machine's.** If a part is run again on a runtime that does
not hold the trial's checkpoint, it is another runtime than the one that
began the part. The whole part then starts again, so that "twice on this
machine" never compares two machines. In the same runtime a cut-off part is
only finished.

**Two sessions, one results file.** Every task's key holds its part, so the
second session, on the same kind of card, is never skipped for the first
one's lines. Part 2 refuses to start without part 1's finished run in the
file. The comparisons are computed by the harness from the lines, not by a
child: the harness holds both sessions' lines and needs no PyTorch for it.
Each comparison is a line of its own in the file.

**The checkpoint crosses the real store.** Part 1 publishes the state of
step 20 to the store named by `ENOS_STORE`, under the run `probe-repeat`,
through `publish_checkpoint`; part 2 loads it with `load_checkpoint`, then
removes the run's objects and squashes the store. What must agree across the
two sessions is the state's digest, since a manifest holds the time it was
written.

**The card's id.** The environment task records `nvidia-smi`'s UUID of the
GPU. Part 2 compares it with part 1's and says whether the two sessions ran
on one card or two.

**The session's end.** The notebook's last cell calls
`google.colab.runtime.unassign()` when `END_RUNTIME` is True. The call was
found in a forum post only; the run sheet has it tried on a free T4 first.

## Mathematical / Statistical Details

There are no statistics in the trial: every comparison is equality of bits.

- **Losses.** Two lists of floats are equal when their hexadecimal forms are
  equal. The first step at which they differ is recorded.
- **State.** `tensor_digest` feeds SHA-256, for each tensor in the order of
  the names: the name, the type, the shape, and the tensor's own bytes. Two
  sets of tensors have one digest only if they agree in all four for every
  tensor. A test flips one bit and the digest changes; it renames, reshapes
  and retypes a tensor without changing a byte, and the digest changes each
  time.
- **A comparison's status** is `ok` when every check it holds is true,
  `differs` when one is false, and `failed`, printed as "not compared", when
  there was nothing to compare.

## Design Decisions

| Decision | Who |
| --- | --- |
| The trial before the pass rule, in two short L4 sessions | The owner, 6 December 2026, from three options |
| The plan: a new plan of the probe, the acceptance run's model on the repository's corpus, a trainer argument off by default, a free T4 run first | The owner, 6 December 2026, from two options |
| The checkpoint through the real store, removed and squashed at the end of part 2 | The owner, 6 December 2026, from two options |
| The minute and the unit limit for each paid session; a self-ending last cell, tried on the T4 first | The owner, 6 December 2026, from two options |
| 40 steps with the state saved at step 20; ten and five in the smoke run; three steps in the listing run | The engineer |
| A normal-mode pair in part 1, so that the comparison is seen to fail on a GPU | The engineer, after review |
| The normal-mode run saves the checkpoint when the deterministic run is refused; part 2 refuses another commit; a state is compared in three parts | The engineer, after review |
| A part run again on another runtime starts from its first task; each field of the state has a digest; 30 minutes for a session, not 20 | The engineer, after review |
| The comparisons in the harness, from the results file, each as a line | The engineer |
| A new notebook, not a setting of `g0_probe.ipynb` | The engineer: that notebook is tested to run one command with no plan named |
| `open_named_store` moved out of the command | The engineer: a child process opens the store, and must not import the command for it |
| No `enos train --deterministic` | The engineer: the owner asked for a trial. A switch for real turns belongs to the pass rule's piece, if the trial says it is worth having |
| No change to `docs/SRS.md` | The engineer, for the owner's review: see "What Changed" |

**Considered and not done.** A stream of generated tokens in place of the
corpus: it would leave the data cursor out of what is tested. A trial inside
`enos train`: it would put a switch into the relay's path before anyone
knows whether it works. Running the comparisons in a child: the child of
part 2 would need part 1's lines handed to it, which the harness already has.

## Verification

Windows 11, Python 3.12, PyTorch 2.10.0+cpu, 6 December 2026, the tiny model
(depth 2, context 64) unless a line says otherwise.

| What | How |
| --- | --- |
| One changed bit, name, shape or type changes the digest | `tests/test_probe_repeat.py::test_one_changed_bit_changes_the_digest` |
| A snapshot's digest follows each part of the state alone | `::test_a_snapshot_s_digest_follows_every_part_of_the_state` |
| The switch is off unless asked for | `::test_the_switch_is_off_unless_asked_for`, and a fixture that fails any test that leaves it on |
| The plans, their tasks, keys and environment | `::test_the_repeat_plans_hold_the_trial_and_no_grid` |
| The measured run's config hash is `accept`'s | `::test_the_measured_run_is_the_acceptance_config_itself` (no model is built) |
| A run, and its second half resumed: state, forward loss and losses identical | `::test_a_run_reports_exact_losses_and_the_state_at_two_points` |
| A refusal by PyTorch is a result; any other failure an error | `::test_an_operation_pytorch_refuses_is_a_finding` (the error is raised by a stand-in) |
| With training refused in deterministic mode, both parts still run with the real tasks, no task is an error, and the normal-mode forward loss is compared across the two | `::test_what_pytorch_refuses_does_not_take_the_rest_of_the_trial_with_it` |
| A refusal that names the cuBLAS variable is an error, not a finding | `::test_a_missing_variable_is_a_fault_of_the_setup_and_not_a_finding` |
| Upload, download and remove against the stand-in for Hugging Face: one commit for the deletion, the squash, and the results file still written afterwards | `::test_the_checkpoint_crosses_a_store_like_the_hub_and_leaves_it` |
| Part 2 refuses another commit than part 1's | `::test_the_second_part_is_refused_on_another_commit` |
| A smoke run's part 2 follows its part 1 on a T4, and a measurement's part 2 does not take it for its own | `::test_a_smoke_run_s_second_part_follows_its_first_on_a_t4` (stand-in results) |
| The listing run collects what warns | `::test_the_listing_run_names_what_only_warns` (the warning is a stand-in's) |
| Both parts with the real tasks, the second from another scratch folder, the checkpoint through a folder store and removed from it | `::test_the_whole_trial_on_a_cpu_in_two_sessions` |
| On a new runtime a cut-off part starts again as a whole; in the same runtime it is only finished | `::test_a_new_runtime_makes_the_checkpoint_again`, `::test_a_runtime_lost_late_in_a_part_starts_the_part_again` |
| A delete on the Hub's store that spans a folder and one under it | `tests/test_hf.py::test_a_delete_that_spans_a_folder_and_one_under_it_names_each_file_once` |
| A pair that differs, a resume that differs, the step where | `::test_a_pair_that_differs_is_said_and_recorded` (stand-in results) |
| Across the two parts: a run, the checkpoint, a resume, the forward loss; one card or two | `::test_the_second_part_compares_with_the_first_across_the_store`, `::test_the_same_card_twice_is_said` |
| Part 2 waits for part 1; a session cut short leaves the checkpoint in the store | `::test_the_second_part_waits_for_the_first`, `::test_a_session_stopped_early_leaves_the_checkpoint_in_the_store` |
| What a session refuses | `::test_a_repeat_trial_needs_its_part_its_store_and_a_card_it_measures` |
| A child gets the variable its task asks for | `::test_a_child_gets_what_its_task_asks_for_in_its_environment` |
| The notebook: one command, its own results file, the last cell | `tests/test_colab.py::test_the_trial_notebook_runs_one_part_and_can_end_its_own_runtime`, and the tests every notebook passes |
| The whole command with real child processes, both parts | By hand, once: `enos probe --grid repeat-tiny --part 1` and `--part 2` with a folder as the store. Every comparison identical; the run's folder gone from the store afterwards. Not in the suite: 18 child processes take about two minutes |

To run them: `uv run pytest tests/test_probe_repeat.py tests/test_colab.py`.
Everything CI runs: `bash scripts/check.sh`. On the final tree it gave 897
passed and 2 skipped in 8 minutes 25 seconds (measured once, on this laptop,
6 December 2026). The two skipped tests compile a model and need a C++
compiler the laptop does not have on its path. The suite's limit is ten
minutes; before this piece the same check took 7 minutes 19 seconds here, and
1 minute 56 seconds on CI's Linux runner. In this piece's pull request CI
gave 899 passed and none skipped in 2 minutes 11 seconds (measured once,
GitHub's ubuntu-24.04 runner, Python 3.12.3, 6 December 2026): the two tests
that compile a model run there. That is a CPU on GitHub's runner, not a
Colab runtime and not a GPU.

**Not verified:**

- Anything on a GPU: whether any operation is refused, whether a run
  repeats, the speed of either mode, the memory.
- `CUBLAS_WORKSPACE_CONFIG`: that PyTorch needs it, and the value.
- The checkpoint through the real Hugging Face store. The tests use a
  folder and the stand-in for the Hub, with the tiny model's checkpoint and
  not one of 2.79 GiB.
- `runtime.unassign()`. No test can call it. Nor whether the browser still
  receives the results file when the runtime ends straight after.
- The GPU's random-number state through a save and a restore: on a CPU it
  is empty.
- The GPU's UUID from `nvidia-smi` on Colab, and whether two sessions get
  two cards.
- The times and units of the run sheet.

## Related Docs

- [The run sheet](../REPEAT_TRIAL.md)
- [The rehearsal's first try](2026-12-06-relay-rehearsal-first-try.md)
- [The design brief](2026-12-06-acceptance-test-design-brief.md)
- [The expert's answer](2026-12-06-expert-answer-on-the-acceptance-test.md)
- [The shape probe](2026-12-05-g0-shape-probe.md), whose harness this uses
