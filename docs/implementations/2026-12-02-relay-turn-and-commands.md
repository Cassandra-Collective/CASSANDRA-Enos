# Relay piece 3: the relay turn, the commands and the acceptance test on a CPU

2 December 2026 · FR-RLY-02, 09, 10, 11, 14, 16, 17, 18, FR-TRN-04, 06, 08, FR-EVL-01, 06, 07, NFR-01, 02, 05, 12 · milestone 4, piece 3 of 5

## Problem / Motivation

Pieces 1 and 2 built the parts: checkpoints in a store, the baton, the run
log. Nothing used them in order around the trainer, and a member had no
command to type. This piece builds the one command that takes a turn, the
commands around it, and the test that shows a relayed run equals an
uninterrupted one.

The turn is where the earlier pieces' promises are kept or broken. A session
can be taken over while it trains, the store can fail in the middle of a
save, the newest checkpoint can be damaged, training can raise an error. In
each case the run must stay continuable, the baton must not be left held by
accident, and the run log must say what happened.

## What Changed

| File | Change |
| --- | --- |
| `src/cassandra_enos/relay/turn.py` | New. `run_turn`: one segment from claim to release. `free_baton`: take a baton over and free it without training |
| `src/cassandra_enos/relay/resume.py` | New. The resume checks: config, seed, code commit, PyTorch version, and the guard after a non-finite loss |
| `src/cassandra_enos/relay/acceptance.py` | New. The acceptance arithmetic, the acceptance record, reading runs from a store, and the gate-run guard |
| `src/cassandra_enos/eval/run_eval.py` | New. Validation loss of a run in the store, as a result record |
| `src/cassandra_enos/relay/storage.py` | `ReadOnlyStorage`: a view that can write nothing but one run's result records |
| `src/cassandra_enos/relay/checkpoint.py` | Only a result record with a pass line protects its checkpoint from retention |
| `src/cassandra_enos/relay/runlog.py` | Three more stop reasons: `publish_failed`, `refused`, `error`. A marker for a line that used no device |
| `src/cassandra_enos/relay/accounting.py` | A line that used no device adds no GPU hours |
| `src/cassandra_enos/provenance.py` | `paths_differ`: whether two commits differ under `src/`, `pyproject.toml` or `uv.lock` |
| `src/cassandra_enos/eval/record.py` | A result record says on which device and in which precision it was evaluated |
| `src/cassandra_enos/config.py` | `relay.final_save_minutes = 15`, `relay.save_retry_minutes = 5`, not hashed |
| `src/cassandra_enos/cli.py` | `enos train`, `enos relay status / release / takeover / usage / accept`, `enos eval val-loss` |
| `tests/test_turn.py` | New. 36 tests of the turn |
| `tests/test_acceptance.py` | New. 25 tests of the resume checks, the arithmetic and the guard |
| `tests/test_relay_acceptance.py` | New. The acceptance test on a CPU, 7 tests on one set of seven runs |
| `tests/test_eval_run.py` | New. 7 tests of evaluation and the read-only view |
| `tests/test_cli.py`, `test_checkpoint.py`, `test_config.py` | The new commands; the pass-line rule; the two new config fields |
| `docs/SRS.md`, `docs/TRACEABILITY.md`, `CLAUDE.md`, `README.md` | Requirements as decided, status of each, the decisions, how to take a turn |

`trainer.py` did not change.

## Implementation Approach

### The turn (`relay/turn.py`)

`run_turn(storage, request, ...)` trains one segment. `request` is what a
member asks for: config, seed, account label, burn rate, hours, and the
overrides. The clock, the device, the code state, the PyTorch version and the
comparison of two commits are read from the machine unless passed in, which is
how the tests run a whole relay on a CPU without waiting.

It does five things, in an order chosen so that a refusal costs nothing:

1. **Everything that can refuse without touching the store.** `prepare_run`
   (provisional config, tokenizer, data, precision mode, memory, uncommitted
   code), the gate-run guard, and the resume checks against the newest
   checkpoint's manifest, which is a few kilobytes.
2. **The baton.** Claim, or take over when asked to.
3. **Resume.** Load the newest checkpoint that verifies, and run the code
   check again on the one actually loaded. Record a fallback in the baton.
4. **Train.** The checkpoint hook runs at each interval and at the end.
5. **Release.** The baton decides where the segment ended.

The hook, for every checkpoint: `require_holder`, then `publish_checkpoint`,
then `heartbeat`. The first stops a session that was taken over before it
uploads anything. The second is guarded by the epoch in LATEST. The third
tells the others the session is alive.

After the claim every way out ends in a release, except one:

| What happens | What the turn does | Run-log line |
| --- | --- | --- |
| The segment ends normally | Releases | The trainer's stop reason |
| The session was taken over | Stops at once. No save, no release | None from this session. The taker writes `session_lost` |
| A resume check fails on the loaded checkpoint, or no checkpoint verifies | Releases, raises the refusal | `refused`, empty |
| The last state could not be stored | Releases, not complete | `publish_failed`, ending at the last stored checkpoint |
| Training raises an error | Releases, raises the error again | `error`, ending at the last stored checkpoint |
| The loss is not finite | Releases | `non_finite_loss` |
| The release itself fails | Says the baton is still held and how to free it, raises | None yet |

**A save that fails.** A store error at any step of the hook, the look at
the baton included, is retried with waits of 5, 10, 20, 40 and then 60
seconds, for `save_retry_minutes`. If it still fails the hook returns without
raising: training goes on and the next interval tries again. Two failures in
a row make the segment stop itself. A heartbeat that fails after its
checkpoint was stored counts as one of those failures, because the others
cannot see that the session is alive, but the checkpoint stays published and
the segment's stop reason is unchanged. The last look at the baton before
training starts is retried in the same way. The trainer treats a step as saved once the hook returns, so after
training the turn compares the trainer's step with the last step it really
published, and gives the last state one more attempt if it never had one. If
that state is not in the store the stop reason becomes `publish_failed`.
Release then ends the segment at the last stored checkpoint, and does not
close the run even if the trainer reached the last step.

**Scratch files** are kept under `scratch/<run>/`, so two runs in one
runtime never share a file. The acceptance procedure runs six uninterrupted
runs in one runtime, all at epoch 1, and each uploads its own metrics.

**A run keeps its gate.** The gate a config names is not in the config hash,
and `--set` can change it. The run's first segment records it in
`config.json`. A later segment whose config names another gate is refused
before the claim. Evaluation with a pass line is refused unless the run was
started for that pass line's gate. Together these mean a gate result can only
come from a run whose first segment passed the gate-run guard.

**The burn rate on a GPU** must be greater than zero. Zero is accepted only
on a CPU.

**The time budget** (FR-RLY-14). Training time is `hours` × 3600, minus
`final_save_minutes` × 60, minus the seconds already spent since the turn
began on checks, the claim and fetching the checkpoint.

**`free_baton`** takes a held baton over and releases it at once. It is
`enos relay release` (the caller's own baton, at any time) and
`enos relay takeover` (another member's, once stale). The dead session gets
its `session_lost` line, and the takeover itself is an empty line of the
member who did it, marked as a takeover, on no device.

### The resume checks (`relay/resume.py`)

Three functions that write nothing. Each returns the overrides it needed, as
the short strings the run log records, or raises `ResumeRefusedError`.

- `check_checkpoint`: config hash and seed must match, and nothing overrides
  that. The code commit must be the same, or `code_differs(old, new)` must be
  false. A commit this checkout does not have counts as different.
- `check_torch_version`: against the version in `runs/<run>/config.json`,
  which the run's first segment wrote. Not against the newest checkpoint, so
  one override does not move the reference.
- `check_non_finite`: refuses while the newest checkpoint is still at the end
  step of the latest `non_finite_loss` line. Empty lines written afterwards do
  not lift it; a newer checkpoint does.

### Evaluation (`eval/run_eval.py`)

`evaluate_val_loss` wraps the store in `ReadOnlyStorage`, loads the newest
verified checkpoint through it, builds the model, validates, and writes one
result record to `runs/<run>/results/`. It never claims the baton, so a run
can be evaluated while someone trains it. The record's hours, compute units
and GPU types are `run_usage` of the run log. It says in `not_tested` when it
evaluated an older checkpoint because the newest was damaged, and when a lost
session makes its hours a lower bound.

### The acceptance test (`relay/acceptance.py`)

`collect(storage, run)` reads a finished run: its baton must be complete and a
validation-loss record must exist at its last step. `build_acceptance_record`
compares the runs and refuses any set that cannot be compared: not five
different seeds, a relay with fewer than four segments that trained, a mixed
relay on one GPU type, different configs, different code commits, or losses
evaluated in different precisions.

`require_acceptance_for_gate` is the guard of FR-RLY-18. For a config whose
gate is G1 to G4 it looks under `registry/relay_acceptance/` for a record that
is committed, passed, and covers the code in use. It refuses uncommitted code
outright. It is called for a run that has no baton yet, which is where a gate
run starts.

### The commands (`cli.py`)

```
enos train --config g1 --account member-a --burn-rate 4.82 --hours 3
enos train ... --takeover
enos relay status --run g1-seed0
enos relay release --run g1-seed0 --account member-a
enos relay takeover --run g1-seed0 --account member-b
enos relay usage
enos relay accept --seeds R0 R1 R2 R3 R4 --relay R --mixed R --repeat R
enos eval val-loss --config g1 --pass-line registry/pass_lines/g1.toml
```

The store is `--store` or the `ENOS_STORE` variable. A run is named
`<config>-seed<seed>` unless `--run` says otherwise. The first interrupt
(Ctrl-C, or the stop button in a notebook) asks the segment to stop, save and
release; a second aborts. A turn that was taken over exits with code 3.

## Mathematical / Statistical Details

**The acceptance comparison.** Let *v*ₛ be the final validation loss of the
uninterrupted run with seed *s*, for *s* = 0 to 4. Let *v*ᵣ be that of the
four-segment relay and *v*ₘ that of the mixed-GPU relay, both with seed 0.

- tolerance *T* = max(*v*₀ … *v*₄) − min(*v*₀ … *v*₄)
- the relay is within the tolerance when |*v*ᵣ − *v*₀| ≤ *T*
- the mixed relay is within it when |*v*ₘ − *v*₀| ≤ *T*
- a second uninterrupted run of seed 0, *v*₀′, gives |*v*₀′ − *v*₀|, which is
  reported and not judged

A difference equal to *T* passes. The comparison is exact floating-point
arithmetic on the recorded losses, with no rounding.

The range of five values is a rough estimate of spread. It grows with the
number of seeds and depends on its two extreme runs. It was chosen because it
is the plain reading of "the spread between seeds" in the SRS.

**Validation loss** is the mean cross-entropy per token in nats over the
first `eval.val_tokens` tokens of the fixed validation split, as before.

**On a CPU in fp32** the relay is held to more: the final weights, optimizer
state and saved state of the relay must equal those of the uninterrupted run
bit for bit, so |*v*ᵣ − *v*₀| = 0. That is possible because the trainer's
resume is exact on a CPU and the store returns the bytes it was given. On a
GPU the same equality is not expected, which is why the SRS uses a tolerance.

## Design Decisions

Decided by the owner on 2 December 2026, each from a multiple-choice question:

- A failed save is retried; a periodic failure does not stop training until
  two in a row; the baton is then released with `publish_failed`.
- The resume checks run before the claim, and again after it.
- `--hours` is required, and training stops 15 minutes before it.
- `enos relay takeover` leaves a free baton.
- A turn after a non-finite loss is refused without an explicit override.
- The gate-run guard needs the four-segment relay and the mixed-GPU relay
  both within the five-seed range, all on GPUs.
- The gate-run guard watches the same three paths as the resume check:
  `src/`, `pyproject.toml` and `uv.lock`.
- Only a result record with a pass line protects its checkpoint.
- An error while training releases the baton with the reason `error`.
- From earlier answers: the commit check compares the code that affects
  results; a PyTorch change is refused without an override; the gate-run
  guard has no override; evaluation covers validation loss only; five seeds
  and the range; a relay that is bit-identical in CI.

Added by the engineer and accepted by the owner on 2 December 2026, after the
code was written:

- **FR-RLY-18: a run keeps the gate it was started for, and a gate's pass
  line judges only a run started for that gate.** The owner chose a guard
  with no override. Without these two rules, `--set meta.gate=` on a run's
  first segment would have been one.
- **FR-TRN-08: the guard after a non-finite loss holds until the run has a
  newer checkpoint.** The option the owner picked said "if the run's last
  run-log line ended on a non-finite loss". An empty line written afterwards
  would then have lifted the guard.

Decided by the engineer within those answers:

- **The PyTorch version is compared with the run's start**, kept in
  `config.json`. The owner chose "the version recorded when the run started";
  comparing with the newest checkpoint would have drifted after one override.
- **The non-finite guard is keyed on progress, not on the last line.** An
  empty line written afterwards, such as a refusal, would otherwise lift it.
- **A heartbeat that fails counts toward stopping, and does not unsay the
  checkpoint.** The checkpoint is stored, so the segment ends there; but a
  session that cannot reach the baton cannot show it is alive.
- **A zero burn rate is refused on a GPU.** The owner chose a required burn
  rate so that accounting has no gap; zero on a GPU would be that gap.
- **The retry waits are 5 to 60 seconds, for 5 minutes (proposed).** The
  window is a config value; the waits are not.
- **`enos relay release` and `enos relay takeover` are one function.** They
  differ only in whose baton they accept.
- **An evaluation of an older checkpoint is allowed and says so.** Refusing
  would leave no way to look at a run whose newest checkpoint is damaged.
- **The acceptance record stores each run's result**, not only the verdict,
  so the arithmetic can be redone from the record.
- **Interrupt once to stop cleanly.** A member stopping a notebook cell would
  otherwise leave the baton held for 75 minutes.

## Verification

All on the owner's laptop: Windows 11, CPU only, fp32, the tiny model
(depth 2, width 64, 147,650 parameters), the synthetic corpus, PyTorch 2.10.0
CPU build, Python 3.12.10, from Git Bash, on the local-folder store.

```bash
scripts/check.sh
```

Result: lock check, formatter, linter, type checker and secret scan pass;
549 tests passed and 1 skipped (the `torch.compile` test). 86 are new. The
tests took 107 seconds here. On GitHub CI (Linux) the suite of the first
commit of this piece took 82 seconds, against a limit of ten minutes.

**The acceptance test on a CPU** (`tests/test_relay_acceptance.py`): seven
runs of 120 steps through `run_turn`. Seeds 0 to 4 uninterrupted, seed 0
again, and seed 0 as four segments of 30 steps by four accounts.

- The relay's final weights, optimizer state and saved state equal the
  uninterrupted run's, bit for bit. So do the two uninterrupted runs of seed 0.
- The five seeds give five different losses; the relay's difference is 0 and
  is within the tolerance.
- The record it produces does not satisfy the gate-run guard: it is from a
  CPU and has no mixed relay.

The same procedure typed as commands, on an 8-step schedule:
`tests/test_cli.py::test_relay_accept_compares_the_runs_and_writes_the_record`.

**The turn** (`tests/test_turn.py`), each with the store compared before and
after where "nothing changed" is claimed:

- An ordinary turn; four members in turn to completion; a checkpoint and a
  heartbeat at each interval.
- Refused while another session holds the baton; taken over in the middle,
  after which the old session publishes nothing and writes no line.
- Refusals before the claim (code, PyTorch, seed, config) leave the store
  byte-identical. A refusal after the claim releases and leaves a line.
- A commit that changed no code passes; a code change needs the override and
  the line records both commits; an unknown commit counts as a change.
- Fallback through the turn: the line is flagged, the damaged checkpoint
  leaves LATEST and the store, and the good one behind it is kept.
- A save that fails twice then works; a last save that never works; two
  failures in a row; one failure in the middle; the baton unreadable at a
  save, and before training; a heartbeat that fails after its checkpoint was
  stored.
- Two runs in one runtime keep their metrics apart; a GPU segment without a
  burn rate is refused.
- An error while training; a non-finite loss and the guard after it; the
  time budget; a release that fails.
- A gate run refused without a record, allowed with one, and not asked again
  for its later segments. A run that started without a gate cannot be given
  one, and a pass line judges only a run started for its gate.

**Deliberate faults.** Twenty-eight were put into the code one at a time, among
them: the hook does not check the baton, no heartbeat, no check before the
claim, the gate guard not called, a failed last save reported as completed, a
damaged checkpoint not dropped, nothing kept back for the last save, an error
leaving the baton held, evaluation writing outside its records, a relay just
outside the tolerance passing, a CPU record satisfying the guard, a change to
the lock file ignored. A test failed for each.

The commands were also run by hand once from a terminal: two segments to
completion, `relay status`, `relay usage`, `eval val-loss`, and a third turn
refused because the run was complete.

Not verified:

- **Linux, for the last commit of this piece**, until CI has run on it. The
  first commit of the piece passed on Linux.
- **FR-RLY-16 and FR-RLY-17 themselves.** They are analyses of runs on Colab
  GPUs. The CPU test shows the procedure works and the relay is exact where
  exactness is possible. It says nothing about a GPU, bf16 or fp16, and no
  relay has run on two GPU types. Both rows stay "implemented".
- **A real gate config through the guard.** G1 to G4 are provisional and
  cannot train. The guard was tested with the tiny config carrying a gate name.
- **Real time.** Checkpoint intervals, the time budget and retries ran on
  clocks that move when read. No test waited.
- **Real store failures.** Failures were injected at the storage interface.
  How Hugging Face fails, and whether five minutes of retries is right for
  it, is unknown.
- **Whether 15 minutes is enough** to write, hash and upload a real
  checkpoint from Colab.
- **The interrupt handler** in a real notebook. It was not exercised by a
  test.
- **The memory override in the run log** has no test of its own through the
  turn; it takes the same path as the code override, which has one.
- **Anything on a T4, an L4 or an A100, or on Colab.**

Known limits:

- A result record names the commit its checkpoint was trained on. The commit
  of the code that evaluated it is neither recorded nor compared.
- The acceptance comparison requires one evaluation precision across the
  runs. It does not require one GPU type for the evaluations; the written
  steps of piece 4 must.
- A segment that trains no step still writes and uploads a full checkpoint at
  the step it resumed from, under its own epoch.

- A turn whose release fails leaves the baton held and says so. If the cause
  is a LATEST or run log that cannot be read, `enos relay release` fails the
  same way until someone repairs the object in the store.
- The comparison of two commits needs both in the local clone. A shallow
  clone, or a checkpoint from a commit that was never pushed, is refused as a
  code change.
- `enos relay accept` trusts the store. It checks that the runs fit
  together, not that anyone ran them where the run log says.
- Evaluating in the middle of a run writes a record and keeps no checkpoint.
  The record can outlive the checkpoint it names.

## Related Docs

- [SRS](../SRS.md): Relay requirements; Data and interfaces.
- [Traceability](../TRACEABILITY.md).
- [Relay piece 1](2026-12-02-relay-storage-and-checkpoints.md).
- [Relay piece 2](2026-12-02-relay-baton-and-run-log.md).
