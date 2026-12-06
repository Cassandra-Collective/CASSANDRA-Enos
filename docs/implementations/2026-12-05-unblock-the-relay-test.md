# Unblocking the relay test after G0

5 December 2026 · FR-MOD-09, NFR-04, FR-RLY-12, FR-RLY-16, FR-RLY-17,
FR-RLY-18, NFR-12 · commits `15da47d`, `97db36a`, `e4c4081`, `45b30aa`,
`29d835f` and the one that adds this document, on the branch
`unblock-relay-test`

**Everything here was run on a CPU**, on a Windows laptop, with the tiny
model or with figures written by hand. Nothing of it has run on a GPU or on
Colab. The measurements it rests on are the shape probe's of 5 December
2026, in [the G0 report](2026-12-05-g0-report.md) and
[its addendum on the G4](2026-12-05-g0-g4-session.md).

## Problem / Motivation

G0 left the project unable to start any gate run, and showed three more
things that had to be dealt with before one.

1. **No gate run could start.** The gate-run guard needed a relay across an
   L4 and an A100, and Colab gave no A100 in five requests.
2. **The memory check passed configurations that ran out of memory.** Four
   depth-24 configurations were inside the card by the estimate and failed
   in their first step, two on the L4 and two on the G4. One was the
   provisional Enos config as it stood.
3. **`torch.compile` was worth 1.3 to 1.9 times the speed** on three cells
   on the L4, and nothing said when a gate run might use it.
4. **Colab connects a card that was not chosen**, and charges for it. On
   5 December 2026 it connected an L4 three times in place of the card
   asked for. Those sessions, and one L4 session that was not ended when
   the card was changed, cost about 2.7 compute units.

The owner consulted an expert, and then decided each point. This piece
builds those decisions. They are listed under Design Decisions with who made
them.

## What Changed

| File | Change |
| --- | --- |
| `src/cassandra_enos/config.py` | `DEFAULT_MEMORY_FACTOR = 1.15` and `train.memory_factor`, not hashed, refused below 1 |
| `src/cassandra_enos/model/sizing.py` | `check_memory` multiplies the estimate by the factor before comparing it with the card |
| `src/cassandra_enos/run.py`, `cli.py` | Pass the config's factor to the check; `enos config show` says the factor it used |
| `src/cassandra_enos/relay/turn.py` | Writes a factor other than the default into the segment's overrides. Passes `compiled` to the baton. Calls the acceptance guard at a run's first segment and at every segment asked to compile, both before the claim |
| `src/cassandra_enos/relay/runlog.py` | A run-log line has `compiled` |
| `src/cassandra_enos/relay/baton.py` | `SegmentStart` and `OpenSegment` carry `compiled`, so the line of a session that died has it |
| `src/cassandra_enos/relay/acceptance.py` | The record holds a compiled run and a compiled relay; the guard has a verdict for plain segments and one for compiled ones; a mixed relay is optional; schema 2 |
| `src/cassandra_enos/cli.py` | `enos relay accept --compiled RUN --compiled-relay RUN`, and the printed verdicts |
| `configs/enos.toml` | Context 2,048 with micro-batch 1, and comments that say where that came from |
| `notebooks/g0_probe.ipynb`, `relay_turn.ipynb`, `relay_acceptance.ipynb` | `EXPECT_GPU` and the card check in the first cell. The acceptance notebook: `MIXED`, `COMPILED`, one more run in `seeds`, a new part `compiled` |
| `registry/card_availability.md` | New. Which card was asked for and which came, starting with 5 December 2026 |
| `registry/relay_acceptance/README.md` | What a record must hold now |
| `docs/SRS.md` | FR-MOD-09, NFR-04, FR-RLY-16, FR-RLY-17, FR-RLY-18 as the owner accepted them; `compiled` in the rows that describe the run log and the baton; one line of "Not verified" |
| `docs/TRACEABILITY.md` | The rows of the same requirements |
| `docs/RELAY_ACCEPTANCE.md`, `docs/RELAY_TURN.md`, `docs/G0_PROBE.md` | The steps for the test without a mixed relay and with the compiled runs; the card check; ending a session; trying a G4 once a session |
| `tests/test_model.py`, `test_config.py`, `test_turn.py`, `test_runlog.py`, `test_baton.py`, `test_acceptance.py`, `test_relay_acceptance.py`, `test_cli.py`, `test_colab.py` | Tests for each change |
| `CLAUDE.md` | The decisions, the rows they make stale, where the work stands, three notes for whoever builds next |

## Implementation Approach

### The memory check (FR-MOD-09)

`check_memory(estimate, device, *, factor, allow_overrun) -> bool` now
compares `estimate.total × factor` with the card's memory. It returns `True`
only when the check was exceeded and the override let it through, as before,
and raises `MemoryEstimateError` otherwise. A factor below 1 raises
`ValueError`: it would be a way round the check that is not the recorded
override.

The factor is `train.memory_factor`, 1.15 by default. It decides whether a
run may start and changes no result, so it is not part of the config hash.
Because a smaller factor lets through what the default refuses, `run_turn`
writes `memory_factor=<value>` into the segment's overrides whenever it is
not the default, and the config refuses a value below 1.

The estimate itself is unchanged. It already carries an allowance of 1.10
inside it, so the card must now hold 1.265 times the bare arithmetic.

The probe's field `estimate_exceeded_card` is this check's answer, so from
this commit on it says whether the check *with its factor* would have
refused. Lines recorded on 5 December 2026 say what the check without a
factor would have done.

### The Enos config (NFR-04)

`configs/enos.toml` has context 2,048 and micro-batch 1. The context length
is part of a run's identity, so the config's hash changed; no run was ever
made from it, and it stays provisional and cannot train.

### `compiled` in the run log (FR-RLY-12)

The acceptance test has to know which segments were trained with
`torch.compile`. `SegmentRecord.compiled` says so. Its value is what the
session asked for (`TurnRequest.compile_model`), not whether a compile
succeeded: it is then known before the session trains, it needs no compiler
in the tests, and it is true for a session that died while compiling.

It travels `TurnRequest` → `SegmentStart` → `OpenSegment` in the baton →
`SegmentRecord`. The step through the baton matters: the line of a session
that died is written by the next holder, from the baton alone. A baton or a
line written before the field existed reads as not compiled.

### The acceptance record and its two verdicts (FR-RLY-16 to 18)

`build_acceptance_record(*, seeds, relay, mixed, repeat, now, compiled=None,
compiled_relay=None, not_tested=())` compares every optional run with the
plain uninterrupted run of the relay's seed, by the same tolerance: the
highest final validation loss among the five seeds minus the lowest.

It refuses, with `AcceptanceError`:

- a seed run, the relay, the mixed relay or the repeat with any segment
  trained with `torch.compile`. The tolerance is measured on those runs and
  must be measured on plain ones;
- a compiled run with any plain segment;
- a compiled run that is not uninterrupted, and a compiled relay with fewer
  than four segments;
- a compiled run of another seed than the relay's.

The record then has two properties:

| Property | True when |
| --- | --- |
| `satisfies_gate_guard` | The relay is within the tolerance, every run trained on a GPU, and the mixed relay is not outside the tolerance. A record without a mixed relay passes |
| `satisfies_compiled_guard` | All of that, and the compiled run and the compiled relay were both run and are both within the tolerance |

`require_acceptance_for_gate(config, code, *, root, code_differs,
compiled=False)` takes the second verdict when `compiled` is true. Its other
conditions are unchanged: the record is committed, and was measured on this
commit or an earlier one with no later change to the code that affects
results. There is no override.

`run_turn` calls it before the claim in two cases: at a run's first segment,
as before, and at every segment asked to train with `torch.compile`. The
second is new. A run may mix compiled and plain segments, so the first
segment's check says nothing about a later compiled one.

A compiled run outside the tolerance does not hold back plain gate runs.
`enos relay accept` prints the two verdicts separately, and its exit code
follows the plain one.

### The card check in the notebooks

The first code cell of each notebook gains a setting, `EXPECT_GPU`, and a
check at its end. The check reads the card's name with `nvidia-smi`, prints
it, and asserts that the setting occurs in it as a whole word, without
regard to case. A runtime with no `nvidia-smi` has no GPU and fails the
check. A failed assertion stops *Run all*, before the install.

It is in the first cell because the point is to find out before the
connection has cost more than seconds. It is written in the notebook, not
imported, because that cell runs before the repository is cloned.

## Mathematical / Statistical Details

**The memory factor.** On 5 December 2026 the probe measured 72 plain
configurations: 49 on an L4 (23,659,151,360 bytes by PyTorch) and 23 on a G4
(101,974,081,536 bytes). 58 fitted and 14 ran out of memory. Write *E* for
the estimate's total and *C* for the card. A rule "refuse when *k* × *E* >
*C*" is right for all 72 exactly when

```
max over the failed of C / E   <   k   ≤   min over the fitted of C / E
```

The largest *C*/*E* among the failed is on the G4, 94.97 / 88.07 = 1.078.
The smallest among the fitted is on the L4, 22.03 / 18.71 = 1.177. So any
*k* from 1.08 to 1.17 separates them, and 1.15 is the owner's choice of the
cautious end. With 1.15 the tightest fit passes by 0.5 GiB and the nearest
failure is refused by 3 GiB.

The rule adopted earlier the same day, 1.06 × *E* + 1 GiB, was right on the
L4's 49 and wrong on the G4: 1.06 × 88.07 + 1 = 94.35 < 94.97. The
estimate's shortfall grows with the micro-batch, so a flat GiB that is
enough on a 22 GiB card is not enough on a 95 GiB one. A factor scales with
the card.

**The tolerance** is unchanged: for final validation losses *v*₀ … *v*₄ of
the five seeds, *t* = max *v* − min *v*. A run *r* of seed 0 is within it
when |*v*ᵣ − *v*₀| ≤ *t*.

**Why the compiled runs are not judged against two plain runs.** The expert
proposed that a compiled run should lie between two plain runs of one seed.
If three runs differ only by harmless noise, each is equally likely to be
the lowest, the middle or the highest, so the third lies between the other
two with probability 1/3. A run that is exactly as good would fail that test
two times in three. Against the range of five seeds the same reasoning gives
(5 − 1)/(5 + 1) = 2/3 for a sixth seed, and more for a run of a seed that is
already among the five, since two runs of one seed are expected to be closer
than two seeds. How much closer is what the repeated run reports.

## Design Decisions

Decided by the owner on 5 December 2026, each from the options named.

| Decision | Alternatives |
| --- | --- |
| The mixed-GPU relay is dropped as a condition for gate runs | Any two bf16 cards; keep the L4 and the A100 |
| It stays in the record as an optional part, and one outside the tolerance fails the record | Optional and never judged; remove it |
| The memory check refuses at 1.15 times the estimate | 1.10; decide after validation is measured. The owner had first adopted 1.06 times plus 1 GiB, which the G4's cells then contradicted |
| The Enos config is context 2,048 with micro-batch 1 | 1,024 with micro-batch 2; leave it until the G4 is measured |
| A compiled run is judged by the acceptance test's own tolerance | The expert's test; no compiled gate runs for now |
| The compile guard is asked at every compiled gate segment, with no override | Only when the run starts; not enforced in code |
| The card check is in the first cell of each notebook | In the commands too; in the commands only |
| The wording of FR-MOD-09, NFR-04 and FR-RLY-16 to 18 | Accepted as drafted |
| The card for G3 is chosen after G1 and G2 | Plan it on the G4 now; plan it on the L4 |
| Background checkpoints and lighter validation come after G1 | Either of them first |

The engineer's, within the working rules:

| Decision | Why | Alternative |
| --- | --- | --- |
| `train.memory_factor` is not hashed, is refused below 1, and is written to the run log when it is not the default | It changes no result, so it is not part of a run's identity; but it can let a run start that would be refused, so it is recorded | Hashed, which would give two runs that differ in nothing two identities |
| `compiled` is what was asked for, and travels in the baton | Known for a session that died, and testable without a compiler | Set after a successful compile |
| The record refuses a plain run with a compiled segment, and the reverse | Otherwise the tolerance could be measured on compiled runs, or a "compiled" relay could be mostly plain | Trust the names of the runs |
| A compiled run outside the tolerance does not fail the command or hold back plain gate runs | The owner's decision ties `torch.compile` to the compiled runs, and plain runs to the relay | One verdict for both |
| The schema of the record is 2, and schema 1 is not read | No record was ever committed | Read both |
| The compiled uninterrupted run is the seventh run of the `seeds` part | One session, one card, no step limit, like the other six | A part of its own |
| The card check matches the setting as a whole word | "L4" must not accept an "L40S" | A substring |
| `registry/card_availability.md` | The owner decided that each session notes whether a G4 connects; the notes need a place that is not a chat | The run log, which has no line for a card that never trained |
| NFR-04's status is "implemented" | The config is now the shape that was measured to fit. The demonstration the requirement asks for, on the card G3 is planned on, is outstanding | "not started" |

## Verification

All on Windows 11, Python 3.12.10, PyTorch 2.10.0+cpu, 5 December 2026.

```bash
bash scripts/check.sh
```

The full check, on the tree this document was committed with: lock, format,
lint, types, secret scan and tests. 861 passed, 2 skipped, in 7 minutes 19
seconds (measured once, on the laptop's CPU). The two skipped tests compile
a model and need a C++ compiler that is not on this laptop's path.

| What | Test |
| --- | --- |
| The memory check agrees with what was measured: the flagship shape at eight combinations of context and micro-batch against the two cards' sizes | `tests/test_model.py::test_the_memory_check_agrees_with_what_was_measured_on_colab` |
| Without the factor the check passes the four that ran out of memory | `::test_the_estimate_alone_would_have_passed_what_ran_out_of_memory` |
| A factor below 1 is refused, and the factor is not in the hash | `::test_a_memory_factor_below_one_is_refused`, `::test_the_memory_factor_is_not_part_of_a_runs_identity` |
| A factor other than the default is in the run log | `tests/test_turn.py::test_a_memory_factor_other_than_the_default_is_written_to_the_run_log` |
| The Enos config is the measured shape and passes the check on an L4 | `tests/test_model.py::test_the_enos_config_is_the_shape_that_was_measured_to_fit_an_l4` |
| `compiled` survives a round trip, reads as false in an old line, and is in the line of a session that died | `tests/test_runlog.py::test_a_line_says_whether_the_segment_was_compiled`, `tests/test_baton.py::test_the_next_holder_writes_the_line_of_a_session_that_died` |
| The two verdicts, at the edge of the tolerance and beyond it | `tests/test_acceptance.py::test_what_lets_a_gate_run_start`, `::test_what_lets_a_gate_run_train_with_torch_compile` |
| Runs that are not what they are given as are refused | `::test_runs_that_cannot_be_compared_are_refused` (eight new cases) |
| The guard on a committed record, plain and compiled | `::test_a_record_without_a_mixed_relay_lets_a_gate_run_start`, `::test_a_compiled_gate_segment_needs_a_record_with_both_compiled_runs` |
| Through the turn: a compiled first segment and a compiled later segment are refused before the claim, and the store is unchanged | `tests/test_turn.py::test_a_gate_run_does_not_start_without_the_acceptance_record` |
| The card check, executed with a stand-in for `nvidia-smi`, against the card names of 5 December 2026 | `tests/test_colab.py::test_a_notebook_stops_when_colab_connected_another_card` |
| The acceptance notebook trains, evaluates and compares exactly its runs, and compiles the two it should | `tests/test_colab.py::test_the_acceptance_notebook_trains_the_runs_the_test_is_made_of` and the tests beside it |
| A compiled run and a compiled relay through `run_turn`, the run log and `accept`, with the model standing in for its compiled form; a relay with one plain segment is refused | `tests/test_relay_acceptance.py::test_the_compiled_runs_go_through_the_turn_the_run_log_and_the_comparison` |
| A real compile through the turn, and a second compiled segment that resumes from the first's checkpoint | `tests/test_turn.py::test_a_compiled_segment_trains_and_the_next_resumes_from_its_checkpoint` (skipped without a compiler) |

**Not verified.**

- Anything on a GPU or on Colab: the notebooks' new cells, the card check
  against a real `nvidia-smi`, a compiled run through the relay, a compiled
  run resumed from a checkpoint.
- A really compiled segment, on this laptop: it has no C++ compiler on its
  path. `tests/test_turn.py::test_a_compiled_segment_trains_and_the_next_resumes_from_its_checkpoint`
  compiles for real and is skipped here. It first ran, and passed, in the
  pull request's CI on Linux, on a CPU with the tiny model. The path a
  compiled segment takes through the turn, the run log and the comparison
  is tested on every platform with the model standing in for its compiled
  form.
- A compiled *gate* segment that is allowed. The refusal is tested at both
  places, and the allowing verdict at the guard, on a committed record.
- Anything on Colab's Linux. The pull request's CI was the first run of this
  piece on Linux: 863 passed and none skipped in 1 minute 56 seconds (measured once, GitHub's
  ubuntu-24.04 runner, Python 3.12.3, PyTorch 2.10.0+cpu, 5 December 2026).
  That is a CPU on GitHub's runner, not a Colab runtime and not a GPU.
- Whether a compiled run really lands within the tolerance. That is what
  the acceptance test on Colab is for.
- That 1.15 is enough with validation running beside training, which was
  not measured, or for shapes and cards outside the 72 configurations.
- That an old baton or run log written by this code is read by older code.
  It is not: the new field is unknown to it. A run is not expected to move
  back to older code.

**Validation and `torch.compile`.** The trainer validates with the plain
model (`Trainer.validate` passes `self.model`), and `enos eval` loads a
plain model too. So a compiled segment compiles once, at its first training
step, and a validation pass causes no second compile. Read in the code; not
timed.

**Left as they are, for the owner.** These lines still describe the plan
before 5 December 2026, and each is a statement of its own, not a
restatement of the five requirements reworded here:

- G0 as a probe on the L4 **and the A100**: the SRS's gate workflow row, its
  gate acceptance row and its traceability row, FR-BEN-07 and FR-BEN-10,
  and the roadmap's G0 row and step 1. No A100 session ran; a G4 session
  did. Whether G0 closes as it is, is the owner's to say. (Added on
  6 December 2026: an A100 session ran after this was written; see
  [the addendum on the A100](2026-12-06-g0-a100-session.md).)
- C-1 (the L4 as the reference, the A100 as the alternative) and NFR-03
  (T4, L4 and A100): the card for G3 is chosen after G2, and the G4 exists.
- A-1 (1.7 to 1.94 units an hour) and the roadmap's unit budget, purchase
  order and hours: the L4's rate was 2.73.
- The roadmap's lines on a 22.5 GB L4 and on the second ablation.

## Related Docs

- [The G0 report](2026-12-05-g0-report.md) and
  [its addendum on the G4](2026-12-05-g0-g4-session.md): the measurements
- [The expert's answer](2026-12-05-expert-answer-after-g0.md), and the four
  cautions added to it
- [The decision record of 5 December 2026](2026-12-05-paid-compute-decisions.md):
  decision 8, which kept the mixed relay and is now withdrawn
- [The relay turn and its commands](2026-12-02-relay-turn-and-commands.md):
  the acceptance record and the guard as first built
- `docs/SRS.md`: FR-MOD-09, NFR-04, FR-RLY-12, FR-RLY-16 to 18;
  `docs/RELAY_ACCEPTANCE.md`; `docs/RELAY_TURN.md`
