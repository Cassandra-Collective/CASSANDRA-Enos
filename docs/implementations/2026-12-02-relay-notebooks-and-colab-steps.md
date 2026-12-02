# Relay piece 4: the relay notebooks and the steps for the real acceptance test

2 December 2026 · FR-RLY-09, 16, 17, FR-EVL-06, NFR-03, 05, 07, 12 · milestone 4, piece 4 of 5

## Problem / Motivation

Piece 3 gave a member commands. On Colab a member works in a notebook, and
the real relay acceptance test is something four people do across several
sessions and two GPU types. Without a notebook that cannot be mistyped and
steps that say who runs what, on which GPU, in which order, the test would be
run differently each time and its record would not mean what it says.

An AI session cannot run any of this. The job here was to make the test
runnable and to say exactly how to run it. Nothing in this piece has been
opened on Colab.

## What Changed

| File | Change |
| --- | --- |
| `configs/accept.toml` | New. The acceptance run: the benchmark model on the synthetic corpus, bf16, no mixing of precisions, no gate |
| `notebooks/relay_turn.ipynb` | New. One turn and nothing else |
| `notebooks/relay_acceptance.ipynb` | New. A member's part of the acceptance test, chosen by one setting |
| `docs/RELAY_TURN.md` | New. How to take a turn and what to do when something goes wrong |
| `docs/RELAY_ACCEPTANCE.md` | New. The written steps for the real test, its rehearsal, and how to read its result |
| `registry/relay_acceptance/README.md` | New. Where acceptance records are committed, and what the gate-run guard asks of them |
| `src/cassandra_enos/relay/resume.py` | Only the PyTorch release is compared; the build tag does not count |
| `src/cassandra_enos/provenance.py` | `result_code_differs`: one definition of a code change, which reads `pyproject.toml` for what it installs and builds |
| `src/cassandra_enos/eval/run_eval.py`, `eval/record.py` | A result record names the commit that evaluated. Evaluation refuses code that differs from the training code |
| `src/cassandra_enos/relay/acceptance.py` | Runs evaluated on different GPU types are not compared. The record says when one seed run twice differs by more than five seeds do |
| `src/cassandra_enos/cli.py` | `enos eval val-loss --allow-code-change`; `enos relay accept` prints the device and the noise warning |
| `pyproject.toml` | The linter allows long lines in notebooks, where a command is one line |
| `tests/test_colab.py` | The two notebooks and the `accept` config |
| `tests/test_acceptance.py`, `test_eval_run.py`, `test_turn.py`, `test_config.py` | The build tag, the evaluating commit, one device for all evaluations, committed records can be read |
| `docs/SRS.md`, `docs/TRACEABILITY.md`, `CLAUDE.md`, `README.md` | Requirements as decided, the status of each, the decisions, where the notebooks are |

## Implementation Approach

### The acceptance config (`configs/accept.toml`)

The depth-12 model of the G0 benchmark (277.9M parameters, context 1,024,
GPT-2 vocabulary) on the synthetic corpus, so nothing is downloaded.

- **bf16, and mixing precisions not allowed.** An L4 and an A100 then train
  exactly this config, with one config hash. A T4 has no native bf16 and is
  refused, which is what the owner chose for the mixed relay.
- **No gate.** The acceptance test is what lets gate runs start, so it cannot
  itself need the guard.
- **1,200 steps (proposed).** Meant to take about ten minutes on an L4. It is
  a guess: nobody has measured an L4. Four relay segments of 300.
- **A checkpoint every 3 minutes (proposed).** At the default of 25, a
  ten-minute run would write only its last checkpoint. With 3, periodic
  saves, heartbeats and retention all happen on the real store during the
  test.

### The turn notebook (`notebooks/relay_turn.ipynb`)

A settings cell, then four steps: get the code and install it, show the
baton, train, show the baton and the run log. It follows the form of the G0
notebook: the same clone and install cell, the same checks on the settings.

It runs one training command and no other command that changes anything. It
passes no override: a member who needs one types the command, on purpose.
One setting, `TAKEOVER`, adds `--takeover`. The store is named once, with
`%env ENOS_STORE=`, and every command reads it. After the install it prints
`git status --porcelain`, because training refuses uncommitted code and
nobody yet knows whether a Colab checkout is clean after the install.

### The acceptance notebook (`notebooks/relay_acceptance.ipynb`)

One setting, `PART`, chooses a member's job:

| Part | Commands |
| --- | --- |
| `seeds` | `enos train` for `accept-seed0` to `accept-seed4`, then `accept-repeat` |
| `relay` | `enos train --run accept-relay --max-steps 300`, with the status before and after |
| `mixed` | The same for `accept-mixed` |
| `compare` | `enos eval val-loss` for all eight runs, `enos relay accept`, and the record printed |

The first part of every run name is the notebook's `TEST` setting. An
uninterrupted run that was stopped and continued is a relay, and the
comparison refuses it. Nothing deletes a run from the store, so the way to
start a test again is a new name: `TEST = "accept2"` gives eight new runs.
The rehearsal uses `TEST = "rehearsal"`.

Four choices keep a member from spoiling the test:

- **The six uninterrupted runs are done first and alone**, and the notebook
  and the steps both say not to interrupt them.

- **Each part's cell begins with `assert PART == "..."`.** A member on the
  relay part cannot start the six seed runs, even with *Run all*.
- **`REVISION` must be a full 40-character commit hash.** The comparison
  refuses runs trained on different commits, and a branch can move between
  two members' sessions.
- **The record is written outside the checkout.** A file in the repository's
  folder would make the checkout dirty, and the next command would refuse.

Every command is a literal line, not built in a loop, so the tests parse each
one with the real command-line parser.

`REHEARSAL = True` leaves the mixed relay out of the comparison, for the
one-account rehearsal on Colab's own disk.

### The written steps (`docs/RELAY_ACCEPTANCE.md`)

- **Before you start**: the store exists, someone can get an A100, the store
  has room, the rehearsal is done, the step count is set, one commit is agreed.
- **The rehearsal**: one member, one L4, one session, about two hours. It
  answers what nobody knows: free disk, the runtime's PyTorch version, the
  GPU's name as the software sees it, whether the checkout is clean, tokens
  per second, memory, whether the stop button stops a segment cleanly, and
  whether the comparison is informative. The stop button is tried during a
  relay segment, where one more segment does no harm.
- **Set the step count**: the formula, and the three values that change
  together in one commit. A test fails if the notebook and the config disagree.
- **The test**: a table of who runs which part on which GPU in which order.
- **Commit the record**, **reading the result**, **a session that dies**
  (the NFR-05 demonstration, on a run of its own), and **what the test does
  not show**.

### Evaluation names its own code

`evaluate_val_loss` compares the commit the checkpoint was trained on with the
commit that is evaluating, by the same rule a resume uses: the same commit, or
no difference under `src/`, `pyproject.toml` or `uv.lock`. Other code is
refused. With `--allow-code-change` it evaluates, and the record's not-tested
list says which two commits. The record's new field `eval_code_commit` is
filled either way.

### Only the PyTorch release counts

`check_torch_version` compares `2.10.0` with `2.10.0`, whatever follows a `+`.
The installer already ignored the build tag; the two now agree. The full
string is still what the run log records.

## Mathematical / Statistical Details

**The step count.** A step trains 8 sequences of 1,024 tokens, 8,192 tokens.
For a run of about ten minutes at *r* tokens per second:

```
total_steps = r × 600 / 8192, rounded to a multiple of 4
```

At 1,200 steps that corresponds to about 16,400 tokens per second. That
figure is only what the guess implies; it is not a measurement or an estimate
of an L4.

**How often the corpus is seen.** The synthetic training shards hold 96,672
GPT-2 tokens. 1,200 steps read 9.83 million tokens, about 102 passes. The
model memorises the corpus; its loss says nothing about language. The test
compares runs with each other, and for that only the differences between
them matter.

**Is the comparison informative?** The tolerance *T* is the range of five
seeds. The repeat gives *d* = |*v*₀′ − *v*₀|, the difference between two
uninterrupted runs of one seed, which is pure run-to-run noise on a GPU. If
*d* > *T*, noise is larger than the tolerance: a correct relay could fail and
a broken one could pass by chance. The record then sets
`repeat_exceeds_tolerance`, and `enos relay accept` prints a warning. It is
reported and not judged, as the owner decided for the repeat. On a CPU in
fp32, *d* is 0.

**Storage.** A checkpoint of this model was measured on the laptop:
1,060.2 MiB of weights and 1,796.4 MiB of optimizer state, 2.79 GiB together,
which equals the software's arithmetic (1.04 + 1.75 GiB). With two kept for
each of eight runs the test leaves about 45 GiB in the store.

## Design Decisions

Decided by the owner on 2 December 2026, each from a multiple-choice question:

- The real acceptance test runs on the Hugging Face store, after piece 5. The
  notebooks take any store, and a one-account rehearsal on Colab's own disk
  comes first and does not count.
- Nothing is known from Colab yet, so the step count is a stated guess and
  the notebook prints the runtime's PyTorch version.
- Evaluation records its commit and refuses on a code change.
- Two notebooks: one for a turn, one for the acceptance test.
- Only the PyTorch release counts; the build tag does not.
- Only the parts of `pyproject.toml` that decide what is installed and built
  count as a code change: its dependencies, dependency groups, uv settings and
  build system. This piece added a lint rule to that file; under the rule as
  it was, the same edit after the acceptance test would have voided its
  record.

Added by the engineer and accepted by the owner on 2 December 2026, after it
was written. It is now a sentence in a requirement:

- **FR-RLY-16: every run of the test is trained on one commit, and every loss
  is measured on one GPU type.** The first was already what the comparison
  required; the second is new. Losses measured on two GPU types differ for
  reasons that have nothing to do with the relay.

Decided by the engineer within those answers:

- **A checkpoint every 3 minutes in `accept` (proposed).** So the test
  exercises periodic saves on the real store.
- **The noise warning.** The owner chose to report the repeat and not judge
  it. A report nobody reads protects nothing, so the command says in words
  when the comparison cannot be trusted.
- **Literal commands in notebooks, and long lines allowed there.** A member
  can read exactly what will run, and a test can parse it.
- **The NFR-05 demonstration is a run of its own.** Killing a session inside
  the relay would also work, but it would mix a demonstration into the test.
- **No test trains the `accept` config.** One step of it writes 2.79 GiB.
  The tests check that it loads, is ready, fits an L4 by the estimate and
  matches the notebook.
- **The stop button is described as unconfirmed.** The command stops cleanly
  on an interrupt; whether Colab's stop button delivers one, and waits for
  the save, is not known. The notebook and the guide say what to do if the
  cell ends without the baton being freed.
- **A test that mid-run saves change nothing.** The uninterrupted runs save
  every three minutes and the relay segments mostly at their end. The CI
  acceptance test uses a clock that never moves, so it never saved mid-run. A
  turn test now shows a run with frequent saves is bit-identical to one
  without.

## Verification

All on the owner's laptop: Windows 11, CPU only, PyTorch 2.10.0 CPU build,
Python 3.12.10, from Git Bash.

```bash
scripts/check.sh
```

Result: lock check, formatter, linter, type checker and secret scan pass;
581 tests passed and 1 skipped (the `torch.compile` test). 32 are new. The
tests took 119 seconds. On GitHub CI (Linux) the first commit of this piece
passed.

What the tests show about the notebooks, by reading them and never by running
them:

- Both are well formed, carry no output, no token and no email address.
- Every `enos` command in them parses with the real parser, and every
  variable a command uses is set in the notebook.
- The turn notebook has exactly one training command and passes no override.
- The acceptance notebook trains the eight runs the test is made of, with the
  right seeds; evaluates exactly those runs; compares them under the names
  they were trained under; guards each part; and takes a full commit hash.
- Its segment length is a quarter of the config's steps.
- With another `TEST` name every command names another set of eight runs.

**The acceptance model on the laptop.** With two fields overridden so a CPU
could do it in a minute (fp32, one sequence per step), the commands the
notebook uses were run once by hand. The store, scratch and uncommitted-code
options are left out here:

```bash
enos train --config accept --seed 0 --run accept-seed0 --account member-a --burn-rate 0 --hours 1 --max-steps 2 --set train.precision="fp32" --set train.batch_size=1
```

- It claimed, trained two steps, published a checkpoint and released. The
  first loss was 10.82, which is ln(50,257): the model starts from a uniform
  guess over the vocabulary, as it should.
- The checkpoint was 2.79 GiB.
- `enos eval val-loss` then read it back and gave 10.77 over 10,240 tokens.

In bf16 with the config's own batch of 8 the same command did not finish its
first two steps in 12 minutes on this CPU and was stopped. That says only
that bf16 is slow on a CPU.

**Deliberate faults.** Ten were put into the code, the config and the
notebooks one at a time, among them: evaluation with other code not refused,
the build tag counting, two GPU types compared, a part of the notebook with
no guard, the notebook accepting a branch name, a segment that is not a
quarter of the run, the turn notebook passing an override. A test failed for
each.

Not verified:

- **Everything on Colab.** No notebook has been opened there. Unknown: the
  runtime's PyTorch version, whether the installer's commands work there,
  whether the checkout is clean after the install, whether `%env` and `!`
  expand the settings as written, the GPU's name, and whether the stop button
  sends the interrupt the command waits for.
- **The acceptance test itself** (FR-RLY-16, FR-RLY-17). It cannot be run
  until the team's store exists.
- **The `accept` config on a GPU, in bf16, at batch 8.** Whether it fits an
  L4 is an uncalibrated estimate of 13.2 GiB.
- **Whether 1,200 steps is ten minutes.** It is a guess.
- **Whether the test is informative** on a GPU. The rehearsal answers it.
- **The written steps.** They were written from the code, and nobody has
  followed them.
- **Linux, for the last commit of this piece**, until CI has run on it.

Known limits:

- If one of the six uninterrupted runs is interrupted in the real test, all
  eight runs are trained again under a new name. There is no cheaper way.

- The rehearsal cannot include the mixed relay: changing the runtime's GPU
  type discards Colab's disk, and with it the store.
- A member sets `SEGMENT_STEPS` and the config's steps in one commit. A test
  catches a mismatch, but only once the commit is pushed.
- Nothing deletes the acceptance runs from the store afterwards. About 45 GiB
  stays until someone removes it by hand.
- The acceptance record is pasted into GitHub by a member. A test reads every
  committed record, so a broken paste fails CI; a paste of the wrong run's
  record would not.

## Related Docs

- [Taking a relay turn](../RELAY_TURN.md).
- [Running the relay acceptance test](../RELAY_ACCEPTANCE.md).
- [SRS](../SRS.md): Relay requirements; Verification and acceptance.
- [Relay piece 3](2026-12-02-relay-turn-and-commands.md).
- [Running the G0 benchmark](../G0_BENCHMARK.md).
