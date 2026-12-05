# Gate G0: the shape probe

5 December 2026 · FR-BEN-06 to FR-BEN-11, with FR-TRN-01 and FR-TRN-03 for
the trainer's two hooks · commit `922a2e1` (the hooks) and those that follow
it on the branch `g0-probe` (the probe; the notebook and the run sheet; this
document and a note added to it)

**Everything here ran on a CPU with tiny shapes.** That validates the harness
only: its fields, its resume and its out-of-memory path, with a simulated
error. It validates no number about a GPU. Nothing has run on Colab, on a T4,
an L4 or an A100. No gate is passed and no performance is known.

## Problem / Motivation

Every figure the plan rests on is an estimate: what fits on an L4, how many
tokens a second the flagship trains, what share of a step Muon costs, how
large a depth-24 checkpoint is. The owner decided on 5 December 2026 that the
first work on a paid GPU measures those, and that this measurement is gate G0
(decisions 7 and 9 of the decision record). The owner's task of the same day
gave the probe its two parts, its grid, its limits and what the harness must
do.

A bug found on Colab costs units. So the probe had to be provable on a CPU
first, as far as a CPU can prove anything: that every field is written, that
a rerun skips what is recorded, and that running out of memory is recorded as
a result and does not end the session.

## What Changed

| File | Change |
| --- | --- |
| `src/cassandra_enos/probe/plan.py` | New. The plans as data: full (L4), reduced (A100), smoke (any GPU) and tiny (CPU); the config of a cell; the tasks handed to child processes. Imports no PyTorch. |
| `src/cassandra_enos/probe/worker.py` | New. One task in one process: the environment, a grid cell, the first contact, the reload, the checkpoint. Also the entry point of the child process. |
| `src/cassandra_enos/probe/results.py` | New. The results file: a line is written to local disk, then added to the store's copy by a conditional put. Decides what a rerun skips. |
| `src/cassandra_enos/probe/harness.py` | New. One session: reads the results, asks a child what the runtime is, picks the plan, walks it, keeps the two budgets, prints the summary. Imports no PyTorch. |
| `src/cassandra_enos/cli.py` | The `enos probe` command. |
| `src/cassandra_enos/trainer.py`, `run.py`, `data/stream.py`, `data/synthetic.py` | In commit `922a2e1`: an injectable token stream, an optional step timer, and `prepare_synthetic`, a setup with no dataset. |
| `notebooks/g0_probe.ipynb` | New. A settings cell, one cell that runs everything, and a cell that downloads the results file. |
| `notebooks/g0_benchmark.ipynb`, `docs/G0_BENCHMARK.md` | A line saying they are no longer gate G0. |
| `docs/G0_PROBE.md` | New. The run sheet: the steps on Colab, the expected time and units of each, and what to send back. |
| `docs/SRS.md` | FR-BEN-06 to 11; FR-BEN's introduction and FR-BEN-05; the G0 rows of the gate workflow, the gate acceptance table and the roadmap mapping; the `probe` command; the probe's results as a data item; FR-ABL-06; R-6. |
| `docs/ROADMAP.md` | The G0 row of the gates table, step 1, and one sentence of the open questions. |
| `docs/TRACEABILITY.md` | Rows for FR-BEN-06 to 11; FR-BEN-05 reworded. |
| `tests/test_probe_plan.py`, `test_probe_worker.py`, `test_probe_results.py`, `test_probe_harness.py`, `tests/test_colab.py` | New tests, and the notebook's. |
| `CLAUDE.md` | The decisions of this piece and where the work stands. |

## Implementation Approach

**Four modules, split by what they may touch.** `plan` describes; it builds
no model and imports no PyTorch, so a plan can be printed and tested anywhere.
`worker` does one task and is the only module that touches the GPU. `results`
owns the file. `harness` is the parent process. It imports no PyTorch (tested) and asks a
child what the card is, so it never initialises CUDA and no memory of the
parent's sits on the card while a child measures it. The `enos` command
around it does import PyTorch, as every command does; importing is not
initialising, but that the parent holds no GPU memory has not been seen on
a GPU.

**One process per configuration.** The harness starts

```
python -m cassandra_enos.probe.worker --task <file> --result <file> --scratch <folder>
```

for every task and reads the result file. A configuration therefore meets an
empty GPU, and nothing one leaves behind (fragmented memory, a compiled
graph, a poisoned CUDA context after an error) can reach the next. A child
that ends with a non-zero code, with no result file, or after the time limit
(20 minutes a task) is an error.

**The one trainer.** A cell is `Trainer(setup, stream_factory=…,
step_timer=…)`, the same class a run uses. `cell_config` builds a config in
code that sets only the shape, the vocabulary, the batch and the precision;
the optimizer, the schedule and every model switch are the defaults the gate
configs use, and a test compares them with `g1.toml` and `g2.toml`. The
config is provisional and names no dataset, so `prepare_run` refuses it and
nothing made from it can be published as a run.

**Contracts.**

- `plan.build_plan(mode) -> Plan`. Pure. Rows are in the order they run.
- `plan.mode_for_card(gpu_type, smoke=, native_bf16=) -> Mode`. A CPU gets
  `tiny`, an L4 `full`, an A100 `reduced`; any GPU gets `smoke` when asked. A
  card without native bf16 raises unless it is a smoke run.
- `worker.run_task(task, scratch, context) -> dict`. Does one task in this
  process. Returns a result with a `status`. Catches one exception only,
  `torch.OutOfMemoryError`, and turns it into `does_not_fit`; everything else
  propagates. Side effects: files under `scratch`.
- `worker.cell`: build, warm up, time. Relies on the trainer calling the
  timer once per finished optimizer step.
- `worker.first_contact` and `worker.reload`: the same setup built twice, in
  two processes. The first trains, measures the loss on the fixed batch
  forward-only, publishes a checkpoint to a `LocalFolderStorage` under
  `scratch`, then trains two more steps. The second loads that checkpoint,
  measures the same loss, trains the same two steps.
- `results.ResultsFile.append(line)`: never raises for the store. Writes the
  line to the local file, then tries to bring the store's copy up to date.
  `load()` does raise if the store cannot be read: a probe that cannot know
  what is recorded would repeat paid work.
- `results.done_tasks(lines, gpu_type=, purpose=, precision=)`: the tasks a
  rerun skips. The newest line of a task decides; `error` and `failed` are
  tried again.
- `harness.run_probe(storage, options, runner=, clock=, code=, say=) ->
  ProbeReport`. The runner, the clock and the code state are injected, so the
  real L4 and A100 plans are walked in tests with stand-in children and a
  clock that only moves when told.

**What ends a row.** A micro-batch that does not fit, an error, or a stop.
Nothing larger in that row is tried.

**Part A is one unit.** It is skipped by a rerun only when both of its lines
are recorded. If the first process's line is there and the reload's is not,
both run again: the checkpoint the reload needs was on the disk of a runtime
that may be gone.

**A smoke run and a CPU trial can never pass for a measurement.** Every line
carries `purpose` and `measurement`. `measurement` is true only on a GPU,
under a plan whose purpose is `measure`, for a task that was not simulated. A
rerun matches recorded lines on GPU type, purpose and precision.

## Mathematical / Statistical Details

All arithmetic of the probe, so a figure in the results file can be checked
by hand.

**Tokens per step.** `batch × context`, with `batch` = 32 sequences, the
effective batch of every gate config. The micro-batch `m` only splits it:
`accumulation_steps = batch / m` forward and backward passes, then one
optimizer step.

**Timing.** The trainer reads a clock three times in a step, each time after
`torch.cuda.synchronize()` on a GPU: `t0` before the first micro-batch is
read, `t1` after the last backward pass and after the loss has been copied
to the host, `t2` after both optimizers have stepped and the gradients are
zeroed.

```
forward_backward = t1 − t0        optimizer = t2 − t1
```

`forward_backward` therefore includes making the random tokens on the CPU and
copying them to the GPU. Over the `n` timed steps of a cell:

```
forward_backward_seconds_per_step = mean(forward_backward)
optimizer_seconds_per_step        = mean(optimizer)
optimizer_share_of_step           = optimizer / (forward_backward + optimizer)   (of the means)
tokens_per_second                 = n × batch × context / (T_end − T_warm)
```

`T_warm` and `T_end` are synchronised readings around the timed steps, so
`tokens_per_second` also holds the trainer's bookkeeping between steps, which
the two parts do not.

**How many steps.** Warm-up: 2 steps (3 with `torch.compile`), not timed; the
first allocates the optimizers' state. Timed: at least 3, then more until 8
seconds have passed since the warm-up, and never more than 50. A depth-24
cell is expected to take its 3 steps and stop; a depth-12 cell takes more.
(The expectation is an estimate; no speed is measured.)

**Memory.** `peak_allocated_bytes` is `torch.cuda.max_memory_allocated()` and
`peak_reserved_bytes` is `torch.cuda.max_memory_reserved()`, read in the
child after the timed steps; the counters start at zero because the process
is new. `estimate_bytes` is the project's own estimate (FR-MOD-09) for the
same config: weights, gradients, optimizer state and activations, and their
sum times 1.10. The estimator's error at a point is
`peak_allocated_bytes / estimate_bytes.total − 1`, computed in the G0 report
and not here.

**The first contact.** `loss_falls` is: the mean of the last 5 losses is
below the mean of the first 5, over 50 steps on one batch. The fixed-batch
loss is the mean, in float64, of the forward-only loss of each micro-batch.
It is compared as `float.hex()` text, so "identical" means every bit.

**Units.** With `r` the burn rate entered, in units an hour, and `t` the
seconds since the command started:

```
units_this_session = t × r / 3600
units_before       = max( Σ over earlier sessions of (last session_seconds × its r / 3600),
                          UNITS_SPENT )
```

Before each task, with `a` = the longest task of this session so far, and at
least 60 seconds:

```
stop for time   if  t + a > minutes × 60
stop for units  if  units_before + (t + a) × r / 3600 > max_units
```

This count leaves out the time a runtime was connected outside the command.
It is an estimate. Colab's balance is the measurement.

## Design Decisions

**The owner's, on 5 December 2026.**

| Decision | Answer | Alternatives offered |
| --- | --- | --- |
| The task against the decision record's probe spec | The task supersedes it, in five places | Follow the record's spec |
| Vocabulary | The grid at 32,768, plus the real G1 and G2 shapes | All at 50,257; all at 32,768 |
| Order | Gate shapes first | Smallest first; depth by depth |
| The results file | In the checkpoint store, under a prefix of the probe's own | A local file to download; a file committed to the repository |
| Depth-24 save time | A publish through the checkpoint code to local disk; no upload | An upload to the real store |
| The T4 smoke run | Also runs Part A in fp16 | The install and one cell only |
| Trainer hooks | A token stream and a step timer, both off by default | A second training loop in the probe |
| The SRS and roadmap wording for G0 | Accepted as drafted | Changes to be sent |
| Part A not in order on a paid card | Stop before the grid; `--past-first-contact` goes on | Record and run the grid; stop only for the loss |
| The A100 session | The grid of four shapes and `torch.compile` on two; no Part A, no G1 or G2 rows, no checkpoint. FR-BEN-11 as accepted says three shapes: on the A100 it is two, because G2's depth is not in that grid. The sentence was left as accepted and the difference reported to the owner | Part A there too; no compile; the G1 and G2 rows too |
| The smoke run's cell that cannot fit | Kept | The smallest cell only |

**The engineer's, within the working rules.** Each is a default that one line
changes.

| Decision | Why | Alternative |
| --- | --- | --- |
| The reload's status follows the forward-only loss alone; the two steps trained afterwards are reported and do not decide it | The owner asked for the loss on the same batch. A trained step on a GPU is not known to repeat bit for bit, and CI requires that on a CPU in fp32 only; a difference of one bit there would have stopped a paid session | Both comparisons decide the status |
| Only `torch.OutOfMemoryError` is "does not fit" | Some memory failures arrive as other errors, and so do real bugs. Calling a bug "does not fit" would put a false line in the report. The error line carries a hint, `looks_like_out_of_memory`, read from its text | Match on the error's text |
| A line is written locally before the store is asked, and a store failure does not stop the session | A measured line costs units; a store outage must not lose it | Raise on a store failure |
| During a session one write to the Hugging Face store is retried for 30 seconds, not the relay's five minutes, and after a failure the store is left alone for two minutes | The line is on local disk already, and every second of waiting is paid GPU time. The session's last act is one more try | The store's own five minutes after every configuration |
| An email address in a line is replaced, not refused | The account label is validated. Anything else would be inside an error's text, and the line is worth keeping | Refuse the line |
| Three errors in a row end the session | Units are scarce, and three in a row means something is wrong with the code or the runtime | Go on to the end |
| The time target is a hard stop, with room for one more task | The owner's target is a session under an hour; gate shapes run first, so what is cut matters least | Finish the plan whatever it takes |
| `UNITS_SPENT` and the harness's own count: the larger is used | Each can be too low: the harness leaves out connected time, and a figure typed earlier goes stale | The typed figure replaces the count |
| The depth-24 checkpoint is sized at context 1,024 | The parameters are the same at both contexts (tested), and the shorter context is less likely to run out of memory in the one step before the save | Context 2,048 |
| A compiled cell runs at the largest micro-batch that fitted without `torch.compile`, with 3 warm-up steps | The speed-up is wanted where a run would be | The same micro-batch for all |
| Session ids hold random characters | Found by a test: two sessions started in one second shared an id, and the store's copy dropped the second one's lines as already present | Time and process id |
| The harness's unit count does not read the machine's uptime | A runtime may have been up before it was assigned; a wrong uptime would stop a paid session at once. Uptime is recorded in the session line and decides nothing | Count from the machine's boot |

**Rejected: a second training loop in the probe.** It would measure a loop no
run uses.

## Verification

On Windows 11, Python 3.12.10, PyTorch 2.10.0+cpu, a CPU, tiny shapes
(depth 2, width 64, 155,906 parameters, contexts 64 and 128), 5 December
2026:

```bash
scripts/check.sh          # from Git Bash: lock, format, lint, types, secret scan, tests
uv run pytest tests/test_probe_plan.py tests/test_probe_worker.py \
              tests/test_probe_results.py tests/test_probe_harness.py tests/test_colab.py
uv run enos probe --account owner --store local/probe-store --simulate-oom-from 4
uv run enos probe --plan --grid full
```

What the tests show, all on a CPU:

- **Fields.** Every line of a results file carries the required fields; a
  cell that fits reports every measurement field; with a clock that ticks a
  fixed amount, the two parts of a step and the optimizer's share come out
  exactly as computed above.
- **Resume.** A rerun skips what is recorded, continues after a cut, runs
  Part A again as a whole when only its first line exists, never lets a T4,
  CPU or smoke line stand in for a measurement, and tries an error again.
- **Out of memory.** PyTorch's own error class, raised inside the trainer's
  step by the token stream, is recorded as `does_not_fit`, ends the row, and
  the session goes on. Any other exception is an error.
- **The real plans.** Every config of the full, reduced and smoke plans is
  built and checked against a described L4, A100 and T4 without building a
  model; the real Part A setup is prepared from the `bench` config and its
  fixed batch of 8 × 1,024 tokens is read from the repository's corpus.
- **Real processes.** One test runs the whole command with real child
  processes: ten of them, a checkpoint saved by one and loaded by another,
  the loss identical bit for bit, then the command again with nothing left to
  do.
- **Limits.** The time target, the unit limit, earlier sessions' units, a T4
  refused without `--smoke`, a first contact that is not in order.

**Not verified.**

- Anything on Colab's Linux. Every run by the engineer was on Windows.
  `worker.environment` has lines that only Linux runs (`os.sysconf`,
  `/proc/uptime`). CI on the pull request was the first Linux run, and it
  runs the whole command with real child processes: 832 passed in
  2 minutes 21 seconds (measured once, GitHub's ubuntu-24.04 runner,
  Python 3.12.3, PyTorch 2.10.0+cpu, 5 December 2026). That is a CPU on
  GitHub's runner, not a Colab runtime and not a GPU.
- The split of a step between forward-backward and the optimizer, at any
  resolution that matters. The step timer reads the project's clock, which
  is `time.monotonic`. On Windows with Python 3.12 that clock moves in
  steps of 15.6 ms (read from `time.get_clock_info`, 5 December 2026), so a
  tiny model's optimizer step can read as 0 there, and one cell of the CPU
  trial did report a share of 0%. On Linux the same call is documented to
  use `clock_gettime(CLOCK_MONOTONIC)`; its resolution on Colab was not
  read. The clock was left as it is: it is shared with the relay.
- Anything on a GPU: the readings of `torch.cuda`, the synchronising, a real
  out-of-memory error, bf16 on an L4 or an A100, fp16 with loss scaling on a
  T4. The fp16 path has never executed anywhere.
- Whether a reloaded checkpoint gives the identical loss on a GPU. It does on
  a CPU in fp32.
- `torch.compile` in a cell. The CPU plan has no compiled cell, and the
  `torch.compile` test of the trainer is skipped on this laptop.
- Whether the L4's grid fits in 60 minutes, and the A100's in 20. No speed is
  known.
- The Colab side: the notebook itself, the install on Colab in its present
  form, `HF_TOKEN` in a session, a results file in the real Hugging Face
  store, and what a results file costs in commits there (one commit a line).
- Host memory. A depth-24 model is built on the CPU before it moves to the
  GPU, and a snapshot is a second copy in host memory; whether a Colab
  runtime's host memory holds that is unknown.
- Whether a number repeats. Each configuration is measured once.

## Related Docs

- [The run sheet](../G0_PROBE.md).
- [The decisions of 5 December 2026](2026-12-05-paid-compute-decisions.md):
  decisions 7 and 9, and the probe spec this task superseded.
- [The Python 3.12 environment on Colab](2026-12-05-python-312-on-colab.md):
  the install the notebook's first lines run.
- `docs/SRS.md`, "Benchmark (FR-BEN)", and `docs/TRACEABILITY.md`, rows
  FR-BEN-06 to 11.
- [The benchmark that was G0](../G0_BENCHMARK.md).
