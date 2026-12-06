# The trial of deterministic mode: the smoke run on a T4

6 December 2026 · NFR-01, NFR-02, FR-RLY-16, NFR-12 · code commit
`a3216fd641add499f4cf0a9bc9c6fe5ddb360a77`, no code changed

**A smoke run is a trial of the software. By the probe's own rule none of
its lines is a measurement, and nothing below says that a run on an L4
repeats, in bf16 or at all.** It was ten steps of the acceptance run's model
on a Tesla T4, which computes in fp16, at a micro-batch of 4. It shows that
the trial's code works on a GPU and on the real store, and it shows three
things about Colab that the run sheet had wrong or did not know.

Everything below was seen once, on 6 December 2026 between 09:57 and 10:25
UTC, in the owner's Colab session, on two Tesla T4 runtimes, with PyTorch
2.10.0+cu128. Every time is UTC.

## Problem / Motivation

The run sheet of the trial, `docs/REPEAT_TRIAL.md`, puts a smoke run on a T4
before the two L4 sessions: to learn, for as little as possible, whether
PyTorch refuses an operation of the model in deterministic mode, whether the
trial's checkpoint crosses the real store and leaves it, and whether the
notebook's last cell ends its own runtime. The owner asked for it on
6 December 2026, after merging the trial's pull request.

## What Changed

| File | Change |
| --- | --- |
| `docs/implementations/2026-12-06-deterministic-trial-smoke-run.md` | This record |
| `docs/REPEAT_TRIAL.md` | A T4 is charged on an account with a balance; the last cell ends the runtime; the results file does not reach the browser when it does; the secret on a first run |
| `CLAUDE.md` | Where the work stands |

No code, no config, no notebook and no requirement changed.

## Implementation Approach

**Who did what.** The owner's session and account. An AI session drove
`notebooks/repeat_trial.ipynb`, loaded from `main`, in the app's browser; the
owner answered Colab's dialogs. Settings: `EXPECT_GPU = "T4"`, `SMOKE =
True`, `END_RUNTIME = True`, `ACCOUNT_LABEL = "owner"`, `BURN_RATE = 1.32`,
`MAX_UNITS = 2.0`, the commit above as `REVISION`, and `PART = 1`, then 2.

**The T4 is not free on this account.** The run sheet called the smoke run
free, and so did the AI session when it asked the owner whether to start it.
With a balance on the account Colab shows a usage rate for a T4: about 1.32
units an hour. The session stopped before anything ran and asked again with
the cost; the owner chose to run both parts.

**What ran.**

| Step | What happened |
| --- | --- |
| The T4 | Connected within about half a minute. Panel: 15.0 GB of GPU memory, 12.7 GB of host memory, 112.6 GB of disk, about 1.32 units an hour |
| First *Run all* | The card check printed "This runtime's GPU: Tesla T4". The install built the environment. Then the cell failed: "TimeoutException: Requesting secret HF_TOKEN timed out." Colab's question about the secret was not answered in time. **The last cell did not run and the runtime stayed connected** |
| Second *Run all*, part 1 | The secret was read. 9 tasks, no error, 10.9 minutes in the command. The last cell then ended the runtime: "Not connected to runtime", 0 active sessions |
| *Run all*, part 2 | A new runtime, on another card by the driver's id. 7 tasks, no error, 7.7 minutes in the command. The last cell ended the runtime again |

## Findings

All from a smoke run: a Tesla T4, fp16, ten steps, micro-batch 4.

### 1. PyTorch refused nothing

Every task in deterministic mode ran to its end, in both parts. The listing
run, which warns in place of raising, named one thing:

> Memory Efficient attention defaults to a non-deterministic algorithm. To
> explicitly enable determinism call
> torch.use_deterministic_algorithms(True, warn_only=False).

The command printed this under the heading "operation(s) with no
deterministic form". That heading is wrong for this message, which says
the operation *defaults* to a nondeterministic algorithm, not that it has
no other. The heading is the harness's and is left as it is until the
trial has run, so that the commit under the trial does not move.

So the backward pass of the model's attention is the one place PyTorch
itself calls nondeterministic in normal mode, and in deterministic mode it
has another algorithm for it and did not raise. Whether that holds in bf16
on an L4 is what the L4 sessions are for. `CUBLAS_WORKSPACE_CONFIG=:4096:8`,
which the harness sets for a child, caused no complaint.

### 2. What the comparisons said

| Comparison | Result |
| --- | --- |
| Deterministic mode, twice on one machine | Identical: every loss, and the weights, the optimizers' tensors and the rest of the state at both points |
| Deterministic mode, resumed in a new process | Identical: the state the trainer rebuilt, the forward loss after the load, the losses of the steps after, the state at the end |
| Normal mode, twice on one machine | **Differs**: the losses, the weights, the optimizers' tensors. Of the rest of the state, only the last training loss |
| Forward loss of the loaded checkpoint, each mode, against the run that saved it | Identical, and identical when computed twice in one process. The normal-mode value equals the deterministic one |
| Deterministic mode, from the seed, on the two machines | Identical |
| The checkpoint through the store | Identical in all three parts |
| Deterministic mode, resumed on the second machine from the first one's checkpoint | Identical |
| Forward loss on the two machines, in deterministic mode and in normal mode | Identical in both |

The two sessions ran on two different cards, by `nvidia-smi`'s id, with one
driver (580.82.07), CUDA 12.8 and cuDNN 9.10.2 on both.

- **The comparison can fail, and did where it should:** two normal-mode runs
  of one seed parted on one T4 within ten steps. Their losses were
  identical for four steps and differed from step 5, by 1.9e-6 there and
  by 3.8e-6 at step 10. That is the rehearsal's observation again, on
  another card and in another precision.
- For the first three steps the deterministic and the normal-mode runs gave
  the same losses, to every printed digit.
- **In deterministic mode nothing differed anywhere,** on one T4, across a
  resume, and across two T4s, over ten steps.
- **The random-number state of the GPU** was in a saved state for the first
  time, and "other state rebuilt from the checkpoint" was identical. That
  shows less than it seems: by reading the code, nothing draws from the
  GPU's generator while training, so a new process holds the same state
  with or without the restore. Restoring it is still not shown.
- Deterministic mode trained at 0.91 of the normal mode's speed in the one
  pair of runs that can be set side by side (7,585 against 8,310 tokens a
  second). A smoke run's speed is no measurement.

### 3. The store

The checkpoint went up in 136.3 seconds and came down in 142.9, each figure
covering the transfer and writing the files again on the other side. The
removal took 1.3 seconds: five objects in one commit, and then the squash
ran (`compacted: true` in the results file). Both transfers ran through the
checkpoint code a relay uses, on the real repository, for the first time
with a checkpoint of this model. Its size was not read here; it measured
2.79 GiB on 5 December 2026.

**What the store counts.** After the deletion the store reported
2,995,338,260 bytes, and the same straight after the squash. The figure is
the sum of the large files the Hub lists for the repository, the same count
the store check printed on 5 December 2026. That is the
size of one checkpoint of this model, so two things follow, each seen
once:

- the trial's deleted checkpoint is still counted straight after a squash,
  as the store check's files were on 5 December 2026. Hugging Face says the
  figure can take 36 hours to fall;
- the 0.60 GiB that the store check left on 5 December 2026 is no longer in
  the figure. So what a squash frees does leave the count, within a day.
  That was an open question for the quota.

### 4. The notebook's end

- **`runtime.unassign()` works.** Both times the last cell ended the
  runtime, and the panel showed 0 active sessions within seconds.
- **The results file does not reach the browser when it does.** The cell
  before it printed `Downloading "results.jsonl":` and the runtime was gone
  before the file was. Nothing arrived in the downloads folder. The file is
  in the store, where an AI session cannot read it.
- **A cell that fails before the last one leaves the runtime connected.**
  It happened on the first *Run all*, at the secret. The run sheet says so;
  it is now seen.

### 5. Units

| Reading | Balance |
| --- | --- |
| Before, with the T4 just connected | 84.31 |
| After part 1's runtime ended | 84.1 |
| After part 2's runtime ended, read within seconds; it may still settle | 83.81 |

The smoke run cost 0.50 units in all. The command's own count was 0.41, for
18.6 minutes in the command at 1.32 an hour; the rest is the time before and
after it, and the first *Run all* that stopped at the secret.

## Mathematical / Statistical Details

None. Every comparison is equality of bits, as the trial's implementation
document defines it. Ten steps were compared, with the state hashed at step
5 and at step 10.

## Design Decisions

| Decision during the run | Who |
| --- | --- |
| To run both smoke parts although the T4 costs 1.32 units an hour | The owner, 6 December 2026, from four options, asked again once the cost was seen |
| To enter 1.32 as the burn rate, not the 0.0 a free runtime would have | The engineer: the unit limit and every line then carry the real rate |
| To run all a second time after the secret timed out | The engineer: the secret's panel showed the notebook had access |

What the smoke run leaves for the owner:

- **The results file.** With `END_RUNTIME` on it does not reach the
  browser. The owner decided on 6 December 2026 to fetch it from the
  store's page, and did so for this run; the notebook is fixed in the next
  piece.
- **The L4 sessions,** about 1.3 units for the two (estimate). Nothing in
  the smoke run speaks against running them as the run sheet says.

## Verification

- **The figures and the comparisons** are from the command's printed output,
  read from the page as each part ran, and from the results file, which the
  owner fetched from the store's page afterwards: 29 lines (2 sessions, 16
  tasks, 11 comparisons), every line a smoke run's and none a measurement,
  no email address and no token in it. SHA-256
  `6cfc47f44107bd533e4758abde15231789b8ec9bdd5a6e52cec53d6812e691cb`. It
  agrees with the printed output.
- **The balances and the rate** were read from Colab's Resources panel.
- **That no session was left:** the panel showed 0 active sessions after
  each part, and the tab was closed.
- **That the checkpoint left the store** rests on the removal task's line:
  five objects removed, then squashed. Nobody has looked at the
  repository's page.

**Not shown by a smoke run:** anything in bf16 or on an L4; more than ten
steps; whether deterministic mode holds at the acceptance run's micro-batch
of 8; `torch.compile`.

## Related Docs

- [The run sheet](../REPEAT_TRIAL.md)
- [The trial's implementation document](2026-12-06-deterministic-mode-trial.md)
- [The rehearsal's first try](2026-12-06-relay-rehearsal-first-try.md), whose
  two runs of one seed this trial follows up
