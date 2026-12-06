# Running gate G0, the shape probe

G0 is the first contact with a GPU. It has no pass line. Its job is to
replace estimates with measurements before any training run: what fits on the
card, how fast each shape trains, and how a step's time divides between the
model and the optimizer.

**Steps 1 to 3 ran on Colab on 5 December 2026,** in the owner's session:
the smoke run on a free T4, the purchase, and the full plan on an L4, with
no error. **Step 4, the A100, ran at 21:21 UTC the same day,** with no
error: Colab had given no A100 when one was asked for, and then connected one
when an L4 was asked for. Before that, the reduced plan had run on the
"G4 GPU", a 96 GB card. What was measured is in
[the G0 report](implementations/2026-12-05-g0-report.md),
[its addendum on the G4](implementations/2026-12-05-g0-g4-session.md) and
[its addendum on the A100](implementations/2026-12-06-g0-a100-session.md). The times and
units below are still the estimates made before that run, except where a
line says measured. If a step fails, the cell's printed output is what to
send back.

**Five things those runs taught. Do them in every session.**

1. **After connecting, read the GPU's memory in the Resources panel before
   *Run all*.** Colab once connected an L4 (22.5 GB) when the A100 (40 GB)
   was the saved type. When a card is not available Colab waits five to
   eight minutes, connects an L4, and shows a notice: "The selected GPU
   type was not available. You are now connected to a L4." It also
   rewrites the notebook's runtime type to L4, so choose the card again
   before the next request. The L4 it connects is charged from that
   moment: end it at once. It is not always an L4: once, when the type
   was changed to L4 while a request for a G4 was pending, it connected
   an A100, at about 9.59 units an hour.
2. **After every session, open *Runtime → Manage sessions* and see that it
   says "No active sessions".** Changing the runtime type did not end the
   L4 session, and it went on charging until it was ended there by hand.
3. **After editing the settings cell, read the whole cell again.** An edit
   by keystrokes once left it garbled.
4. **Close the Colab tab when no session should be running, and do not
   click *Reconnect* to see what happens.** One such click connected an
   L4 that cost 2.27 units before anyone looked.
5. **A card the probe has no plan for** stops it with a message. To
   measure such a card, add ` --grid reduced` to the end of the
   `!enos probe` line. The G4 was measured that way.

The notebook is `notebooks/g0_probe.ipynb`. One cell runs everything, with one
command, `enos probe`.

## What the probe does

**Part A, the first contact** (L4 only). It records what the runtime is. It
trains the G1-shaped model (depth 12, 277.9M parameters, the `bench` config)
on one fixed batch of 8 sequences for 50 optimizer steps, with Muon and AdamW
as a run has them, and checks that the loss is finite and falls. It saves a
checkpoint through the real checkpoint code to a folder on Colab's disk, loads
it in a new process, and checks that the loss on the same batch is identical,
bit for bit. It records the checkpoint's size and save time.

**Part B, the grid.** Random tokens, no dataset. Each configuration runs in a
process of its own: the real model, two or more warm-up steps that allocate
the optimizer state, then timed whole optimizer steps at an effective batch of
32 sequences. For each shape the micro-batch rises through 1, 2, 4, 8, 16 and
32 and stops at the first that does not fit.

| Card | Shapes, in the order they run |
| --- | --- |
| L4 | Depth 24 at contexts 2,048 and 1,024; the G1 shape (depth 12, GPT-2 vocabulary); the G2 shape (depth 16, GPT-2 vocabulary); then depths 20, 22, 16 and 12 at both contexts. Then `torch.compile` on the G1, G2 and depth-24 shapes, and the size and save time of a depth-24 checkpoint |
| A100 | Depths 24 and 12 at both contexts. Then `torch.compile` on depth 24 at 2,048 and depth 12 at 1,024. No Part A and no checkpoint: both are measured once, on the L4 |
| T4, with `SMOKE = True` | Part A in fp16, the smallest grid cell, and one cell that cannot fit, so the out-of-memory path meets a real GPU. A trial of the software: nothing it records is a measurement |

Every configuration outside the two G1 and G2 rows uses the flagship's
vocabulary of 32,768, so cells differ in shape only. The depth-24 checkpoint
is written at context 1,024: the model has no table of positions, so its
parameters are the same at both contexts (931,135,494, counted by the tests),
and the shorter context needs less memory for the one step before the save.

After every configuration one line goes to the results file, on Colab's disk
first and then in the store at `probe/g0/results.jsonl`. If the store cannot
be reached the probe goes on, tries the store again a couple of minutes
later, and says at the end whether the store is behind. Each line is one
commit in the store's repository, a few seconds each (estimate, from the
store check of 5 December 2026).

## What stops the probe by itself

| It stops when | What it prints | What to do |
| --- | --- | --- |
| The next configuration could pass the session's time target: 60 minutes on the L4, 20 on the A100 | `STOPPED EARLY`, and the configurations not reached | Send the file back. Gate shapes ran first, so what is missing matters least. Do not run again before we have looked |
| The next configuration could take G0 as a whole past 8 compute units | `STOPPED EARLY`, with the units counted | Stop and report, as the task says |
| Part A is not in order on the L4 | `the first contact was not in order. The grid was not run` | Send the output back. To run the grid regardless, which is your decision, add ` --past-first-contact` by hand to the end of the `!enos probe` line in the notebook: no setting does it |
| Three configurations in a row end in an error | `3 tasks in a row ended in an error` | Send the output back |
| The card has no native bf16 (a T4) and `SMOKE` is False | `nothing else runs` | If neither the L4 nor the A100 can be selected, stop here and report it |

The unit count is the command's own: the time it has run, times the rate you
entered, plus what earlier sessions recorded. It leaves out the time the
runtime was connected before and after the command. `UNITS_SPENT` in the
notebook gives it the figure from Colab's balance, and it uses the larger of
the two. **Colab's balance is the real figure.**

## The steps

Times and units are estimates. No GPU speed is known before this runs. The
unit rates are third-party figures from the decision record of 5 December
2026: 1.7 to 1.94 units an hour for an L4, 5.3 to 7 for an A100. **The L4's
rate on the owner's account was about 2.73 units an hour** (measured: read
from Colab's Resources panel, 5 December 2026), and its session cost 1.80
units by the balance, for 33.7 minutes in the command. The G4's rate was
about 12.35 units an hour, and its session cost about 1.78 units for 7.1
minutes in the command (measured the same way, the same day). The A100's
rate was about 9.59 units an hour, and its session cost 2.81 units by the
balance, for 10.5 minutes in the command (measured the same way, from
21:15 to 21:36 UTC the same day).

| Step | What | Expected time | Expected units |
| --- | --- | --- | --- |
| 0 | The probe's code is where the notebook looks for it | — | 0 |
| 1 | Smoke run on a free T4 | 10 to 20 minutes (estimate) | 0 (a free runtime) |
| 2 | Buy the first pack, and check that the L4 and the A100 can be selected | a few minutes | 0 spent; 100 bought |
| 3 | The probe on the L4 | up to 60 minutes in the command (its own limit), plus about 5 for the install (estimate) | 1.8 to 2.1 (estimate: 65 minutes at the third-party rate) |
| 4 | The probe on the A100 | up to 20 minutes in the command, plus about 5 for the install (estimate) | 2.2 to 2.9 (estimate: 25 minutes at the third-party rate) |
| 5 | Send the results back | — | 0 |
| | **G0 in total** | about 1.5 hours of paid GPU time (plan) | 4.0 to 5.0 (estimate), against the limit of 8 |

### Step 0: the code

The notebook checks out `REVISION`, which is `main`. The probe is on `main`
since 5 December 2026, so the setting stays as it is.

### Step 1: the smoke run on a free T4

*Added on 6 December 2026: the T4 was free when this step ran, because the
account had no balance. With a balance Colab charges a T4 too, about 1.32
units an hour (seen once, 6 December 2026).*

Before any unit is spent. It shows that the install works on Colab and that
the probe's code runs on a GPU at all.

1. Open `notebooks/g0_probe.ipynb` in Colab: *File → Open notebook → GitHub*.
2. *Runtime → Change runtime type*: T4.
3. Add the secret `HF_TOKEN` under the key icon in the left bar, if this
   notebook does not have it yet, and allow the notebook to read it. A secret
   cannot be renamed: create it with exactly that name.
4. In the settings cell: `EXPECT_GPU = "T4"`, `ACCOUNT_LABEL` (a label such
   as `owner`, never an email address), `SMOKE = True`, and leave
   `BURN_RATE = 0.0`.
5. *Runtime → Run all*.

What it should print, in order:

- the install's lines, ending with `python 3.12.…`, `torch 2.10.0+…` and
  `GPU Tesla T4`, and then `Python 3.12.…` from the line after the install;
- `plan smoke: smoke, bf16`;
- a `first_contact/bench` line and a `reload/bench` line;
- `fits` for `cell/d12-c1024-v32768-b32-m1-plain`;
- `no fit` for `cell/d24-c2048-v32768-b32-m32-plain`;
- `This was a trial of the software. It measured nothing about a GPU.`

What it has to show before a unit is bought:

| Shown by | What |
| --- | --- |
| The install's own lines | uv fetches a Python 3.12 on Colab, the lock file's PyTorch sees the GPU, and how long the install takes |
| `Python 3.12` after the install, and any `enos` line running | The PATH lines make `!enos` run from `.venv` |
| The `fits` line | The probe trains a real shape on a GPU, reads its memory and times its step |
| The `no fit` line | Running out of memory on a real GPU is recorded as a result, and the session goes on |

**An `ERROR` line, or an install that fails, holds the purchase:** send the
output back first. A first contact that is `failed`, or a reload that is
`differs`, on the T4 alone does not hold it: the T4 computes in fp16, which
no gate run uses. It is recorded and we look at it.

Then *Runtime → Disconnect and delete runtime*.

### Step 2: the first pack

Purchase step (a) of the decision record: one Pay As You Go pack of 100
units. Then open *Runtime → Change runtime type* and see whether the **L4**
and the **A100** can be selected.

**If neither can be selected, stop. Nothing else runs.** Report what the
dialog shows. If only one can be selected, run that one and report the other.

### Step 3: the L4

1. *Runtime → Change runtime type*: L4.
2. Write down the **balance** of compute units and the **usage rate** Colab
   shows (*Resources*, in the top-right menu).
3. In the settings cell: `EXPECT_GPU = "L4"`, `SMOKE = False`, `BURN_RATE =`
   the usage rate, `UNITS_SPENT = 0.0`. The cell stops the notebook if the
   runtime's card is not the one named.
4. *Runtime → Run all*. Leave the tab open.
5. When the last cell has finished: write down the balance again. The last
   cell downloads `results.jsonl`.
6. *Runtime → Disconnect and delete runtime*, so no more units are spent.

If the session ends before the probe does (Colab disconnects, the tab
closes): connect an L4 again and run all. What is recorded is skipped. Give
`UNITS_SPENT` the units gone so far: the balance from point 2 minus the
balance now.

### Step 4: the A100

1. *Runtime → Change runtime type*: A100.
2. Write down the balance and the usage rate.
3. In the settings cell: `EXPECT_GPU = "A100"`, `BURN_RATE =` the A100's
   usage rate, and `UNITS_SPENT =` the balance before step 3 minus the
   balance now.
4. *Runtime → Run all*.
5. Write down the balance again, keep the downloaded file, and *Disconnect
   and delete runtime*.

### Step 5: what to send back

1. **The results file**, `results.jsonl`, from the last session. It holds
   every session's lines, the T4's included, as long as the store took them.
   If the summary printed `THE STORE IS BEHIND`, send the file of each
   session.
2. **Balances and rates,** which only Colab knows:

   | Session | GPU | Balance before | Balance after | Usage rate shown |
   | --- | --- | --- | --- | --- |
   | Smoke | T4 | — | — | none (free) |
   | L4 | | | | |
   | A100 | | | | |

3. **Whether the L4 and the A100 could be selected** after the purchase, and
   what the dialog showed.
4. **How long the install cell took** on each runtime, if Colab shows it.
5. **The printed output of any cell that failed** before the probe started.
   The results file cannot hold that. Leave out any line that shows an
   account name or an email address.

Do not commit the results file or a notebook with outputs. Never use *Save in
GitHub*.

## Reading the output

One line for each configuration, as it finishes:

```
fits      cell/d24-c1024-v32768-b32-m2-plain: peak … GiB allocated, … GiB reserved; … tokens/s; optimizer …% of a step (… s)
no fit    cell/d24-c1024-v32768-b32-m4-plain: out of memory in warmup
ERROR     cell/…: the process ended with code 1 and no result …
recorded  cell/…: fits
```

| Line | Meaning |
| --- | --- |
| `fits` | The shape trained its timed steps at this micro-batch. The numbers are in the results file |
| `no fit` | PyTorch raised its out-of-memory error. A result: nothing larger in that row is tried, and a rerun does not repeat it |
| `ERROR` | The process ended without a result. Not a result: nothing larger in that row is tried, and a rerun tries this configuration again. `(looks like out of memory)` is a hint read from the error's text, never a verdict |
| `recorded` | The results file already holds this configuration for this card, so it was skipped |

A key reads `cell/d<depth>-c<context>-v<vocabulary>-b<effective batch>-m<micro-batch>-plain` or `-compiled`.

## The results file

One JSON object a line. A `session` line for each run of the command holds
what the runtime is: the GPU's name and memory, the PyTorch, CUDA and Python
versions, and whether bf16 is native. Every other line is one configuration:

| Field | Meaning |
| --- | --- |
| `kind`, `key`, `status` | What ran and how it ended: `fits`, `does_not_fit`, `ok`, `differs`, `failed` or `error` |
| `measurement` | True only for a line measured on a GPU by a plan that measures. False for a smoke run and for a CPU |
| `gpu_type`, `gpu_name`, `torch_version`, `code_commit`, `date` | Where and when it was measured, and with which code |
| `account`, `burn_rate` | The label and the usage rate you entered |
| `precision`, `plan`, `purpose` | bf16 or fp32; `full`, `reduced`, `smoke` or `tiny`; `measure`, `smoke` or `tiny` |
| `session_seconds`, `seconds` | Time since the command started, and the time this configuration took |
| `task` | Exactly what was asked: shape, batch, micro-batch, timing |
| `result` | What was measured. For a cell: `peak_allocated_bytes`, `peak_reserved_bytes`, `estimate_bytes` (the project's own memory estimate, in four parts and in total), `tokens_per_second`, `forward_backward_seconds_per_step`, `optimizer_seconds_per_step`, `optimizer_share_of_step`, `timed_steps`, `warmup_step_seconds`, `parameters` |

The reload's status follows one comparison: the loss on the same batch,
forward only, against the saved one, bit for bit. The losses of two steps
trained after the load are reported beside it (`losses_after_identical`) and
do not decide the status: a trained step on a GPU is not known to repeat bit
for bit, so a difference there is for us to judge.

## Running it without the notebook

From a clone with the project installed:

```bash
enos probe --plan --grid full
```

prints the L4's plan and runs nothing. On a CPU,

```bash
enos probe --account owner --store local/probe-store --simulate-oom-from 4
```

runs the whole harness with tiny shapes: every task in its own process, a
simulated out-of-memory error at micro-batch 4, and a results file. It took
1 minute 15 seconds (measured once, on a Windows laptop's CPU, PyTorch
2.10.0+cpu, 5 December 2026), most of it starting ten Python processes. Run
it twice to see the resume. It measures nothing about a GPU.

Options: `--smoke`; `--grid full|reduced|smoke|tiny` to name a plan instead
of letting the card decide; `--minutes` and `--max-units` for the two limits;
`--units-spent`; `--redo` to run everything again; `--past-first-contact`;
`--name` for a second probe with its own results file.

## What G0 does not measure

- The data loader. Cells read random tokens made on the CPU, and the time to
  make them is inside the forward-and-backward figure.
- A loss curve on real data. Part A's loss falls on one batch it has
  memorised.
- Stability over a long run, and anything thermal or about a session's length.
- Validation, checkpoint upload to the real store, and the relay.
- Anything on a T4 that counts: the smoke run is a trial of the software.
- Whether a number repeats. Each configuration is measured once.
