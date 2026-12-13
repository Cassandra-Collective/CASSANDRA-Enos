# Running the trial of deterministic mode

**The trial was dropped by the owner on 13 December 2026**, before either L4
session ran. Only its smoke run on two T4s exists. The acceptance test is
built without it: exact checks at each hand-over, and a measured bound for
the first steps after a resume. This sheet is kept as the record of what
the trial would have run.

The trial is not a gate and not a training run. It asks one question before
the relay acceptance test is rebuilt: **can a run on a GPU repeat bit for
bit?** On one machine, after a resume in a new process, and on another machine
in another session.

Why it is asked: on 5 December 2026 (UTC) the rehearsal of the acceptance
test trained seed 0 twice on one L4, and the two runs ended further apart
than five different seeds. A test that compares final losses cannot tell a
broken resume from that. The owner decided on 6 December 2026 that the
acceptance test will rest on exact checks at each hand-over, and that
PyTorch's deterministic mode is tried first: if a GPU run repeats exactly in
that mode, the test on a GPU can be what the test on a CPU already is. See
`docs/implementations/2026-12-06-deterministic-mode-trial.md`.

**Nothing here has run on a GPU.** The trial's code was tried on a CPU with
the tiny model, where every run repeats whatever the mode. Every time and
every unit below is an estimate until a session has run.

## What a session runs

The model, the optimizers and the data are the acceptance run's own: the
`accept` config (depth 12, GPT-2 vocabulary, context 1,024, 8 sequences a
step, bf16) on the repository's corpus, seed 0, read through the data path
every run uses. Each task runs in a new process, so each meets an empty GPU
and PyTorch's switch is set once for it.

| Part 1, the first runtime | What it shows |
| --- | --- |
| `list` | Three steps with warnings in place of errors: every operation PyTorch has no deterministic form for |
| `det-a` | 40 steps in deterministic mode. The whole training state is hashed at step 20 and at step 40, and the state at step 20 is saved as a checkpoint |
| `det-b` | The same again, in a new process |
| `plain-a`, `plain-b` | The same pair without deterministic mode. On a GPU they are expected to differ: that shows the comparison can fail |
| `det-resume` | The checkpoint loaded in a new process, and steps 21 to 40 trained from it |
| `forward-det`, `forward-plain` | The checkpoint loaded, and its loss on the validation tokens, forward only, in each mode |
| `upload` | The checkpoint to the store, through the checkpoint code a relay uses: 2.79 GiB |

| Part 2, a new runtime | What it shows |
| --- | --- |
| `download` | The checkpoint back from the store |
| `list`, `det-a` | The run from the seed again, on this machine |
| `det-resume` | Steps 21 to 40 from the state the first machine saved |
| `forward-det`, `forward-plain` | That state's forward loss on this machine, in each mode |
| `remove` | The checkpoint out of the store, and the store's history squashed |

After the tasks the command sets the results side by side and prints one line
for each comparison: `identical`, `DIFFERS` or `not compared`. "Identical"
means bit for bit: every step's loss as an exact number, and a SHA-256 over
every tensor of the weights and the optimizers and over the rest of the
state.

If PyTorch refuses an operation in deterministic mode, that is a result, not
an error: the task's line says `REFUSED` and names the operation, and a rerun
does not try it again. The rest of the trial still runs: the normal-mode
run's state at step 20 becomes the checkpoint, so the forward loss in normal
mode is still measured on both machines.

A state is compared in three parts: the weights, the optimizers' tensors,
and the rest (the step, the data position, the random-number state, and the
code's commit). Because the commit is in it, **both sessions must run the
same commit**: the notebook takes a full commit hash and no branch, and part 2
refuses to start on another commit than part 1's.

## What each outcome leads to

Written down before anything runs, so the reading is not fitted to the
result.

| What the trial shows | What follows |
| --- | --- |
| PyTorch refuses an operation of the model or of the optimizer | Deterministic mode is not available for this model as it is. The model is not changed to suit it. The acceptance test is built on the exact checks at a hand-over alone, with a measured bound for the steps after a resume |
| A run repeats on one machine and after a resume, and not on the second machine | Bit-identity can test a resume inside one runtime only. A relay crosses runtimes, so the steps after a hand-over still need a bound |
| A run repeats on the second machine too | The acceptance test on a GPU can ask for what the CPU test asks: a relayed run identical to an uninterrupted one, in deterministic mode, in bf16, through the real store. One pair of machines is not every machine: the driver and library versions are recorded with each session |
| The normal-mode forward loss is identical on the two machines | The check of the forward loss after a load, kept on in real runs, may refuse a run when it differs. Until that is seen it only warns (the owner's decision of 6 December 2026) |
| The state the trainer rebuilt from the checkpoint differs from the state that was saved, in any mode | A fault in saving or restoring, not noise: a load involves no arithmetic. The line names the part, and for the rest of the state the fields. It is found and fixed before anything else is built |
| The normal-mode forward loss differs from the deterministic run's value, on one machine | Nothing about a resume. The two modes may use different kernels for the same weights. It only says that a loss from one mode is not to be compared with a loss from the other |
| The normal-mode pair is identical on one machine | Unexpected on a GPU. The rehearsal's difference then has another cause than the kernels, and that is looked for before anything else |
| Both sessions were given the same card | The second session shows less: the command says so. It is run again on another runtime if the units allow |

The trial also prints the speed of both modes, which is what deterministic
mode would cost a test that used it.

## Before the L4: a smoke run on a T4

**The smoke run ran on 6 December 2026,** both parts, with no error; see
`docs/implementations/2026-12-06-deterministic-trial-smoke-run.md`. What it
taught about running a session is in the four points below. It does not
need to be run again before the L4 sessions.

1. **A T4 is not free on an account with a balance.** Colab showed about
   1.32 units an hour for it, and both parts cost 0.50 units. This sheet
   had called it free.
2. **The last cell ends the runtime.** `runtime.unassign()` worked both
   times. `END_RUNTIME = True` can be relied on, within what it covers.
3. **The results file does not reach the browser when the runtime ends
   itself.** The download is asked for and the runtime is gone before the
   file is. It is in the store: fetch `probe/repeat/results.jsonl` from the
   repository's page after the session.
4. **Grant the notebook the secret before *Run all*.** Open the key icon
   on the left and switch on *Notebook access* for `HF_TOKEN`. On the first
   run Colab's question about it timed out, the cell failed, and the last
   cell never ran: the runtime stayed connected.

Both parts run on a T4 with `SMOKE = True`. A T4 computes in
fp16 and the smoke run is ten steps at a smaller micro-batch, so **nothing it
shows is about bf16 or about an L4**, and none of its lines is a measurement.
What it is for:

- which operations PyTorch refuses on CUDA at all;
- that the checkpoint crosses the real store and is removed from it;
- that the results file still arrives in the browser when the last cell
  ends the runtime straight after the download was asked for. It is in the
  store either way;
- that the notebook's last cell ends its own runtime. The call it uses,
  `runtime.unassign()`, was found in a forum post and in no documentation of
  Colab's. **Until it has worked on the T4, do not rely on it:** end each
  paid session by hand at the time given below.

## The steps

| Step | What | Time | Units |
| --- | --- | --- | --- |
| 0 | The trial's code is on `main`, and its commit hash is written down | — | 0 |
| 1 | Smoke run on a T4: part 1, then part 2 on a new runtime. **Done on 6 December 2026** | 10.9 and 7.7 minutes in the command, about 15 and 11 connected | 0.50 by the balance, at about 1.32 an hour |
| 2 | Part 1 on an L4. **Not run:** on 6 December 2026, from 10:41 to 12:43 UTC, eight requests (seven for an L4, one for an A100) each came back as a T4, and on 13 December 2026, from 11:47 to 12:02 UTC, three more gave no L4; see `registry/card_availability.md` | about 15 minutes with the install (estimate) | about 0.7 (estimate, at 2.73 an hour) |
| 3 | Part 2 on an L4, a new runtime | about 12 minutes with the install (estimate) | about 0.6 (estimate) |
| 4 | Send the results file and the balances back | — | 0 |

The command stops by itself before the trial as a whole would pass
`MAX_UNITS`, 2 by default, and before a session would pass 30 minutes in the
command. What it did not reach it runs when the same cell is run again.

### Every session

1. Open `notebooks/repeat_trial.ipynb` in Colab from `main`. **Never use
   *Save in GitHub*.**
2. *Runtime → Change runtime type*: the T4 for step 1, the L4 for steps 2
   and 3. The notebook file names no card, and a freshly loaded notebook
   showed the T4: choose the card after each load. Do not reload the
   page while a request allocates: the settings cell is emptied, and
   whether the chosen card survives is not known (13 December 2026).
3. Connect, and read the Resources panel before anything runs: the GPU's
   memory (15 GB for a T4, 22.5 GB for an L4) and the usage rate. Write down
   the balance.
4. In the settings cell: `EXPECT_GPU`, `PART`, `ACCOUNT_LABEL`, `BURN_RATE`
   (the rate the panel shows; 0.0 only where it shows none), `SMOKE` (True
   on the T4 only), `REVISION` (the commit hash of step 0, the same in both
   sessions), and `END_RUNTIME = True`.
5. *Runtime → Run all*. Colab asks once whether the notebook may read the
   `HF_TOKEN` secret.
6. When the command's summary has printed, the session is finished. It names
   every comparison and says whether the store has the results file.
7. **End the runtime**: the last cell does it when `END_RUNTIME` is True.
   Otherwise *Runtime → Disconnect and delete runtime*. Then open *Runtime →
   Manage sessions*: it must say "No active sessions". Close the tab: a tab
   left open offers *Reconnect*, which connects a paid card.
   **`END_RUNTIME` does not cover a notebook that stopped early.** *Run all*
   stops at the first cell that fails: a setting left empty, a card that is
   not the one chosen, a secret the notebook was not allowed to read. The
   last cell then never runs, and the runtime stays connected and charged.
   So look at the page a minute after *Run all*: if the command is not
   printing tasks, end the runtime by hand.
8. Write down the balance again.

**When Colab gives another card.** It waits six to thirteen minutes and
then connects a T4 with the notice "The selected GPU type was not
available", and rewrites the notebook's runtime type to T4. Do not run
anything on it; the card check would stop the notebook anyway. End it at
once with *Runtime → Disconnect and delete runtime* (the trash in *Manage
sessions* sometimes fails with a "tunnelEndpoint" error), set the type to
L4 again, and ask again later. Asking for an A100 did not bring an L4 on
6 December 2026, though it did twice on 5 December. A request cannot be
cancelled while it allocates: do not close the tab before it has landed
and been ended, or a card may connect that nobody ends.

**Part 2 is a new runtime.** If Colab hands back the same card, the command
prints `both sessions ran on the SAME card`; it cannot ask for another.

**If a session is cut off**, connect again and run all with the same
settings. In the same runtime, what is recorded is skipped. In a new
runtime the part starts again from its first task, because the lost
runtime's checkpoint is gone and a part's lines must all come from one
machine. So a part cut off late costs the part again.

**If part 2 never runs**, the trial's checkpoint stays in the store under
`runs/probe-repeat/`: 2.79 GiB. Run part 2, or remove it by hand and squash
with `enos relay compact`.

### What to send back

1. The results file, `results.jsonl`, from the last session. It holds both
   sessions' lines, the smoke run's included.
2. The balance before and after each paid session, and the usage rate shown.
3. Whether the last cell ended the runtime, on the T4 and on the L4.
4. The printed output of any cell that failed before the command started.
   Leave out any line that shows an account name or an email address.

Do not commit the results file or a notebook with outputs.

## What the trial does not show

- Anything about `torch.compile`: every run here is the plain model.
- Whether a run of 1,200 steps repeats: these are 40.
- More than one pair of machines, or another card type.
- Whether a relay of four sessions works. That is the acceptance test's.
