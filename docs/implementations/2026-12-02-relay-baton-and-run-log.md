# Relay piece 2: the baton, the run log and accounting

2 December 2026 · FR-RLY-05, 06, 07, 08, 12, 15 and NFR-10, NFR-15 · milestone 4, piece 2 of 5

## Problem / Motivation

Piece 1 made checkpoints safe in the store. Nothing yet said who may write
them. Four accounts share one run, and two sessions training it at once would
spend compute units on work that one of them must throw away. The baton names
the one session that may train. The run log records what each segment did and
cost, and accounting sums it, so the team can see where the pooled compute
units went.

The hard cases are the failures:

- two members claim at the same moment;
- a session dies holding the baton;
- a session that was only slow comes back after someone took over;
- a member dies between taking the baton and writing the log.

## What Changed

| File | Change |
| --- | --- |
| `src/cassandra_enos/relay/baton.py` | New. The baton: claim, takeover, heartbeat, release, and settling run-log lines |
| `src/cassandra_enos/relay/runlog.py` | New. The run-log line and adding lines to the log |
| `src/cassandra_enos/relay/accounting.py` | New. Sums per run, per gate and per account |
| `src/cassandra_enos/clock.py` | `sleep` joins the injected clock; the fake clock only moves forward |
| `src/cassandra_enos/config.py` | `relay.checkpoint_interval_minutes = 25`, `relay.stale_after_intervals = 3`, `relay.claim_confirm_seconds = 15`, none hashed |
| `tests/test_baton.py` | New. 29 tests |
| `tests/test_runlog.py` | New. 21 tests of the run log and accounting |
| `tests/test_config.py` | The three new fields join the agreed list of unhashed fields |
| `docs/SRS.md` | FR-RLY-02, 05, 06, 08, 12, NFR-15, the baton and run-log records, the limit of reading back |
| `docs/TRACEABILITY.md` | Rows for FR-RLY-05, 06, 07, 08, 10, 12, 13, 15, NFR-10 and NFR-15 |
| `CLAUDE.md` | Six more decisions, the layout, and a note for piece 3 |

Nothing in `trainer.py`, `relay/storage.py`, `relay/local.py` or
`relay/checkpoint.py` changed.

## Implementation Approach

### The baton (`relay/baton.py`)

One object, `runs/<run>/baton.json`. Every change is a conditional put on the
version that was read, in a short retry loop that reads the baton again after
a refusal and decides from what it then says.

```
free -- claim --> held -- release --> free   (or complete, at the run's last step)
                   |
                   +-- takeover --> held by the taker
```

| Field | Meaning |
| --- | --- |
| `state` | `free`, `held` or `complete` |
| `epoch` | Rises with every claim and takeover |
| `config_hash`, `seed`, `total_steps` | The run's identity, fixed by its first claim |
| `segment` | The holder's open segment: account label, session id, claim time, heartbeat time, last checkpoint step, GPU type, precision, burn rate, tokens per step, gate, commit, PyTorch version, overrides, takeover and fallback flags, start step, and how long its heartbeat may age |
| `lost` | Open segments whose session died, waiting for their run-log line |
| `closed` | Finished run-log lines not yet confirmed in the run log |

**`claim` and `takeover`** share one path:

1. Read the baton. Refuse on a different run identity, on a complete run, and:
   for a claim, if any session holds it; for a takeover, unless it is stale or
   held under the caller's own label by another session.
2. Conditional put: `held`, epoch + 1, the caller's open segment. A takeover
   also moves the previous holder's segment into `lost`.
3. On a store without an atomic conditional write, sleep
   `claim_confirm_seconds`, read the baton back, and raise `ClaimLostError`
   unless it names this session and epoch.
4. Raise LATEST's epoch (`checkpoint.fence`). From here no earlier session can
   publish. The newest checkpoint LATEST lists is where this segment resumes.
5. Record that start step in the baton.
6. `settle`: write every waiting run-log line.

Only then does the caller get a `Holding`. If step 6 fails, the session holds
the baton but has no `Holding`, so it cannot train. Its next attempt is a
takeover of its own baton, which settles again.

**`heartbeat(holding, step)`** writes the time and the step after each
checkpoint. **`require_holder(holding)`** reads the baton and raises
`BatonLostError` unless this session and epoch still hold it. The train
command of piece 3 calls it before training and before every publish.
**`amend_segment`** records what a segment learns after claiming: the step it
really resumed from, that it fell back, an override used on resume.

**`release(holding, end)`** is the only way a segment is closed. `end` holds
the trainer's tokens per second and stop reason, and no step: release reads
LATEST and ends the segment at the newest checkpoint this epoch published.
One conditional put then frees the baton (or completes it) and puts the
finished run-log line into `closed`. A session that was taken over fails that
put's check and gets `BatonLostError`, so it can never write a line. The run
is marked complete only if that checkpoint is at `total_steps`. If the trainer
reports `completed` and it is not, the release is refused and the baton stays
held. A LATEST that cannot be read also leaves it held. Then `settle` runs. If
the run log cannot be written, the release still stands, `Released.logged` is
false, and the line waits in the baton.

**`settle(run)`** turns each `lost` segment into a line, adds those and the
`closed` lines to the run log, and clears them from the baton. Anyone may call
it at any time.

### Why a member can die at any point

A run-log line is identified by its epoch and session. Adding a line that is
already there does nothing. Every step above is therefore safe to repeat, and
the baton always holds what is still owed:

| Dies | State left | Who finishes |
| --- | --- | --- |
| While training | Baton held, open segment in it | The taker writes a `session_lost` line |
| After publishing, before the heartbeat | LATEST is ahead of the baton | The lost line takes its end step from LATEST |
| After taking the baton, before the log is written | `lost` still holds the dead segment | The next taker writes both lines |
| After release, before the log is written | `closed` holds the finished line | The next claim writes it, with its real stop reason |

### Where a segment ends

One rule for every line: a segment ends at the newest checkpoint its epoch
published, read from LATEST. The trainer can be ahead of the store: after a
non-finite loss it keeps the last good checkpoint, and a last upload can fail.
Steps that were never published are not in the store, so the next segment
cannot continue from them, and counting them would count their tokens twice.
A segment that published nothing is an empty line.

The line of a lost session is built from the baton and LATEST alone, by the
next holder:

- **End step**: by the rule above. LATEST is read after its epoch was raised,
  so the dead session can add nothing more.
- **End time**: its last heartbeat, the last moment the store has proof of.
- **Stop reason**: `session_lost`.

Because every claim settles before it trains, a lost line is always written
while LATEST still lists that session's checkpoints.

### The run log (`relay/runlog.py`)

`SegmentRecord` is one line. It validates itself: the account is a label and
never an email address, the stop reason is a known one, steps do not run
backwards, and compute units equal the burn rate times the hours.
`append_segments` reads the log with its version, leaves out lines already
present, and writes back with a conditional put, up to eight times.

### Accounting (`relay/accounting.py`)

`summarise` adds up lines into a `Usage`: segments, lost segments, compute
units, hours by GPU type and tokens. `by_run`, `by_gate` and `by_account`
group first. `run_usage(storage, run)` is what a result record's hours, units
and tokens come from (FR-EVL-06). Nothing is estimated or converted.

## Mathematical / Statistical Details

For one segment with burn rate *b* compute units per hour, claimed at time
*t₀* and released at *t₁* (seconds):

- seconds = *t₁* − *t₀*
- compute units = *b* × (*t₁* − *t₀*) / 3600
- tokens trained = (end step − start step) × tokens per step, where tokens per
  step is the batch size times the context length

For a lost session *t₁* is its last heartbeat, so seconds and compute units
are lower bounds: the session went on burning units for up to one checkpoint
interval after it, and that time is not known. Its tokens per second is its
tokens divided by those seconds. For a normal segment, tokens per second is
the trainer's own figure over training time only, so it is not tokens divided
by seconds: seconds also cover fetching and uploading checkpoints.

Sums: compute units and tokens add across segments. Hours add within a GPU
type. `l4_hours` is the sum over segments on L4 cards only.

A baton is stale when *now* − *last heartbeat* is greater than
`stale_after_intervals` × `checkpoint_interval_minutes` × 60, which is
3 × 25 × 60 = 4,500 seconds by default. At exactly that age it is not stale.

The canonical hash of each of the five named configs is unchanged: the three
new fields are declared `unhashed`.

## Design Decisions

Decided by the owner on 2 December 2026, each from a multiple-choice question:

- The open segment is kept in the baton, so the next holder can write the
  line of a session that died.
- The holder's own new session may take over at once by command; any other
  member only when the baton is stale.
- The read-back delay on a store without an atomic write is 15 seconds.
- The checkpoint interval is 25 minutes, so a baton is stale after 75.
- The burn rate is required for every segment, as it is for the benchmark.
- A lost session is counted up to its last heartbeat and flagged.
- Every claim raises LATEST's epoch, not only a takeover.
- The baton fixes the run's config hash, seed and total steps at the first
  claim, and a claim that brings others is refused.
- A segment's hours run from claim to release.

Added by the engineer and accepted by the owner on 2 December 2026, after the
code was written. Each is now a phrase in a requirement:

- **FR-RLY-12: every line ends at the segment's last published checkpoint**,
  read from LATEST, not at the step the trainer reached or the step the last
  heartbeat named. A session can die after publishing and before its
  heartbeat, and a trainer can stop past its last checkpoint. Without this
  rule the lines would not join up and tokens could be counted twice.
- **FR-RLY-15: a run is complete only when the checkpoint of its last step is
  published.** Completion cannot be undone, so a run must not be closed
  without its final weights in the store.

Decided by the engineer within those answers:

- **Run-log lines travel through the baton.** The alternative was to let a
  holder append its own line and then release. A session that was taken over
  could then still write a line for steps it never published.
- **A line is identified by epoch and session together.** On a store without
  an atomic write two sessions can share an epoch.
- **A claim fails if the waiting lines cannot be written.** Training before
  they are written could push the dead session's checkpoints out of LATEST,
  and its line could no longer say where it ended.
- **A failed log write does not undo a release.** The baton is free and still
  carries the line. Keeping the baton held because of the log would stall the
  run.
- **Staleness is judged by the interval the holder recorded**, not the
  taker's config, so two members with different settings agree on it.

## Verification

All on the owner's laptop: Windows 11, CPU only, Python 3.12.10, PyTorch
2.10.0 CPU build, from Git Bash, on the local-folder backend. The baton and
run-log tests involve no model at all: checkpoints in them hold one two-number
tensor. Time is a fake clock.

```bash
scripts/check.sh
```

Result: lock check, formatter, linter, type checker and secret scan pass;
463 tests passed and 1 skipped (the `torch.compile` test, no compiler on
PATH). 53 of the tests are new: 29 for the baton, 21 for the run log and
accounting, and three config cases. The suite took between 63 and 76 seconds.

What the new tests show:

- A first claim creates the baton; any other session is refused, and so is
  every holder-only call from a session that does not hold it.
- Twelve threads claiming at once on the atomic backend: exactly one holds.
- On the backend without an atomic write: a rival's write placed between
  compare and write is caught by the read-back. The case the read-back cannot
  catch is a test too, and shows the losing session stopped at its next check.
- Stale after three intervals and not at exactly three; a stale baton changes
  nothing by itself; another member's takeover is refused until stale; the
  holder's own new session may take over at once.
- After a takeover the old session cannot heartbeat, publish or release, and
  its unpublished steps are in no line.
- A session that published and died before its heartbeat: its line ends at
  LATEST's step, and the next line starts there.
- A taker that died before writing the log: the next holder writes both
  missing lines, once. Settling again adds nothing.
- A release whose log write failed leaves the line in the baton, and the next
  claim writes it with its real stop reason.
- A segment whose trainer went past its last published checkpoint: its line
  ends at that checkpoint, and the next line starts there.
- A run is completed only when the checkpoint of its last step is in the
  store; a completed run can be neither claimed nor taken over.
- A LATEST that cannot be read leaves the baton held.
- Eight threads adding lines at once: all eight are kept.
- Sums per run, per gate and per account; L4-hours count L4 cards only; a sum
  with a lost session says so.

The tests were checked against deliberate faults. Eighteen were put into the
code one at a time, among them: another member may take over a fresh baton, a
claim does not raise LATEST's epoch, no read-back, anyone can act as holder,
a lost line ends where the baton says, a line can be added twice, any release
completes the run, a release trusts the trainer that the run completed, stale
at exactly three intervals. A test failed for each.
The three contention tests were repeated 26 times with no failure.

Not verified:

- **Linux**, until CI has run on the pull request.
- **Real time.** No test waits: the 15-second read-back and the 75-minute
  stale limit are exercised with a fake clock only.
- **A real store.** On Hugging Face every baton change will be a commit. How
  long one takes, and whether its conditional write is atomic, is unknown.
- **Real figures.** Every burn rate, GPU type and hour in these tests is made
  up. No account's real burn rate is known (OI-1).
- **The whole turn.** Nothing yet calls these functions in order around the
  trainer. That is piece 3. Until then FR-RLY-02, 09, 11 and 14 are open, and
  FR-RLY-05, 07, 08, 12 and 15 are marked implemented, not tested.
- **Anything on a GPU or on Colab.**

Known limits:

- On a store without an atomic conditional write, two sessions can both be
  told they hold the baton if one's whole claim falls inside the other's gap,
  or if the store takes longer than the delay to show a write. The store then
  names one of them and the other is stopped at its next check. The publish
  guard of piece 1 does not help in that case, because both have the same
  epoch.
- A claim that cannot settle leaves the baton held by a session that may not
  train. If the cause lasts, for example a run log that cannot be parsed,
  every retry is a takeover of the member's own baton that raises the epoch
  again, and the run stays stopped until someone repairs the log.
- Staleness compares the taker's clock with a time the holder's clock wrote.
  Two clocks that disagree by minutes shift the stale limit by that much.
- The account label is not proof of who is typing it. Anyone with write
  access to the store can claim under any label.
- One combined test command ran past ten minutes once during this work. Its
  results were all passes. The cause was found during piece 3, when it
  happened again: the laptop went to sleep in the middle of the run. The
  clock jumped by over an hour while the test process had used one minute of
  processor time. No test was slow.

## Related Docs

- [SRS](../SRS.md): Relay requirements; Data and interfaces.
- [Traceability](../TRACEABILITY.md).
- [Relay piece 1](2026-12-02-relay-storage-and-checkpoints.md).
