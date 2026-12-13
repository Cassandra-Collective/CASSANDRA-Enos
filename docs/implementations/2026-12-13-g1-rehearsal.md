# A rehearsal of G1: the real model on the real data, under no gate

13 December 2026 · FR-RLY-18, FR-EVL-01, FR-TRN-01, NFR-12 · branch
`g1-rehearsal`

Everything here ran on a CPU, on a Windows laptop. Nothing of it has run on
a GPU or on Colab.

## Problem / Motivation

The owner wants the real model training. G1 cannot start: the train command
refuses a run that names G1 until a relay acceptance record exists
(FR-RLY-18, no override), and the acceptance test's new pass rule is not
built. `configs/g1.toml` was also provisional, because nobody had accepted
its optimizer and schedule values.

Meanwhile four things are unknown that a run of G1's size depends on, and
none needs the acceptance test to be found out: whether the model trains on
a GPU on real data at all, how fast, what validation costs, and whether a
run resumes across sessions in practice.

The owner decided on 13 December 2026 to find them out with a rehearsal: the
G1 model, on G1's data, under a config that names no gate.

## What Changed

| File | Change |
| --- | --- |
| `configs/rehearse.toml` | New. G1's config without the gate, and ready to train. |
| `tests/test_config.py` | The rehearsal exists, hashes as G1 does, equals it in every section that decides the result, may train, names no gate, and is not asked for an acceptance record. |
| `docs/G1_REHEARSAL.md` | New. The run sheet: the notebook's settings, what to expect, what to send back, and how each outcome is read. |
| `docs/REPEAT_TRIAL.md` | Says that the trial of deterministic mode was dropped. |
| `registry/card_availability.md` | Three more requests of 13 December 2026: a T4 from the browser, a timeout and an L4 from the Colab CLI. |
| `CLAUDE.md` | Four decisions of 13 December 2026, where the work stands, and what the Colab CLI showed. |

No code under `src/` changed.

## Implementation Approach

**A config, not a switch.** The gate-run guard asks an acceptance record of
a config whose `meta.gate` is G1 to G4, and nothing of any other config. The
rehearsal is a named config with no gate, as `bench` and `accept` are. No
override was added and the guard is untouched.

**Why the rehearsal can never become G1.** A run records the gate it was
started for in its first segment. This run records none. A later segment
that names a gate is refused, and `enos eval` refuses to judge a run by a
pass line unless the run was started for that line's gate. So a checkpoint
of the rehearsal cannot be turned into a G1 result, whatever its loss.

**Faithful by construction.** `meta.gate` is not part of the config hash,
and everything that is, the rehearsal takes from G1: model, tokenizer, data
manifest, batch, steps, precision, optimizer, schedule and validation
tokens. The two configs hash alike, and a test fails if they ever part. The
unhashed settings are G1's too: a micro-batch of 8, validation every 500
steps, a checkpoint every 25 minutes.

**The session uses what exists.** `notebooks/relay_turn.ipynb` takes a
config name, and `enos train` does the rest: the claim, the fetch of the
shards its cursor reaches, training, checkpoints to the store, the release.

## Mathematical / Statistical Details

**Length.** 20,000 steps × 32 sequences × 1,024 tokens = 655,360,000 tokens.

**The first session, as estimates.** At the speed the shape probe measured
for this shape on an L4 (18,619 tokens a second at micro-batch 8, once, on
5 December 2026), a step of 32,768 tokens takes 1.76 seconds: 34 steps a
minute, about 2,000 steps in an hour of training. `--hours 1.25` trains for
an hour, since training stops 15 minutes before the budget's end. At 2.73
units an hour and about 1.3 hours connected, that is about 3.5 units.
Validation falls four times in 2,000 steps and scores 10,485,760 tokens
each time; its speed is not known, and the time it takes comes out of the
hour.

**The first loss.** A model that knows nothing gives every token the same
chance, so its cross-entropy is ln 50,257 = 10.825. The CPU try printed
10.8249 at step 1.

## Design Decisions

| Decision | Who | Alternatives |
| --- | --- | --- |
| A rehearsal run before G1 | The owner, 13 December 2026, from three options | Build the pass rule and run the acceptance test first; drop the acceptance requirement of FR-RLY-18, which the engineer advised against |
| The schema's default optimizer and schedule values, for the rehearsal only | The owner, 13 December 2026, from three options | Ask the doctoral teammate or the expert first; a quarter of each learning rate, as nanochat's script does for a batch one sixteenth of its reference |
| The trial of deterministic mode is dropped | The owner, 13 December 2026, from three options | Postpone it; keep it next |
| The first session is about one hour | The owner, with the first decision | The whole 20,000 steps at once, 27 units or more |
| The rehearsal is a separate named config | The engineer | Overriding `meta.gate` on the command line. G1's config is provisional and cannot train, and a named config is tested and has a fixed name in the store |
| The rehearsal keeps every unhashed setting of G1, validation every 500 steps included | The engineer | Validating less often to save time. What validation costs is one of the things the rehearsal is for |
| `configs/g1.toml` stays provisional | The engineer | Marking it ready with the same values. The owner accepted them for a first try; G1's own values are accepted after the rehearsal has been seen |
| Plain, not `torch.compile` | The engineer | Compiling, which the code allows for a run under no gate and which the probe measured at 1.85 times the speed. G1 must run plain today, and the rehearsal is to predict G1 |
| The turn notebook is used as it is | The engineer | Adding a cell that ends the runtime. The notebook has never run on Colab; changing it in the same step as its first run would mix two unknowns. The run sheet says to end the runtime by hand |

## Verification

All on a Windows laptop, CPU only, Python 3.12, PyTorch 2.10.0+cpu, on
13 December 2026.

1. **The config.** `uv run enos config show rehearse`: ready, canonical
   hash `c956e030…6d2`, the same as `g1`.

2. **Its tests.** `uv run pytest tests/test_config.py`.

3. **Two segments on the real shards.** The rehearsal config with four
   overrides that make it small enough for a CPU: fp32, two sequences a
   step, validation on 4,096 tokens every two steps. They change the hash,
   so this is a try of the path and not of the run.

       uv run enos train --config rehearse --run rehearse-cpu-try --account owner \
           --burn-rate 0 --hours 1 --max-steps 2 --store <folder> --cache-dir ../enos-data \
           --allow-dirty --set train.precision=fp32 --set train.batch_size=2 \
           --set train.micro_batch_size=1 --set eval.val_tokens=4096 --set eval.val_interval=2

   | Segment | Steps | Training loss | Validation loss | Ended |
   | --- | --- | --- | --- | --- |
   | 1 | 0 to 2 | 10.8249, 10.5746 | 9.8238 at step 2 | Checkpoint in the store, baton free |
   | 2, the same command with `--max-steps 4` | 2 to 6 | 9.8056, 8.9329, 8.2544, 8.1592 | 8.7294 at step 4, 8.0834 at step 6 | Checkpoint in the store, baton free |

   The second segment started at step 2, from the first one's checkpoint.
   `enos relay status` showed two segments. The store was a folder on the
   laptop and was deleted afterwards.

4. **The whole check.** `scripts/check.sh` from Git Bash, after the commit,
   so that the secret scan read it: lock, format, lint, types, secret scan
   and tests. 915 passed and 2 skipped, the two tests that really
   compile a model, which need the Microsoft compiler on Windows.

**Not verified.**

- Anything on a GPU: bf16, the batch of 32, the memory, the speed.
- `notebooks/relay_turn.ipynb`, which has never run on Colab.
- The fetch of FineWeb shards from a Colab runtime.
- The real store with a run of this size: a 2.79 GiB checkpoint every 25
  minutes.
- That a resumed run equals an uninterrupted one.
- Whether the default optimizer values train this model well.

## The first session on Colab

13 December 2026, from about 21:29 to 22:41 UTC, on an NVIDIA L4 the owner
connected from the turn notebook in their own browser, at commit
`2296906`. The owner pressed *Run all* and ended the runtime; an AI session
filled the settings cell, checked the card and read the output. Measured
once each:

- The install built the project's Python 3.12 environment on a runtime of
  Python 3.13.18 in under a minute: 49 packages prepared in 46 seconds,
  PyTorch 2.10.0+cu128.
- The segment trained steps 0 to 1,645 of 20,000 in 1.02 hours by its own
  clock, stopped on its time budget, put its last checkpoint at step 1,645
  in the store, and freed the baton. 2.79 units by its own count; the
  balance went from 81.68 to 77.96, 3.72 units, with the install and the
  minutes before and after.
- Training loss 4.3390 at step 1,550 and 4.0247 at step 1,600. Peak memory
  13.23 GiB, the figure the probe measured for this shape.
- Speed: 14,768 tokens a second over the segment. The step line just after
  the checkpoint of step 1,500 shows 4,820, and the next one 18,738, which
  is the probe's figure for this shape (18,619). So training ran at the
  probe's speed, and checkpoints and validation took the rest.
- A checkpoint was about 3.0 GB to upload, at 47 to 64 MB a second by the
  client's own progress lines. The store held 8.4 GiB before its history
  was squashed after the turn.

What was not seen: Colab cut the cell's output to its last 5,000 lines,
and the upload's progress lines filled them, so every step line before
step 1,500 and all four validation losses are gone from the page. They
are in the store, in the segment's metrics file, which an AI session
cannot read.

**Fixed the same night, in the notebooks only.** The four notebooks that
use the store now set `HF_HUB_DISABLE_PROGRESS_BARS=1` in Python before
their first `enos` command. The upload reporter of the pinned
`huggingface_hub` (2.5.0) builds its bars with the library's own `tqdm`,
which turns a bar off when that variable is set: built with it on a CPU,
both bars were disabled and printed nothing; built without it, they
printed. The setting is Python and not `%env`, because `%env` prints what
it sets and the notebooks' test allows one `%env` line, the store's. A
notebook's cells run whatever commit it checks out, and nothing under
`src/` changed, so the rehearsal's pinned commit stays valid. Two tests
cover it: `tests/test_colab.py::test_a_notebook_with_a_store_turns_off_the_upload_progress_lines`
and `::test_the_variable_the_notebooks_set_silences_the_upload_progress_lines`.
Not yet seen on Colab.

## Related Docs

- `docs/G1_REHEARSAL.md`: the run sheet.
- `docs/RELAY_TURN.md`: a turn in general.
- `docs/implementations/2026-12-13-g1-data-path.md`: the data the rehearsal
  reads, and the hour estimates.
- `docs/SRS.md`: FR-RLY-18, which the rehearsal does not touch.
