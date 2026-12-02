# Working rules for Cassandra Enos

Cassandra Enos is a dense language model that a four-person team trains on
pooled Google Colab GPU time, mostly on L4 cards. A Colab session can end
without warning and each account has a monthly budget, so one training run is
handed between accounts through shared checkpoints (relay training).

Compute is scarce. A bug found on Colab costs hours the team does not have, so
everything must first be proven on a CPU with a tiny model.

Read these before changing anything:

- `docs/SRS.md` is the specification. Every requirement has an ID such as FR-RLY-05.
- `docs/ROADMAP.md` is the reason behind it.
- `docs/TRACEABILITY.md` shows what is built and which test covers it.

## How to make decisions

- Ask before you commit to a plan or an ordering. Put each decision to the
  project owner as a multiple-choice question with your recommendation first,
  and wait for the answer. If there is no answer, do not proceed on a default.
- The SRS lists open issues (OI-1 to OI-11). Do not settle them yourself.
  Raise one when it starts to block you. Until then, build behind an interface
  so the answer can change later.
- Values the SRS marks "(proposed)" are defaults. Make them configurable and
  use them unless the owner says otherwise.
- If a requirement looks wrong or cannot be met, stop and say so. When the
  owner agrees to a change, update `docs/SRS.md` in the same commit as the code.
- Work in milestones. Stop at the end of each one and wait for review.

## Engineering rules

- Write new code. modded-nanogpt and nanochat are references to read, not
  sources to copy. If copying a piece seems justified, ask first, because its
  licence notice must then be recorded in `THIRD_PARTY_NOTICES.md`.
- No FP8, no Flash Attention 3, no custom GPU kernels. Stock PyTorch only.
- One trainer. The benchmark, pretraining, ablations and fine-tuning all drive
  the same trainer through configs.
- Nothing a later session needs may live only on local disk. It goes through
  the storage interface.
- Every module ships with tests that run on a CPU with a tiny model and a
  small synthetic corpus kept in the repository. No test downloads a dataset.
  The whole suite stays under ten minutes.
- Do not download datasets or model weights without asking.
- No credentials in the repository or in notebook output. Logs name accounts
  by label, never by email address.
- The model is called Cassandra Enos. Do not invent other model or tier names.
- Keep `docs/TRACEABILITY.md` current: one row per requirement ID in scope,
  with its status (not started, implemented, tested) and the test that covers it.
- Each reviewed piece of work gets a document in `docs/implementations/`,
  named `YYYY-MM-DD-<slug>.md` and written from `_TEMPLATE.md`: the problem,
  what changed, how, the decisions and who made them, and how it was verified.
- Commit in small steps, with messages that name the requirement IDs covered.
- Commits are authored only as `mertefesensoy
  <mertefesensoy@users.noreply.github.com>`. Never add a co-author line, a
  generated-by line or a session link to a commit message, under any
  circumstances.
- Do not push unless the owner asks.

## How to report

An AI session has no GPU and no Colab access. Everything it runs is on a CPU
with a tiny model, and its reports must say so. At the end of each milestone,
report:

1. What was built, by requirement ID.
2. How each part was verified: the command, the platform, the model size.
3. What was not verified. At the least: anything on a T4, L4 or A100, bf16 and
   fp16 behaviour, memory on an L4, real Colab session limits, the notebooks
   themselves, and any real checkpoint store.
4. The questions that are now blocking.

Never write that a gate is passed, that the relay acceptance test is passed on
real hardware, or that performance is known. The team measures those on Colab.
The job is to make them runnable and to say exactly how to run them.

## Decisions already made

| Decision | Answer |
| --- | --- |
| Python (OI-10) | 3.12 only |
| PyTorch (OI-10) | Pinned to 2.10.0. A notebook installs the pin only when the Colab runtime's version differs |
| Config format (OI-10) | TOML |
| Dependency manager | uv, with `uv.lock` |
| CI | GitHub Actions, `.github/workflows/ci.yml` |
| Package | import name `cassandra_enos`, distribution `cassandra-enos`, command `enos` |
| Copyright line | The Cassandra Enos Authors |
| Config hash (FR-MOD-08) | Covers model, tokenizer hash, dataset manifest hash, effective batch size, optimizer, schedules, total steps, precision mode and validation tokens. Not the seed, the accumulation split, intervals or descriptions. Declare every new field with `hashed(...)` or `unhashed(...)` |
| GPT-2 vocabulary | OpenAI's two files are vendored under `src/cassandra_enos/tokenizer/assets/gpt2` with their notice |
| FineWeb source and G1, G2 pass lines | Decided and registered when G1 is prepared. Until then `g1` and `g2` are provisional |
| Enos config | Provisional placeholders (depth 24, 32,768 tokens). It cannot train |
| Memory check (FR-MOD-09) | Refuses by default; an explicit override is allowed and must be recorded |
| Model class | Defined by shape (depth and width), not by parameter count. Depth 12 is 277.9M parameters in total, depth 16 is 458.6M |
| G0 benchmark | Sweeps batch sizes per GPU and reports the fastest that fits; runs with and without `torch.compile`. A member commits the record's line to `registry/benchmark_log.jsonl` |
| `torch.compile` | Optional, off by default, not in the config hash. Snapshots always come from the plain model |
| Pushing | The owner asked for each finished milestone to be pushed to `main` |
| Checkpoint store (OI-2) | A private Hugging Face repository, built behind the storage interface after the local-folder backend passes the relay tests |

## Where the work stands

Milestones 0 to 3 are finished and on `main`: foundation, core (config,
tokenizer, data, model, trainer, validation loss, result records) and the G0
benchmark. `docs/TRACEABILITY.md` has the status of every requirement.
Everything was run on a CPU only. The G0 notebook has not yet been run on
Colab by anyone.

**Next: milestone 4, the relay** (FR-RLY-01 to 18, with NFR-01, 02, 05, 09,
12, 15). The storage interface with a local-folder backend, checkpoints,
baton, heartbeat and takeover, resume checks, the run log, the one-command
relay turn with its notebook, the relay acceptance test in CI, written steps
for the real one on Colab, and then the Hugging Face backend.

Put these to the owner as multiple-choice questions before building. None is
decided yet:

1. **Acceptance tolerance.** NFR-01 and NFR-02 use the seed spread "measured
   at G1", but FR-RLY-18 needs the acceptance test before G1. The test has to
   measure its own spread: how many seeds, which statistic, and how large the
   small acceptance run is.
2. **Commit check on resume (FR-RLY-09).** An exact match blocks a months-long
   run on any commit to the repository. Options: the turn checks out the run's
   commit; an override that is recorded in the run log.
3. **Dead sessions (FR-RLY-12, FR-RLY-08).** A session that dies cannot write
   its run-log line. Who writes it, and may a member retake their own baton?
   A slow session that was taken over must also be stopped from publishing a
   checkpoint (a check of the baton before each publish).
4. **PyTorch version changing during a run.** Colab images change. Refuse,
   warn, or record only.
5. **Mixed-GPU relay (FR-RLY-17).** Which GPU types. A T4 computes in fp16, so
   a mix that includes it needs `train.allow_mixed_precision`.
6. **L4-hours (FR-EVL-06, NFR-15).** What the figure means for segments on
   other GPU types. Result records currently hold hours per GPU type and
   count `l4_hours` on L4 cards only.
7. **Hugging Face store.** The repository name, the name of the Colab secret
   that holds each member's token, and adding the client library as a
   dependency. Its `parent_commit` conditional write was read in old
   documentation only; the storage quota and whether deleted checkpoints keep
   counting are unconfirmed.
8. **Storage interface details.** "Get verifies against its manifest" does not
   fit the baton, the run log or LATEST, and the run log needs an append that
   is not one of the five operations. The store layout also needs places for
   the run's resolved config, metrics and result records.
9. **Retention against evaluation (FR-RLY-04, FR-EVL-07).** Gate checkpoints
   must be kept, but evaluation may only write result records. Retention can
   read those records.
10. **Gate-run guard (FR-RLY-18).** Whether the train command enforces it.

Notes for whoever builds it:

- The trainer already hands a `Snapshot` to a checkpoint hook and restores
  from one; `Snapshot.to_files()` gives the three checkpoint files as bytes.
  For the flagship, write tensors straight to files instead, because a
  snapshot plus its serialised copy would need about 17 GB of host RAM.
- `prepare_run` reports when the uncommitted-code or memory override was
  used. FR-TRN-06 and FR-MOD-09 require both to be written to the run log.
- Time, the device and storage are injected everywhere, so heartbeat ages,
  time budgets and crashes can be tested on a CPU without sleeping.
- Account labels go through `accounts.validate_account_label`.

## Commands

```bash
uv sync --frozen        # install the locked environment (CPU build of PyTorch)
scripts/check.sh        # everything CI runs: lock, format, lint, types, secret scan, tests
uv run pytest           # the CPU tests only
uv run ruff format .    # apply the formatter
```

On Windows, run `scripts/check.sh` from Git Bash, not from PowerShell, where
`bash` can be the WSL launcher. `uv run pytest` works from either. The
`torch.compile` test is skipped on Windows unless the Microsoft C++ compiler
(`cl`) is on PATH, which needs a shell where Visual Studio's `vcvars64.bat`
has been called. `.gitattributes` keeps every checkout on Unix line endings.

PyTorch is installed through one of two dependency groups that cannot be
combined: `cpu` (the default, for tests and CI) and `cuda` (for Colab). To
change the pin, edit both groups in `pyproject.toml`, run `uv lock`, and update
`docs/SRS.md` and the notebooks in the same commit.

## Layout

```
docs/                 ROADMAP, SRS, diagrams, TRACEABILITY, G0_BENCHMARK
docs/implementations/ one document per reviewed piece of work, and its template
configs/              named configs: tiny (tests), bench (G0), g1, g2, enos (provisional)
notebooks/            g0_benchmark.ipynb; committed without outputs
registry/             benchmark_log.jsonl, the shared benchmark log
data/synthetic-english/  the small generated corpus that tests train on
src/cassandra_enos/
  config.py           schema, TOML loading, canonical hash
  tokenizer/          interface, GPT-2 loader with vendored vocabulary, byte tokenizer
  data/               manifest, verified fetch, token shards, cache, cursor and streams
  model/              the dense transformer, parameter counts, memory estimate
  optim/              Muon, AdamW groups, step-only schedules
  trainer.py          the one trainer
  run.py              everything checked before a run may start
  state.py            tensors and JSON for checkpoints, no pickle
  eval/               validation loss, pass lines, result records
  bench.py            the G0 benchmark: a batch-size sweep driving the trainer
  accounts.py         account labels; an email address is refused
  device.py, provenance.py, clock.py, metrics.py, cli.py
tests/                CPU tests, one file per module
tools/                make_synthetic_corpus.py, colab_install.py
scripts/              check.sh, secret_scan.sh
.github/workflows/    CI
```
