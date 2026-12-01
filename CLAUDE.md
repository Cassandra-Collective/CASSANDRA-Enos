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
| Checkpoint store (OI-2) | A Hugging Face backend is to be built behind the storage interface, after the local-folder backend passes the relay tests. The SRS is updated in the commit that adds it |

## Commands

```bash
uv sync --frozen        # install the locked environment (CPU build of PyTorch)
scripts/check.sh        # everything CI runs: lock, format, lint, types, secret scan, tests
uv run pytest           # the CPU tests only
uv run ruff format .    # apply the formatter
```

PyTorch is installed through one of two dependency groups that cannot be
combined: `cpu` (the default, for tests and CI) and `cuda` (for Colab). To
change the pin, edit both groups in `pyproject.toml`, run `uv lock`, and update
`docs/SRS.md` and the notebooks in the same commit.

## Layout

```
docs/                 ROADMAP, SRS, diagrams, TRACEABILITY
src/cassandra_enos/   the package
tests/                CPU tests
scripts/              check.sh, secret_scan.sh
.github/workflows/    CI
```
