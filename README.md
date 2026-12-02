# Cassandra Enos

Cassandra Enos is a dense language model that a four-person team trains on
pooled Google Colab GPU time. One training run is handed between accounts
through shared checkpoints, which the specification calls relay training.

This repository holds the software that trains, relays and evaluates the
model. **Status: under construction.** No gate has been run, no model has been
trained, and nothing here has been timed on a GPU.

## Documents

| Document | What it is |
| --- | --- |
| [docs/ROADMAP.md](docs/ROADMAP.md) | What the project is, its gates and the reasons behind them |
| [docs/SRS.md](docs/SRS.md) | The software requirements. This is the specification |
| [docs/TRACEABILITY.md](docs/TRACEABILITY.md) | Each requirement in scope, its status and the test that covers it |
| [docs/G0_BENCHMARK.md](docs/G0_BENCHMARK.md) | How a team member runs the G0 benchmark on Colab |
| [CLAUDE.md](CLAUDE.md) | Working rules for anyone, human or AI, who changes this repository |

## Set up

The project needs Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --frozen
```

That installs the locked dependencies into `.venv`, including the CPU build of
PyTorch 2.10.0. The lock file also holds the CUDA build, as the `cuda`
dependency group, for Colab. The two builds cannot be installed together.

## What works today

Everything below runs on a CPU. The gate configs (`g1`, `g2`, `enos`) are
provisional: they can be inspected, and the trainer refuses to start a run
from them.

```bash
uv run enos config list
```

```bash
uv run enos config show g1 --gpu-memory-gb 22.5
```

```bash
uv run enos tokenizer gpt2 --encode "hello world"
```

```bash
uv run enos data prepare data/synthetic-english/manifest.toml --tokenizer byte
```

```bash
uv run enos bench --account member-a --burn-rate 1 --config tiny --sizes 2 4 8
```

The last command is the G0 benchmark on a CPU with the tiny model. To run the
real one on Colab, see [docs/G0_BENCHMARK.md](docs/G0_BENCHMARK.md).

### Take a relay turn

One command claims the run's baton, resumes from the newest checkpoint,
trains, saves and releases. On a CPU with the tiny model and a folder as the
checkpoint store:

```bash
uv run enos train --config tiny --account member-a --burn-rate 0 --hours 1 --max-steps 60 --store local/store
```

```bash
uv run enos train --config tiny --account member-b --burn-rate 0 --hours 1 --store local/store
```

The second command continues where the first stopped and completes the run.
Then look at what happened, what it cost, and how well the model does:

```bash
uv run enos relay status --run tiny-seed0 --store local/store
```

```bash
uv run enos relay usage --store local/store
```

```bash
uv run enos eval val-loss --config tiny --store local/store
```

`--account` is a label, never an email address. `--burn-rate` is the compute
units per hour Colab shows for the runtime. `--hours` is the session time you
expect to have; training stops 15 minutes before it to save. The store can
also be named once with the `ENOS_STORE` variable. If your session dies,
`enos train --takeover` takes your own baton back and trains, and
`enos relay release` frees it without training.

On Colab a turn is taken with `notebooks/relay_turn.ipynb`; see
[docs/RELAY_TURN.md](docs/RELAY_TURN.md). Before any gate run the team runs
the relay acceptance test with `notebooks/relay_acceptance.ipynb`; see
[docs/RELAY_ACCEPTANCE.md](docs/RELAY_ACCEPTANCE.md).

The team's store is a private Hugging Face repository, named as
`--store hf:cassandra-collective/enos-checkpoints`; see
[docs/CHECKPOINT_STORE.md](docs/CHECKPOINT_STORE.md).

None of this has been run on Colab or against the team's checkpoint store.
The store's code has run only against a stand-in.

## Check a change

One script runs everything CI runs: the lock-file check, the formatter, the
linter, the type checker, the secret scan and the CPU tests.

```bash
scripts/check.sh
```

The secret scan uses [gitleaks](https://github.com/gitleaks/gitleaks). If it
is not installed, the script builds the pinned version with Go.

To run the same checks before each commit:

```bash
uv run pre-commit install
```

## Licence

Apache-2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
