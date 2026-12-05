# Running the benchmark

**This is no longer gate G0.** Since 5 December 2026 gate G0 is the shape probe: see [G0_PROBE.md](G0_PROBE.md). The benchmark and its notebook stay as a tool, and the rest of this guide is as it was written when the benchmark was G0, for four members on three GPU types.

G0 is the first gate. It has no pass line: it measures how many tokens one
Colab compute unit buys on each GPU type, with our own model. The team uses
the answer to choose the hardware for every later run.

**Nothing in this guide has been run on Colab.** The benchmark was built and
tested on a CPU with a tiny model, and the benchmark model was trained for a
few steps on a CPU to prove it builds. The first run on a GPU is yours. If a
step fails, the error and the cell it came from are what to report.

## What each member does

About one hour of GPU time in total: one notebook run per GPU type.

1. Open `notebooks/g0_benchmark.ipynb` in Colab. From GitHub, use
   *File → Open notebook → GitHub* and paste the repository address.
2. *Runtime → Change runtime type*: pick the GPU to measure (T4, L4 or A100).
3. In the first code cell, set:
   - `ACCOUNT_LABEL`: a short label for your account, such as `member-a`.
     Never an email address; the command refuses one.
   - `BURN_RATE`: the compute units per hour Colab shows for this runtime,
     under *Resources* in the top-right menu.
4. *Runtime → Run all*.
5. Add the printed lines to `registry/benchmark_log.jsonl` on GitHub, as the
   last cell explains, and commit.
6. Repeat from step 2 for the other GPU types.

The notebook needs no token and no password. Before you save a copy anywhere,
clear its outputs: a committed notebook must carry none.

## What the notebook does

1. Clones the repository and checks out the revision you named.
2. Runs `tools/colab_install.py`. A Colab runtime's own Python is 3.13 and
   the project runs on 3.12 only, so the script has uv build a Python 3.12
   environment in `.venv` inside the checkout: the pinned PyTorch (2.10.0),
   the other locked dependencies, and the project installed in place. The
   cell then puts that environment first on PATH, so `enos` runs from it,
   and prints the Python version, which must be 3.12.
3. Runs the benchmark twice: once plainly, once with `torch.compile`.

Each pass trains the benchmark model (the gate G1 shape: depth 12, width 768,
277.9M parameters, context 1,024, GPT-2 vocabulary) on the small synthetic
corpus in the repository. Nothing is downloaded. For each batch size of 4, 8,
16 and 32 sequences it trains 5 untimed warm-up steps, times 30 steps, and
reads the peak GPU memory. It stops at the first size that runs out of memory.
A pass has a time budget (10 minutes plain, 15 compiled); a size cut short by
it is marked as such.

Precision follows the GPU: bf16 where the GPU supports it natively, fp16 on a
T4. The record says which was used.

## Running it without the notebook

From a clone with the project installed, on any machine:

```bash
enos bench --account member-a --burn-rate 1.71
```

```bash
enos bench --account member-a --burn-rate 1.71 --compile --minutes 15
```

Useful options: `--sizes 4 8 16 32 64` to change the sweep, `--steps` and
`--warmup` to change the step counts, `--config` to benchmark another config.
On a CPU, use the tiny model:

```bash
enos bench --account member-a --burn-rate 1 --config tiny --sizes 2 4 8
```

## Reading a record

Each pass prints a table and one JSON line. The line's main fields:

| Field | Meaning |
| --- | --- |
| `account` | Your label |
| `gpu_type`, `gpu_name` | T4, L4 or A100, and the name the driver reports |
| `date` | When the pass finished, in UTC |
| `tokens_per_second` | Training speed at the fastest batch size that fitted |
| `batch_size` | That batch size, in sequences per forward pass |
| `peak_memory_bytes` | Peak GPU memory PyTorch allocated at that size |
| `burn_rate` | The compute units per hour you entered |
| `tokens_per_compute_unit` | `tokens_per_second` x 3,600 / `burn_rate`. This is the G0 measure |
| `precision`, `compiled` | bf16 or fp16, and whether `torch.compile` was on |
| `code_commit`, `config_hash` | The code and config that were measured |
| `sweep` | Every batch size tried: speed, peak memory, the memory estimate, and a note |

Compare records only when `config_hash`, `code_commit` and `compiled` match.

`estimated_memory_bytes` in the sweep is the software's arithmetic estimate.
Set beside `peak_memory_bytes`, it shows how far off the estimate is, which
is the first calibration it will have had.

## When G0 is done

G0 is done when the log holds a record per member for each GPU type they can
use. The software does not decide which GPU is best value; the team reads the
log and decides.

## Known limits

- The benchmark trains on repeated synthetic text. That does not change
  speed or memory, but its loss values mean nothing.
- Throughput is measured without gradient accumulation and without
  validation. A real run spends some extra time on both.
- The compiled pass includes compile time in its warm-up, not in its timing.
  A real segment pays that compile time once per session.
- A T4 runs in fp16 with loss scaling. That path has never been exercised.
