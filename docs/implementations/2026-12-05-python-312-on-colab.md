# Python 3.12 on Colab, and the Python guard

5 December 2026 · OI-10, NFR-17, NFR-03 · branch `g0-shape-probe`

**Built and tested on a CPU only. Nothing here has run on Colab.** The
install script in this form has run once, by hand, on a Windows laptop. The
first trial on Colab is the free T4 smoke run that comes before any compute
unit is spent.

Every number below carries a label: **measured** (read from a machine, with
the machine named), **estimate**, or **third party**.

## Problem / Motivation

The project is Python 3.12 only (OI-10): the lock file is resolved for 3.12
and every test runs on it. On 5 December 2026 the first session on Colab
showed that a fresh runtime is Python 3.13.16 with PyTorch 2.14.1 (measured,
Colab T4 runtime, 5 December 2026, in the owner's session). The install
script of that day installed the project into the runtime's own Python with
`uv pip install --system`, and uv does not enforce the upper bound of
`requires-python` there. So the store check ran on a Python that no test
covers, and nothing would have stopped a training run from doing the same.

The owner decided on 5 December 2026:

1. On Colab the project brings its own Python: uv creates a Python 3.12
   environment from `uv.lock` in `.venv` inside the checkout, and the
   notebooks' install cell puts its `bin` folder first on the session's
   PATH, so every `!enos` line stays as it is.
2. `enos` refuses to run on any Python other than 3.12, for every command,
   with no override.
3. No training run starts on Colab until both are built and tried there.

This is the first piece of the G0 work, built first by the owner's answer
of 5 December 2026 ("Environment first"). The shape probe follows after the
owner's review of this piece.

## What Changed

| File | Change |
| --- | --- |
| `src/cassandra_enos/pyguard.py` | New. `python_refusal` says why a Python may not run `enos`, or returns None for 3.12 |
| `src/cassandra_enos/entry.py` | New. Where the installed `enos` command starts: it checks the Python version, then imports the command line |
| `src/cassandra_enos/cli.py` | `main` checks the Python version first, so the command refuses however it was started |
| `pyproject.toml` | The `enos` command points at `cassandra_enos.entry:main`. The comment on `requires-python` no longer calls 3.12 the Colab runtime line |
| `tools/colab_install.py` | Rewritten. It has uv build a Python 3.12 environment from the lock file, and checks it with that environment's own Python. Nothing is installed into the runtime's Python any more |
| `notebooks/g0_benchmark.ipynb`, `relay_turn.ipynb`, `relay_acceptance.ipynb` | After the install line, five lines put `.venv/bin` first on PATH and print the Python version. The text above the cell says what the install now does |
| `tests/test_pyguard.py` | New. The guard, the entry, and that every command is refused |
| `tests/test_colab.py` | The install-script tests are rewritten for the new script; a test fixes the notebooks' PATH lines |
| `docs/SRS.md` | OI-10 is amended and NFR-17 gains the guard. The wording is below, under "Design Decisions", for the owner's review |
| `docs/G0_BENCHMARK.md`, `docs/RELAY_TURN.md`, `docs/RELAY_ACCEPTANCE.md`, `docs/CHECKPOINT_STORE.md` | The sentences that described the old install |
| `docs/TRACEABILITY.md` | The NFR-17 and NFR-03 rows |
| `CLAUDE.md` | The two decisions are marked built, the PyTorch row follows the new install, and the layout names the two new modules |

## Implementation Approach

### The guard

`python_refusal(version=None, executable=None) -> str | None`

- **Inputs.** `version` is `sys.version_info` and `executable` is
  `sys.executable` unless a test passes others.
- **Output.** None when the major and minor numbers are 3 and 12, whatever
  the patch number. Otherwise a message that names the Python it found,
  where that Python is, what to do on Colab, and that there is no override.
- **Side effects.** None. It reads no environment variable and no argument,
  which a test checks, so nothing outside the interpreter can switch it off.
- **Relies on.** The standard library only. It imports nothing else of the
  project.

It is called in two places:

1. `entry.main`, where the installed command starts. The check comes before
   `cassandra_enos.cli` is imported, and that import is what pulls in
   PyTorch. On a wrong Python the refusal is therefore the project's own
   message and exit code 2, not whatever an import raises there.
2. `cli.main`, first thing. This covers `python -m cassandra_enos.cli` and
   any caller that goes around the entry.

The pattern is a fail-fast precondition at the process boundary. The risk it
closes is a silent one: a run on an untested interpreter produces a result
that looks like any other.

### The environment

`tools/colab_install.py` is run by the runtime's own Python, so it uses the
standard library only. It does four things:

1. **Finds uv,** installing it with pip if the runtime has none.
2. **Builds the environment** with one command, run from the checkout:

   ```
   uv sync --frozen --no-default-groups --group cuda --python 3.12
   ```

   `--frozen` installs what `uv.lock` says and never rewrites it, so the
   checkout stays clean and a turn's check for uncommitted code still
   passes. `--no-default-groups --group cuda` leaves out the test tools and
   the CPU build of PyTorch and takes the pinned PyTorch from PyPI, which
   includes CUDA on Linux. uv fetches a Python 3.12 itself when the machine
   has none. The project is installed in place, so `enos` reads its code
   commit from the checkout. `.venv` is already in `.gitignore`.
3. **Keeps the runtime's settings out.** uv runs with every `UV_` variable
   removed from its environment except the two that only say where uv keeps
   its files (`UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR`), and without
   `VIRTUAL_ENV`. `UV_PROJECT_ENVIRONMENT` is set to the environment being
   built. The script prints the names of what it ignored. The lock file
   decides what is installed, not the settings a runtime happens to carry.
4. **Checks the result** by starting the new environment's own Python. It
   prints the Python version, the project version, the PyTorch version and
   the GPU, and exits with an error unless the Python is 3.12, PyTorch is
   the pin, PyTorch was loaded from inside the environment and the project
   from this checkout. The last two catch a runtime whose own packages leak
   into the environment.

The script cannot put the environment on PATH itself: it runs in a child
process, and a child cannot change its parent's PATH. The notebook does it,
in the same cell, straight after the install line:

```python
import os

VENV_BIN = "/content/CASSANDRA-Enos/.venv/bin"
if VENV_BIN not in os.environ["PATH"].split(":"):
    os.environ["PATH"] = VENV_BIN + ":" + os.environ["PATH"]
!python --version
```

A `!` line in Colab starts a shell with the notebook's environment, so every
later `!enos` and `!python` line finds the environment's commands first. The
last line must print Python 3.12. No `!enos` line in any notebook changed.

If the PATH lines are skipped, `enos` is not found at all, because nothing
is installed into the runtime's Python any more. On a runtime where the old
script already ran, the old `enos` is found and the guard refuses it.

`--venv` builds the environment somewhere else. It exists so the script can
be tried without touching a checkout's own `.venv`.

## Mathematical / Statistical Details

None: a structural change.

## Design Decisions

| Decision | Who | Alternatives |
| --- | --- | --- |
| A Python 3.12 environment built by uv in `.venv`, put on PATH by the notebook | The owner, 5 December 2026 | Recorded with the decision |
| The guard refuses every command and has no override | The owner, 5 December 2026 | Recorded with the decision |
| This piece is built before the shape probe | The owner, 5 December 2026, from three options | The probe first; a separate session |
| The guard accepts every patch release of 3.12 | The engineer | Pinning the patch number. `requires-python` and the lock file do not, so the guard would be stricter than what is tested |
| A new entry module, so the check runs before PyTorch is imported | The engineer | Checking only in `cli.main`: the imports at the top of that file run first, and on another Python they may fail before the message is printed. Checking in the package's `__init__`: it would refuse every import of the package, which is more than the owner asked for |
| The guard is also checked in `cli.main` | The engineer | The entry alone: `python -m cassandra_enos.cli` would go around it |
| uv runs without the runtime's `UV_` settings | The engineer. A precaution: which variables a Colab runtime sets was not looked up, and no AI session can read them | Passing the environment through. A constraint file or a setting that points uv at the runtime's Python would then decide what is installed |
| The install ends by checking the environment with its own Python | The engineer | Printing the versions without checking them, as the old script did. A wrong environment would then be found by the first command that fails, or not at all |
| One `uv sync`, not `uv pip install` into a venv | The engineer | Exporting the lock to a requirements file, as the old script did. `uv sync --frozen` installs the lock file directly and needs no intermediate file |

### Wording added to the SRS, for the owner's review

The owner decided on 5 December 2026 that the OI-10 text changes in the same
commit as this code. The wording is the engineer's.

**NFR-17** gains one sentence: "The `enos` command shall refuse to run on
any other Python version, for every command, with no override."

**OI-10** keeps its resolution of 1 December 2026 and gains: "**Amended on
5 December 2026,** after a Colab runtime was seen to be Python 3.13.16 with
PyTorch 2.14.1: on Colab the install script has uv build a Python 3.12
environment from the lock file, in `.venv` inside the checkout, and the
notebooks put it first on the session's PATH. `enos` refuses any other
Python, with no override (NFR-17). The pinned PyTorch is therefore always
installed into that environment, whatever the runtime's own version, and
the rule above, to install the pin only when the runtime's version differs,
no longer applies. Built and tested on a CPU; not yet tried on Colab."

**One consequence the owner should see.** The earlier rule, "a notebook
installs the pin only when the runtime's version differs", cannot hold with
an environment of the project's own: the runtime's PyTorch belongs to
another Python and is never used. The pin is now installed every time. On
5 December the replacement of PyTorch took about two minutes (measured,
Colab T4 runtime, in the owner's session); that cost is now paid in every
new session, plus the fetch of a Python 3.12, which has not been timed.

## Verification

All on a Windows 11 laptop, on a CPU. No GPU, no Colab.

- **`scripts/check.sh`** from Git Bash, with the tiny model: lock file,
  formatter, linter, type checker, secret scan and the CPU tests. The
  result is in the commit message of this piece.
- **The guard, with other versions passed in:** `uv run pytest
  tests/test_pyguard.py`. Every patch release of 3.12 is accepted; 3.13.16,
  3.13.0, 3.11.9, 3.14.0, 2.12.0 and 4.12.0 are refused; seven command
  lines, among them `--version` and an invented override flag, all return
  exit code 2 and print nothing but the refusal; the entry refuses when the
  command line cannot be imported at all.
- **The guard, on a real Python 3.13.** By hand: uv made an environment
  with Python 3.13.18, the project was installed into it with `uv pip
  install --no-deps --editable .`, as the old script did on Colab, and
  PyTorch was not installed there. `enos --version` and `enos config list`
  both printed the refusal and returned exit code 2 (measured, Windows 11
  laptop, 5 December 2026). That PyTorch was absent shows the refusal comes
  before the import.
- **The install script, for real.** By hand:
  `python tools/colab_install.py --venv <a scratch folder>`. uv built the
  environment and the script's last check printed Python 3.12.10,
  cassandra-enos 0.1.0, torch 2.10.0+cpu and no GPU, and passed. `enos
  --version` ran from that environment. It took 1 minute 15 seconds
  (measured, Windows 11 laptop, 5 December 2026); how that time splits
  between downloads and the rest was not measured. On Windows the PyPI build of PyTorch has no CUDA, so this
  shows the command and the check, and nothing about a GPU or about Colab.
- **The install script's decisions:** `uv run pytest tests/test_colab.py`.
  The one command and its flags; that nothing is installed with `--system`;
  which variables uv does not see; that the lock's `cuda` group holds
  `torch==2.10.0` from PyPI with the NVIDIA libraries and no test tool,
  asked of uv without installing anything; the dry run; and the last check,
  run with the tests' own Python, passing on the right environment and
  failing on the wrong PyTorch version and on PyTorch loaded from elsewhere.
- **The notebooks:** the same file checks that each of the three has the
  PATH lines straight after the install line and before its first `!enos`
  line, and that every `!enos` line still parses.

**Not verified:**

- Anything on Colab. In particular: that uv can fetch a Python 3.12 from a
  Colab runtime; that the lock's PyTorch build sees the GPU there, on a T4,
  an L4 or an A100; that changing `os.environ["PATH"]` in a cell reaches
  later `!` lines as described; how long the install takes; and how much of
  `/content` the environment uses.
- Which `UV_` variables a Colab runtime sets, and whether any other setting
  of the runtime, such as `PYTHONPATH`, reaches the environment's Python.
  The install's last check is there to catch the second.
- The install script on Linux at all. CI runs its tests on Ubuntu but does
  not build the environment.
- The notebooks themselves. They are checked for form only.

## Related Docs

- [SRS](../SRS.md): OI-10 and NFR-17.
- [Traceability](../TRACEABILITY.md): the NFR-17 and NFR-03 rows.
- [The store check on Colab](2026-12-05-store-check-on-colab.md): the
  session that showed the runtime's Python.
- [The decisions on paid compute](2026-12-05-paid-compute-decisions.md):
  the order of work this piece is the first step of.
