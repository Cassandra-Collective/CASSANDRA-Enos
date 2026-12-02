# The checks pass on a Windows laptop

2 December 2026 · FR-DAT-05, FR-DAT-09, FR-EVL-05, NFR-07, NFR-14 · preparation for milestone 4

## Problem / Motivation

Until now the code had only run on Linux: the previous cloud session and
GitHub CI. On the owner's Windows 11 laptop, a fresh clone of `ceda0b5` gave
300 passed and 17 failed out of 317 tests. Nothing was wrong on Linux, and
Colab is Linux, so no training result was at risk. The risk was to the work
itself: milestone 4 is mostly file behaviour (atomic rename, conditional
write, delete), which is where Windows and Linux differ, and it is developed
on this laptop. A local suite with 17 known failures cannot show whether a
new failure is real.

The checkout itself had one problem, and the 17 failures had five causes:

| Tests | Cause |
| --- | --- |
| The whole checkout | Git for Windows with `core.autocrlf=true` rewrote every text file with CRLF line endings. The shell scripts did not run, and the corpus, its manifest and the GPT-2 vocabulary no longer matched their checksums. The repository had no `.gitattributes` |
| 10 in `tests/test_data.py` | `ShardStore.retain` deleted a token file while the stream still held it memory-mapped. Linux allows deleting an open file. Windows refuses with `PermissionError` |
| 1 in `tests/test_data.py` | The corpus generator wrote `manifest.toml` in text mode, so on Windows it came out with CRLF and differed from the committed file |
| 1 in `tests/test_records.py` | `registering_commit` compared a path written with backslashes against git's list of changed paths, which always uses forward slashes. An uncommitted edit to a pass line was therefore not noticed on Windows |
| 4 in `tests/test_secret_scan.py` | The tests executed `scripts/secret_scan.sh` directly. Windows cannot execute a shell script |
| 1 in `tests/test_trainer.py` | `torch.compile` on a Windows CPU needs the Microsoft C++ compiler, which is not installed |

The fourth row is the only one that was a wrong result and not a crash: on
Windows a pass line with uncommitted edits would have been accepted as
registered (FR-EVL-05).

## What Changed

| File | Change |
| --- | --- |
| `.gitattributes` | New. Every text file is checked out with LF on every platform; `data/` and the vendored tokenizer files are never converted; images are binary |
| `src/cassandra_enos/data/stream.py` | The stream lets go of a shard's memory map before asking the store to delete the shard |
| `src/cassandra_enos/eval/passline.py` | The pass-line path is compared in git's forward-slash form |
| `tools/make_synthetic_corpus.py` | `manifest.toml` is written with LF on every platform |
| `src/cassandra_enos/bench.py`, `metrics.py`, `cli.py` | Benchmark and metrics lines are written with LF on every platform |
| `tests/test_secret_scan.py` | On Windows the scan script is run through the bash of Git for Windows |
| `tests/test_trainer.py` | The `torch.compile` test is skipped on Windows when `cl` is not on PATH |
| `CLAUDE.md` | A note on running the checks on Windows, and the place of implementation documents |
| `docs/implementations/` | New folder, with a template and this document |

## Implementation Approach

**Line endings.** `* text=auto eol=lf` makes the repository decide the line
ending, not each member's git settings. `data/** -text` and
`src/cassandra_enos/tokenizer/assets/** -text` tell git never to touch the
bytes of files whose SHA-256 is recorded in a manifest or pinned in code.

**Deleting a shard.** `SequenceStream._next_sequence` held the token array of
the shard it was leaving in a local variable while it called
`ShardStore.retain`, which deletes that shard's file. The array is a
`numpy.memmap`. The fix is `del tokens` before the call. `retain` already
drops the store's own reference, so the map is closed before the file is
deleted. Contract of `retain`, unchanged: it deletes the cached files of
every shard of a split not named in `keep`; the caller must not hold a token
array of a shard it asks to delete. The sequences the stream returns are
copies (the cast to `int64` copies), so nothing the trainer holds points into
a map.

**Paths.** `Path.as_posix()` gives `passlines/g1.toml` on every platform,
which is the form `git status --porcelain` prints.

**Tests.** `scan_command()` returns the script itself on Linux and macOS, as
before. On Windows it returns `[<Git>/bin/bash.exe, script]`, finding Git's
folder from the `git` executable. It does not use the `bash` on PATH, because
on Windows that can be the WSL launcher, which may hang or start another
operating system. If Git's bash is missing the tests skip, except where
`ENOS_REQUIRE_SECRET_SCAN=1` (CI), where they fail.

## Mathematical / Statistical Details

None: a structural change. No training arithmetic, schedule, hash input or
record field changed. The canonical config hash, the manifest hash and the
vocabulary hash of the committed files are the same as before.

## Design Decisions

Decided by the owner on 2 December 2026, each from a multiple-choice question:

- **Make the suite pass on Windows**, over working inside WSL or accepting 17
  known failures. WSL would have matched CI with no code change but needs
  installing and maintaining; known failures hide new ones.
- **Fix line endings in the repository** with `.gitattributes`, not only in
  the owner's clone, so the next Windows clone works without a manual step.
- **Implementation documents live in `docs/implementations/`**, one per
  reviewed piece of work. `CLAUDE.md` stays the project's memory.

Decided by the engineer within those answers:

- **Drop the reference, do not catch the error.** `retain` could have ignored
  `PermissionError` on Windows. That would have left shards on disk silently
  and hidden a real leak of a file handle, so FR-DAT-09 would be untested on
  Windows.
- **Skip the compile test on Windows when no compiler is on PATH**, so a
  member without Visual Studio's build tools still gets a clean run.
  `torch.compile` is optional, off by default and only ever used on Colab.
  The test still runs on Linux in CI, and on Windows wherever `cl` is on
  PATH. The owner then asked for Visual Studio 2022 Build Tools (the C++
  workload) to be installed on the laptop. Installing them does not put `cl`
  on PATH: the test runs only from a shell where `vcvars64.bat` has been
  called, such as the "x64 Native Tools Command Prompt".

## Verification

All on the owner's laptop: Windows 11, CPU only, the tiny model, PyTorch
2.10.0 (CPU build), Python 3.12.10, from Git Bash.

```bash
uv sync --frozen
scripts/check.sh
```

Result: lock check, formatter, linter, type checker and secret scan pass;
316 tests passed and 1 skipped (the `torch.compile` test). "All checks
passed."

The skipped test was then run by itself from a shell with the compiler
loaded (MSVC 14.44, after `vcvars64.bat`), and passed:

```
uv run --frozen pytest tests/test_trainer.py -k compiled
```

Not verified:

- The same commit on Linux. CI runs when it is pushed; until then the Linux
  result of this commit is unknown.
- The whole suite in one run from a shell with the compiler loaded.
- Anything on a T4, an L4 or an A100, or on Colab. This change does not touch
  what runs there.

## Related Docs

- [SRS](../SRS.md): FR-DAT-05, FR-DAT-09, FR-EVL-05, NFR-07, NFR-14.
- [Traceability](../TRACEABILITY.md).
