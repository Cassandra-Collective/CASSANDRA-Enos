"""The probe's results file: one JSON line per task, kept in the store (FR-BEN).

A Colab session can end without warning, and its disk goes with it. So after
every task the harness adds one line to

    probe/<name>/results.jsonl

in the checkpoint store, through the storage interface, and a rerun reads the
file back and skips what is recorded.

A line that was measured is never lost to the store. It is written to a local
file first. Then the store's copy is brought up to date the way a run-log
line is added: read the file with its version, add what is missing,
conditional put, and read again if the put was refused. If the store cannot
be reached, the probe goes on and the line waits in the local file. The store
is then left alone for a while (``RETRY_AFTER_SECONDS``) before a later line
tries again, because every attempt on a store that is down costs time on a
GPU that is paid for. The harness tries once more at the end and says when
the store is behind.

Every line says what it is. ``measurement`` is true only for a line measured
on a GPU by a plan that measures; a smoke run's lines and a CPU trial's are
never measurements and never cause a skip of one.
"""

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from cassandra_enos.accounts import validate_account_label
from cassandra_enos.clock import Clock, SystemClock
from cassandra_enos.relay.storage import Storage, StorageError, VersionConflictError

RESULTS_SCHEMA = 1
# A task with one of these is done: a rerun does not repeat it.
# not_deterministic: PyTorch refused an operation in deterministic mode. It is
# a finding about the card and the model, so a rerun does not try it again.
FINAL_STATUSES = frozenset({"ok", "fits", "does_not_fit", "differs", "not_deterministic"})
# A task with one of these is tried again by a rerun.
RETRIED_STATUSES = frozenset({"error", "failed"})
REQUIRED_FIELDS = (
    "schema", "id", "session", "date", "kind", "key", "status", "purpose", "measurement",
    "account", "gpu_type", "gpu_name", "torch_version", "code_commit", "burn_rate",
    "precision", "session_seconds",
)  # fmt: skip

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_REMOVED = "<address removed>"
_PUSH_TRIES = 5
# After the store has failed, how long it is left alone before a line tries it
# again.
RETRY_AFTER_SECONDS = 120.0

JsonDict = dict[str, Any]


class ResultsError(RuntimeError):
    """The results file cannot be read or written."""


def results_key(name: str) -> str:
    if not _NAME.fullmatch(name):
        raise ResultsError(
            f"invalid probe name {name!r}: use 1 to 64 letters, digits, '.', '_' or '-', "
            "starting with a letter or digit"
        )
    return f"probe/{name}/results.jsonl"


def validate_line(line: JsonDict) -> JsonDict:
    """Return ``line`` if it is a well-formed results line, else raise."""
    if not isinstance(line, dict):
        raise ResultsError("a results line is a JSON object")
    missing = [name for name in REQUIRED_FIELDS if name not in line]
    if missing:
        raise ResultsError(f"a results line lacks {', '.join(missing)}")
    if line["schema"] != RESULTS_SCHEMA:
        raise ResultsError(f"unsupported results schema {line['schema']!r}")
    if line["status"] not in FINAL_STATUSES | RETRIED_STATUSES:
        raise ResultsError(f"unknown status {line['status']!r}")
    validate_account_label(line["account"])
    if not isinstance(line["measurement"], bool):
        raise ResultsError("measurement must be true or false")
    return line


def to_json_line(line: JsonDict) -> str:
    """One line of the file. An email address anywhere in it is taken out.

    The account label is checked and can never be an address. An address
    could still arrive inside text the probe did not write, such as a path in
    an error message, and the line is too valuable to refuse: so the address
    is replaced and the line is kept.
    """
    text = json.dumps(validate_line(line), sort_keys=True, allow_nan=False)
    return _EMAIL.sub(_REMOVED, text)


def parse(data: bytes) -> list[JsonDict]:
    """Every line of a results file. Blank lines are ignored."""
    lines: list[JsonDict] = []
    for number, raw in enumerate(data.decode("utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            lines.append(validate_line(json.loads(raw)))
        except (ValueError, TypeError) as error:
            raise ResultsError(
                f"line {number} of the results file cannot be read: {error}"
            ) from error
    return lines


def done_tasks(
    lines: Iterable[JsonDict], *, gpu_type: str, purpose: str, precision: str
) -> dict[str, JsonDict]:
    """The tasks a rerun does not repeat, by key, each with its newest line.

    A line counts only when it was made on the same card type, for the same
    purpose and in the same precision. So a T4 or CPU line never makes an L4
    skip a cell, and a smoke run's line never stands in for a measurement.

    The newest line of a task decides. If it is a result, the task is done.
    If it is an error, the task is tried again, whatever came before it.
    """
    done: dict[str, JsonDict] = {}
    for line in lines:
        if line["kind"] == "session":
            continue
        if (line["gpu_type"], line["purpose"], line["precision"]) != (gpu_type, purpose, precision):
            continue
        if line["status"] in FINAL_STATUSES:
            done[line["key"]] = line
        else:
            done.pop(line["key"], None)
    return done


class ResultsFile:
    """The results of one probe: a local file, and its copy in the store."""

    def __init__(
        self,
        storage: Storage,
        name: str,
        local: Path,
        *,
        clock: Clock | None = None,
        retry_after_seconds: float = RETRY_AFTER_SECONDS,
    ) -> None:
        self._storage = storage
        self._key = results_key(name)
        self._local = local
        self._clock: Clock = clock or SystemClock()
        self._retry_after = retry_after_seconds
        self._failed_at: float | None = None
        self.name = name
        # Why the store's copy is behind, or None when it is up to date.
        self.store_problem: str | None = None

    @property
    def key(self) -> str:
        return self._key

    @property
    def local(self) -> Path:
        return self._local

    def _local_lines(self) -> list[JsonDict]:
        if not self._local.is_file():
            return []
        return parse(self._local.read_bytes())

    def _write_local(self, lines: Iterable[JsonDict]) -> None:
        self._local.parent.mkdir(parents=True, exist_ok=True)
        text = "".join(to_json_line(line) + "\n" for line in lines)
        partial = self._local.with_name(self._local.name + ".partial")
        partial.write_bytes(text.encode("utf-8"))
        partial.replace(self._local)

    def load(self) -> list[JsonDict]:
        """Every line recorded so far: the store's, then any only the local file has.

        The store must answer here. A probe that cannot read what is recorded
        would repeat work that is paid for, so it does not start.
        """
        found = self._storage.get_versioned(self._key)
        stored = parse(b"" if found is None else found.data)
        known = {line["id"] for line in stored}
        waiting = [line for line in self._local_lines() if line["id"] not in known]
        merged = stored + waiting
        self._write_local(merged)
        if waiting:
            self._push()
        return merged

    def append(self, line: JsonDict) -> None:
        """Record one line: in the local file first, then in the store.

        Never raises for the store. If the store cannot be written, the line
        stays in the local file and ``store_problem`` says why. A later call
        tries again, with every line that is still waiting, once the store
        has been left alone for a while.
        """
        text = to_json_line(line)
        self._local.parent.mkdir(parents=True, exist_ok=True)
        with self._local.open("ab") as handle:
            handle.write((text + "\n").encode("utf-8"))
        self._push()

    def _push(self, *, now: bool = False) -> None:
        if (
            not now
            and self._failed_at is not None
            and self._clock.monotonic() - self._failed_at < self._retry_after
        ):
            # The store failed a moment ago. The line is safe on local disk.
            return
        try:
            self._push_once()
        except (StorageError, ResultsError) as error:
            self.store_problem = f"{type(error).__name__}: {error}"
            self._failed_at = self._clock.monotonic()
        else:
            self.store_problem = None
            self._failed_at = None

    def _push_once(self) -> None:
        """Add to the store's file every local line it does not hold."""
        local = self._local_lines()
        for _ in range(_PUSH_TRIES):
            found = self._storage.get_versioned(self._key)
            data = b"" if found is None else found.data
            known = {line["id"] for line in parse(data)}
            waiting = [line for line in local if line["id"] not in known]
            if not waiting:
                return
            if data and not data.endswith(b"\n"):
                data += b"\n"
            added = "".join(to_json_line(line) + "\n" for line in waiting)
            try:
                self._storage.conditional_put(
                    self._key,
                    data + added.encode("utf-8"),
                    expected_version=None if found is None else found.version,
                )
            except VersionConflictError:
                # Someone else wrote, or the refusal was spurious. Read again.
                continue
            return
        raise ResultsError(f"the results file {self._key} in the store kept changing")

    def sync(self) -> bool:
        """Try now to bring the store up to date. True when it is."""
        self._push(now=True)
        return self.store_problem is None
