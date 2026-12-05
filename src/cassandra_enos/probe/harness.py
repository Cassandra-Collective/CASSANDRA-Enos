"""One session of the shape probe: every task in order, each in its own process (FR-BEN, G0).

    enos probe --account <label> --burn-rate <units per hour>

The harness reads the results file from the store, asks a child process what
this runtime is, picks the plan for the card, and then walks the plan. Every
task runs in a new process, so each configuration meets an empty GPU. After
every task one line goes to the results file. A task the file already holds
for this card is skipped, so a session that ended early is continued by
running the same command again.

What ends a session before the plan does:

- the time target of the plan (60 minutes on an L4, 20 on an A100);
- the unit limit: when the units spent so far, by this harness's clock and
  the rate the person entered, plus the next task, would pass the limit;
- a first contact that is not in order, on a plan that requires it;
- three tasks in a row ending in an error.

The harness never touches the GPU, and this module imports no PyTorch. The
``enos`` command that starts it does import PyTorch, as every command does,
and never initialises CUDA: the card's details come from a child process.

The unit figure is an estimate. The harness knows only the time it has run
itself and the rate it was told; Colab also charges for the time the runtime
was connected before and after. The balance Colab shows is the real figure.
"""

import json
import re
import secrets
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from cassandra_enos.accounts import validate_account_label
from cassandra_enos.clock import Clock, SystemClock
from cassandra_enos.probe.plan import (
    MODES,
    JsonDict,
    Mode,
    Plan,
    PlanError,
    Row,
    build_plan,
    cell_key,
    cell_task,
    checkpoint_task,
    describe,
    environment_task,
    first_contact_task,
    mode_for_card,
    reload_task,
)
from cassandra_enos.probe.results import RESULTS_SCHEMA, ResultsFile, done_tasks
from cassandra_enos.provenance import CodeState, read_code_state, require_clean
from cassandra_enos.relay.storage import Storage

DEFAULT_NAME = "g0"
DEFAULT_MAX_UNITS = 8.0
DEFAULT_TASK_TIMEOUT_MINUTES = 20.0
# How long one write to the store may be retried during a session. The
# relay's own patience is five minutes; here the GPU waits meanwhile, and
# the line is already on local disk.
STORE_PATIENCE_SECONDS = 30.0
# Three tasks in a row that end in an error end the session: something is
# wrong, and going on would spend units on finding nothing out.
ERRORS_IN_A_ROW = 3
# The least time the harness assumes the next task takes, for both budgets.
_LEAST_ALLOWANCE_SECONDS = 60.0
_GIB = 1 << 30
_OUT_OF_MEMORY_WORDS = ("out of memory", "ALLOC_FAILED", "OutOfMemory")

Runner = Callable[[JsonDict], JsonDict]
Say = Callable[[str], None]


def _print(text: str) -> None:
    """Printed at once, so a notebook shows each task as it finishes."""
    print(text, flush=True)


class ProbeError(RuntimeError):
    """The probe cannot start, or cannot go on."""


class TaskError(RuntimeError):
    """A task's process ended without a result."""

    def __init__(self, message: str, *, returncode: int | None = None, output: str = "") -> None:
        super().__init__(message)
        self.returncode = returncode
        self.output = output


@dataclass(frozen=True)
class ProbeOptions:
    account: str
    # Compute units per hour, as Colab shows it. Required on a plan that
    # measures; a smoke run on a free runtime and a CPU trial have none.
    burn_rate: float | None = None
    smoke: bool = False
    # "auto" picks the plan from the card. Otherwise one of plan.MODES.
    grid: str = "auto"
    # Minutes this session may take. None: the plan's own target.
    minutes: float | None = None
    max_units: float = DEFAULT_MAX_UNITS
    # Units G0 has spent before this session, read from Colab's balance. The
    # harness also counts earlier sessions itself, by its own clock, and uses
    # the larger of the two figures.
    units_spent: float | None = None
    name: str = DEFAULT_NAME
    scratch: Path = Path("local") / "probe"
    allow_dirty: bool = False
    # Run every task again, whatever the results file holds.
    redo: bool = False
    # Go on to the grid although the first contact was not in order.
    past_first_contact: bool = False
    # For a CPU trial of the harness only: cells at this micro-batch and
    # above are made to raise PyTorch's out-of-memory error.
    simulate_oom_from: int | None = None
    task_timeout_minutes: float = DEFAULT_TASK_TIMEOUT_MINUTES
    session: str | None = None


@dataclass
class ProbeReport:
    mode: Mode
    purpose: str
    gpu_type: str
    # "complete", or why the session ended early: "time_budget",
    # "unit_budget", "first_contact", "errors" or "interrupted".
    stop_reason: str = "complete"
    ran: int = 0
    skipped: int = 0
    errors: int = 0
    not_reached: list[str] = field(default_factory=list)
    session_seconds: float = 0.0
    units_this_session: float = 0.0
    units_in_total: float = 0.0
    results_local: Path = Path()
    results_key: str = ""
    store_problem: str | None = None

    @property
    def complete(self) -> bool:
        return self.stop_reason == "complete" and not self.errors and not self.not_reached


def _tail(text: str | bytes | None, limit: int = 2000) -> str:
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    return text.strip()[-limit:]


class SubprocessRunner:
    """Runs each task in a new Python process and reads its result file."""

    def __init__(self, scratch: Path, *, timeout_seconds: float, python: str | None = None) -> None:
        self._scratch = scratch.resolve()
        self._timeout = timeout_seconds
        self._python = python or sys.executable
        self._count = 0

    def __call__(self, task: JsonDict) -> JsonDict:
        self._count += 1
        folder = self._scratch / "tasks"
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"{self._count:03d}-" + re.sub(r"[^A-Za-z0-9._-]", "_", task["key"])
        task_path = folder / f"{stem}.task.json"
        result_path = folder / f"{stem}.result.json"
        result_path.unlink(missing_ok=True)
        task_path.write_text(json.dumps(task), encoding="utf-8")
        command = [
            self._python, "-m", "cassandra_enos.probe.worker",
            "--task", str(task_path),
            "--result", str(result_path),
            "--scratch", str(self._scratch),
        ]  # fmt: skip
        try:
            done = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self._timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise TaskError(
                f"no result after {self._timeout:g} seconds; the process was stopped",
                output=_tail(error.stderr),
            ) from error
        if done.returncode != 0 or not result_path.is_file():
            raise TaskError(
                f"the process ended with code {done.returncode} and no result",
                returncode=done.returncode,
                output=_tail(done.stderr),
            )
        result: JsonDict = json.loads(result_path.read_text(encoding="utf-8"))
        return result


def _choose_mode(options: ProbeOptions, env: JsonDict) -> Mode:
    gpu_type, native = env["gpu_type"], bool(env["native_bf16"])
    if options.grid == "auto":
        return mode_for_card(gpu_type, smoke=options.smoke, native_bf16=native)
    if options.grid not in MODES:
        raise ProbeError(f"unknown grid {options.grid!r}: choose auto, {', '.join(MODES)}")
    if options.smoke and options.grid != "smoke":
        raise ProbeError("--smoke and --grid name two plans; give one")
    mode: Mode = options.grid
    if mode in ("full", "reduced"):
        if env["device_kind"] != "cuda":
            raise ProbeError(f"the {mode} grid measures a GPU, and this runtime has none")
        if not native:
            raise ProbeError(
                f"the {mode} grid is bf16, and this runtime's {gpu_type} has no native bf16"
            )
    if mode == "smoke" and env["device_kind"] != "cuda":
        raise ProbeError("the smoke plan is a trial on a GPU, and this runtime has none")
    return mode


def _gib(value: int | float | None) -> str:
    """A size for a person to read. A CPU has no GPU memory to report."""
    if value is None:
        return "n/a"
    if value < _GIB / 100:
        return f"{value / (1 << 20):.2f} MiB"
    return f"{value / _GIB:.2f} GiB"


def _number(value: float | None, unit: str = "") -> str:
    return "n/a" if value is None else f"{value:.4g}{unit}"


def _units_of_earlier_sessions(lines: list[JsonDict], session: str) -> float:
    """Units earlier sessions spent, each by its own clock and its own rate."""
    longest: dict[str, tuple[float, float]] = {}
    for line in lines:
        if line["session"] == session:
            continue
        seconds, rate = float(line["session_seconds"]), float(line["burn_rate"])
        if seconds >= longest.get(line["session"], (-1.0, 0.0))[0]:
            longest[line["session"]] = (seconds, rate)
    return sum(seconds * rate / 3600.0 for seconds, rate in longest.values())


class _Session:
    """The state of one session, and the one way a task is attempted."""

    def __init__(
        self,
        *,
        options: ProbeOptions,
        plan: Plan,
        env: JsonDict,
        code: CodeState,
        results: ResultsFile,
        lines: list[JsonDict],
        runner: Runner,
        clock: Clock,
        started: float,
        say: Say,
    ) -> None:
        self.options = options
        self.plan = plan
        self.env = env
        self.code = code
        self.results = results
        self.runner = runner
        self.clock = clock
        self.started = started
        self.say = say
        self.burn_rate = float(options.burn_rate or 0.0)
        stamp = datetime.fromtimestamp(clock.now(), UTC).strftime("%Y%m%dT%H%M%SZ")
        # The time, and a few random characters: two sessions never share an
        # id, even when they start in the same second, so no line of one can
        # be taken for a line of the other.
        self.session = options.session or f"{stamp}-{secrets.token_hex(3)}"
        if any(line["session"] == self.session for line in lines):
            raise ProbeError(f"the results file already holds a session named {self.session}")
        self.minutes = options.minutes if options.minutes is not None else plan.minutes
        # The larger of the two: the harness's own count leaves out the time
        # a runtime was connected outside this command, and a figure read
        # from the balance may be older than the last session.
        self.spent_before = max(
            _units_of_earlier_sessions(lines, self.session), options.units_spent or 0.0
        )
        self.done: dict[str, JsonDict] = (
            {}
            if options.redo
            else done_tasks(
                lines, gpu_type=env["gpu_type"], purpose=plan.purpose, precision=plan.precision
            )
        )
        self.report = ProbeReport(
            mode=plan.mode,
            purpose=plan.purpose,
            gpu_type=env["gpu_type"],
            results_local=results.local,
            results_key=results.key,
        )
        self._sequence = 0
        self._longest = 0.0
        self._errors_in_a_row = 0
        self.stopped: str | None = None

    # Time and units

    def elapsed(self) -> float:
        return self.clock.monotonic() - self.started

    def units(self, seconds: float) -> float:
        return seconds * self.burn_rate / 3600.0

    def _over_budget(self) -> str | None:
        ahead = self.elapsed() + max(self._longest, _LEAST_ALLOWANCE_SECONDS)
        if self.minutes is not None and ahead > self.minutes * 60.0:
            return "time_budget"
        if self.burn_rate > 0 and self.spent_before + self.units(ahead) > self.options.max_units:
            return "unit_budget"
        return None

    # Lines

    def line(self, task: JsonDict, status: str, seconds: float, **more: object) -> JsonDict:
        self._sequence += 1
        simulated = "simulate_out_of_memory_at_batch" in task
        line: JsonDict = {
            "schema": RESULTS_SCHEMA,
            "id": f"{self.session}-{self._sequence:03d}",
            "session": self.session,
            "date": datetime.fromtimestamp(self.clock.now(), UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "kind": task["kind"],
            "key": task["key"],
            "status": status,
            "plan": self.plan.mode,
            "purpose": self.plan.purpose,
            # True only for a number measured on a GPU by a plan that measures.
            "measurement": (
                self.plan.purpose == "measure"
                and self.env["device_kind"] == "cuda"
                and not simulated
            ),
            "account": self.options.account,
            "gpu_type": self.env["gpu_type"],
            "gpu_name": self.env["gpu_name"],
            "torch_version": self.env["torch_version"],
            "code_commit": self.code.commit,
            "code_dirty": self.code.dirty,
            "burn_rate": self.burn_rate,
            "precision": self.plan.precision,
            "session_seconds": self.elapsed(),
            "seconds": seconds,
            "task": task,
        }
        line.update(more)
        return line

    def record(self, line: JsonDict) -> None:
        self.results.append(line)
        if line["status"] in ("error", "failed"):
            self.done.pop(line["key"], None)
        elif line["kind"] != "session":
            self.done[line["key"]] = line

    # Tasks

    def attempt(self, task: JsonDict, *, again: bool = False) -> JsonDict | None:
        """The task's line: the recorded one, or a new one from running it.

        None when the session has stopped, or stops here; the task is then
        listed as not reached. ``again`` runs the task although it is
        recorded.
        """
        key = task["key"]
        if self.stopped is None:
            recorded = None if again else self.done.get(key)
            if recorded is not None:
                self.report.skipped += 1
                self.say(f"  recorded  {key}: {recorded['status']}")
                return recorded
            self.stopped = self._over_budget()
            if self.stopped is not None:
                self.say(f"  stopping before {key}: {self.why_stopped()}")
        if self.stopped is not None:
            self.report.not_reached.append(key)
            return None

        if self.options.allow_dirty:
            task = {**task, "allow_dirty": True}
        before = self.clock.monotonic()
        try:
            result = self.runner(task)
        except KeyboardInterrupt:
            self.stopped = "interrupted"
            self.report.not_reached.append(key)
            self.say(f"  interrupted during {key}; nothing was recorded for it")
            return None
        except TaskError as error:
            seconds = self.clock.monotonic() - before
            line = self.line(
                task,
                "error",
                seconds,
                error=str(error),
                returncode=error.returncode,
                output=error.output,
                # A hint for the reader, not a status: some out-of-memory
                # failures do not arrive as PyTorch's out-of-memory error.
                looks_like_out_of_memory=any(word in error.output for word in _OUT_OF_MEMORY_WORDS),
            )
        else:
            seconds = self.clock.monotonic() - before
            line = self.line(task, result["status"], seconds, result=result)
        self._longest = max(self._longest, seconds)
        self.record(line)
        self.report.ran += 1
        if line["status"] == "error":
            self.report.errors += 1
            self._errors_in_a_row += 1
            if self._errors_in_a_row >= ERRORS_IN_A_ROW:
                self.stopped = "errors"
        else:
            self._errors_in_a_row = 0
        self.say(f"  {_describe_line(line)}")
        if self.results.store_problem is not None:
            self.say(f"    the store did not take the line ({self.results.store_problem});")
            self.say(f"    it is in {self.results.local} and will be sent with a later one")
        if self.stopped == "errors":
            self.say(f"  stopping: {self.why_stopped()}")
        return line

    def why_stopped(self) -> str:
        if self.stopped == "time_budget":
            return f"the next task could pass this session's {self.minutes:g} minutes"
        if self.stopped == "unit_budget":
            return (
                f"the next task could pass {self.options.max_units:g} compute units "
                f"(spent so far, by the harness's clock: "
                f"{self.spent_before + self.units(self.elapsed()):.2f})"
            )
        if self.stopped == "errors":
            return f"{ERRORS_IN_A_ROW} tasks in a row ended in an error"
        if self.stopped == "first_contact":
            return "the first contact was not in order"
        return str(self.stopped)


def _describe_line(line: JsonDict) -> str:
    key, status, seconds = line["key"], line["status"], line["seconds"]
    result: JsonDict = line.get("result") or {}
    if status == "error":
        last = (line.get("output") or "").strip().splitlines()[-1:] or [""]
        hint = " (looks like out of memory)" if line.get("looks_like_out_of_memory") else ""
        return f"ERROR     {key}: {line.get('error')}{hint} {last[0][:200]}".rstrip()
    if line["kind"] == "cell" and status == "fits":
        return (
            f"fits      {key}: peak {_gib(result.get('peak_allocated_bytes'))} allocated, "
            f"{_gib(result.get('peak_reserved_bytes'))} reserved; "
            f"{result['tokens_per_second']:,.0f} tokens/s; optimizer "
            f"{100 * result['optimizer_share_of_step']:.0f}% of a step ({seconds:.0f} s)"
        )
    if status == "does_not_fit":
        where = result.get("failed_in")
        return f"no fit    {key}: out of memory" + (f" in {where}" if where else "")
    if line["kind"] == "first_contact":
        return (
            f"{status:<9} {key}: loss {_number(result.get('first_loss'))} -> "
            f"{_number(result.get('last_loss'))} in {result.get('steps_trained')} steps; finite "
            f"{result.get('loss_finite')}, falls {result.get('loss_falls')}; checkpoint "
            f"{_gib((result.get('checkpoint_bytes') or {}).get('total'))} saved in "
            f"{_number(result.get('save_seconds'), ' s')}"
        )
    if line["kind"] == "reload":
        return (
            f"{status:<9} {key}: loss on the same batch identical "
            f"{result.get('fixed_batch_loss_identical')} (difference "
            f"{_number(result.get('fixed_batch_loss_difference'))}); the steps after it identical "
            f"{result.get('losses_after_identical')}"
        )
    if line["kind"] == "checkpoint":
        return (
            f"{status:<9} {key}: {_gib((result.get('checkpoint_bytes') or {}).get('total'))} "
            f"saved in {_number(result.get('save_seconds'), ' s')}"
        )
    return f"{status:<9} {key}"


def _largest_that_fits(session: _Session, row: Row) -> tuple[int, JsonDict] | None:
    for micro_batch in sorted(row.micro_batches, reverse=True):
        key = cell_key(row.shape, batch=row.batch, micro_batch=micro_batch, compiled=False)
        line = session.done.get(key)
        if line is not None and line["status"] == "fits":
            return micro_batch, line
    return None


def _first_contact(session: _Session) -> bool:
    """Part A. Returns whether it is in order."""
    plan = session.plan
    first_task = first_contact_task(plan)
    reload_key = reload_task(
        plan, {"fixed_batch_loss_hex": "", "losses_after_hex": [], "checkpoint_checksum": ""}
    )["key"]
    # The two are one unit. Part A is skipped only when both are recorded; if
    # the reload is missing, the checkpoint it needs may be gone with the
    # session that saved it, so the first process runs again as well.
    again = not (first_task["key"] in session.done and reload_key in session.done)
    first = session.attempt(first_task, again=again)
    if first is None:
        session.report.not_reached.append(reload_key)
        return False
    saved: JsonDict = first.get("result") or {}
    if first["status"] == "error" or "fixed_batch_loss_hex" not in saved:
        # No checkpoint to reload.
        return False
    second = session.attempt(reload_task(plan, saved), again=again)
    if second is None:
        return False
    return bool(first["status"] == "ok" and second["status"] == "ok")


def _rows(session: _Session) -> None:
    simulate_from = session.options.simulate_oom_from
    for row in session.plan.rows:
        for micro_batch in row.micro_batches:
            task = cell_task(session.plan, row, micro_batch)
            if simulate_from is not None and micro_batch >= simulate_from:
                # The second micro-batch the trainer reads, so the error is
                # raised inside a training step.
                task["simulate_out_of_memory_at_batch"] = 2
            line = session.attempt(task)
            if line is None or line["status"] != "fits":
                # Not reached, does not fit, or an error: either way nothing
                # larger in this row is tried.
                break


def _compiled(session: _Session) -> None:
    for row in session.plan.compiled:
        found = _largest_that_fits(session, row)
        if found is None:
            if session.stopped is None:
                session.say(
                    f"  no torch.compile cell for {row.shape.label}: no micro-batch of it "
                    "is recorded as fitting"
                )
            continue
        micro_batch, plain = found
        line = session.attempt(cell_task(session.plan, row, micro_batch, compiled=True))
        if line is None or line["status"] != "fits":
            continue
        ours, theirs = line["result"], plain["result"]
        session.say(
            f"    torch.compile on {row.shape.label}: "
            f"{ours['tokens_per_second'] / theirs['tokens_per_second']:.2f} times the plain "
            f"speed; first step {ours['warmup_step_seconds'][0]:.0f} s against "
            f"{theirs['warmup_step_seconds'][0]:.0f} s"
        )


def _summary(session: _Session) -> None:
    say, report, plan = session.say, session.report, session.plan
    say("")
    say(f"Probe {session.results.name}, plan {plan.mode}, on {session.env['gpu_name']}")
    if plan.purpose != "measure" or session.env["device_kind"] != "cuda":
        say("  This was a trial of the software. It measured nothing about a GPU.")
    for row in plan.rows:
        found = _largest_that_fits(session, row)
        note = f"  ({row.stands_for})" if row.stands_for else ""
        if found is None:
            say(f"  {row.shape.label}: no micro-batch recorded as fitting{note}")
            continue
        micro_batch, line = found
        result = line["result"]
        say(
            f"  {row.shape.label}: fits up to micro-batch {micro_batch}, peak "
            f"{_gib(result.get('peak_allocated_bytes'))}, "
            f"{result['tokens_per_second']:,.0f} tokens/s{note}"
        )
    say(
        f"  tasks run {report.ran}, already recorded {report.skipped}, "
        f"errors {report.errors}, not reached {len(report.not_reached)}"
    )
    if report.stop_reason != "complete":
        say(f"  STOPPED EARLY: {session.why_stopped()}")
    for key in report.not_reached:
        say(f"    not reached: {key}")
    if report.errors:
        say("  A task that ended in an error is tried again when the command is run again.")
    say(
        f"  time: {report.session_seconds / 60:.1f} minutes in this command. Units, by this "
        f"clock and the rate given ({session.burn_rate:g} an hour): "
        f"{report.units_this_session:.2f} in this session, {report.units_in_total:.2f} for the "
        "probe so far."
    )
    say("  That figure leaves out the time before and after this command. Colab's balance is")
    say("  the real one: write it down now.")
    say(f"  results: {report.results_local}")
    if report.store_problem is None:
        say(f"  and in the store, at {report.results_key}")
    else:
        say(f"  THE STORE IS BEHIND: {report.store_problem}")
        say("  Download the local file before this runtime ends; it is the only full copy.")


def run_probe(
    storage: Storage,
    options: ProbeOptions,
    *,
    runner: Runner | None = None,
    clock: Clock | None = None,
    code: CodeState | None = None,
    say: Say = _print,
) -> ProbeReport:
    """Run one session of the probe and return what happened."""
    clock = clock or SystemClock()
    started = clock.monotonic()
    validate_account_label(options.account)
    if options.burn_rate is not None and options.burn_rate < 0:
        raise ProbeError("the burn rate cannot be negative")
    code = code or read_code_state()
    require_clean(code, allow_dirty=options.allow_dirty)

    scratch = options.scratch / options.name
    results = ResultsFile(storage, options.name, scratch / "results.jsonl", clock=clock)
    lines = results.load()
    runner = runner or SubprocessRunner(
        scratch, timeout_seconds=options.task_timeout_minutes * 60.0
    )

    try:
        env = runner(environment_task())
    except TaskError as error:
        raise ProbeError(
            f"this runtime could not be read: {error}\n{error.output}".rstrip()
        ) from error
    try:
        plan = build_plan(_choose_mode(options, env))
    except PlanError as error:
        raise ProbeError(str(error)) from error
    if plan.purpose == "measure" and not (options.burn_rate and options.burn_rate > 0):
        raise ProbeError(
            "a plan that measures needs --burn-rate: the compute units per hour Colab shows "
            "for this runtime, greater than zero"
        )
    if options.simulate_oom_from is not None and plan.purpose != "tiny":
        raise ProbeError("an out-of-memory error can be simulated on the CPU trial only")

    session = _Session(
        options=options,
        plan=plan,
        env=env,
        code=code,
        results=results,
        lines=lines,
        runner=runner,
        clock=clock,
        started=started,
        say=say,
    )
    for text in describe(plan):
        say(text)
    say(
        f"on {env['gpu_name']} ({env['gpu_type']}), PyTorch {env['torch_version']}, "
        f"commit {code.commit[:12]}; {len(session.done)} tasks of this plan already recorded"
    )
    session.record(
        session.line(
            environment_task(),
            "ok",
            clock.monotonic() - started,
            kind="session",
            key="session",
            result=env,
            minutes=session.minutes,
            max_units=options.max_units,
            units_spent_before=session.spent_before,
        )
    )

    in_order = True
    if plan.first_contact is not None:
        say("part A: first contact")
        in_order = _first_contact(session)
    if (
        not in_order
        and session.stopped is None
        and plan.first_contact_required
        and not options.past_first_contact
    ):
        session.stopped = "first_contact"
        say("  stopping: the first contact was not in order. The grid was not run.")
        say("  To run the grid regardless, give --past-first-contact.")
    say("part B: the grid")
    _rows(session)
    if plan.compiled:
        say("part B: torch.compile")
        _compiled(session)
    if plan.checkpoint is not None:
        say("part B: checkpoint size")
        session.attempt(checkpoint_task(plan))

    report = session.report
    report.stop_reason = session.stopped or "complete"
    report.session_seconds = session.elapsed()
    report.units_this_session = session.units(report.session_seconds)
    report.units_in_total = session.spent_before + report.units_this_session
    results.sync()
    report.store_problem = results.store_problem
    _summary(session)
    return report
