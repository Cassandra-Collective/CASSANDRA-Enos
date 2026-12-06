"""What the shape probe runs on a card, and in what order (FR-BEN, gate G0).

The probe has two parts. Part A is a first contact: the real G1-shaped model
trains on one fixed batch, saves a checkpoint, and a fresh process loads it.
Part B is a grid of model shapes on random tokens, each cell in a process of
its own, measuring memory and speed.

This module only describes the work. It imports no PyTorch, so the plan can
be printed and tested anywhere. ``worker`` does one task; ``harness`` runs
them in order and keeps the results file.

The grid, its order and its vocabularies are the owner's decisions of
5 December 2026:

- depths 12, 16, 20, 22 and 24, contexts 1,024 and 2,048, micro-batches
  1 to 32, stopping in each row at the first that does not fit;
- the whole grid at the flagship's vocabulary of 32,768, so cells differ in
  shape only, plus two rows at the real G1 and G2 shapes (GPT-2 vocabulary);
- gate shapes first, so what is lost if the budget ends matters least;
- a reduced grid on the A100: depths 12 and 24, both contexts.

Three more modes are not G0. They are the trial of PyTorch's deterministic
mode that the owner decided on 6 December 2026: the acceptance run's model
trained a few steps, twice, resumed once, in two sessions on two machines,
to see whether a run on a GPU can repeat bit for bit. ``build_plan`` says
what they hold; ``repeat_tasks`` says what a session of them runs.
"""

from dataclasses import asdict, dataclass
from typing import Any, Literal

from cassandra_enos.config import Config

# The flagship's provisional vocabulary, and the GPT-2 vocabulary of G1 and G2.
FLAGSHIP_VOCAB = 32_768
GPT2_VOCAB = 50_257
# Sequences per optimizer step: the baseline every gate config declares.
EFFECTIVE_BATCH = 32
MICRO_BATCHES = (1, 2, 4, 8, 16, 32)

# full: the L4's grid. reduced: the A100's. smoke: a trial of the software on
# any GPU, which measures nothing. tiny: the harness itself, on a CPU.
# repeat: the trial of deterministic mode on a card with native bf16.
# repeat-smoke: the same on any GPU, as a trial of the software.
# repeat-tiny: the same on a CPU, for the tests.
Mode = Literal["full", "reduced", "smoke", "tiny", "repeat", "repeat-smoke", "repeat-tiny"]
MODES: tuple[Mode, ...] = (
    "full", "reduced", "smoke", "tiny", "repeat", "repeat-smoke", "repeat-tiny",
)  # fmt: skip
# The two sessions of a repeat trial. The second runs on another runtime.
PARTS = (1, 2)
# What the children of a repeat trial get in their environment: PyTorch
# asks for it before some CUDA operations will run deterministically.
REPEAT_ENVIRONMENT = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
# The folder, under the probe's scratch folder, where a repeat trial keeps
# its one checkpoint as a local store.
REPEAT_LOCAL_STORE = "repeat-store"
# Whether a line is a measurement, a smoke run's, or a CPU trial of the harness.
Purpose = Literal["measure", "smoke", "tiny"]

JsonDict = dict[str, Any]


class PlanError(ValueError):
    """The probe cannot be planned for this card."""


@dataclass(frozen=True)
class Shape:
    """A model shape and the vocabulary it predicts over."""

    depth: int
    context: int
    vocab: int
    # The two below are the model's defaults. Only the CPU-sized shapes of
    # the tiny plan change them.
    width_per_layer: int = 64
    head_dim: int = 128
    value_embedding_tables: int = 3

    @property
    def label(self) -> str:
        return f"d{self.depth}-c{self.context}-v{self.vocab}"


@dataclass(frozen=True)
class Row:
    """One shape at rising micro-batches, stopped at the first that does not fit."""

    shape: Shape
    micro_batches: tuple[int, ...]
    batch: int = EFFECTIVE_BATCH
    # What the row stands for, for the reader: "flagship", "G1", "G2" or "".
    stands_for: str = ""


@dataclass(frozen=True)
class FirstContact:
    """Part A: a named config trained on one fixed batch, saved and reloaded."""

    config: str
    batch: int
    micro_batch: int
    steps: int
    # Steps trained after the save, in both processes. Their losses agree only
    # if the optimizer state and the data position were restored as well.
    steps_after: int


@dataclass(frozen=True)
class Repeat:
    """The trial of deterministic mode: one named config, trained a few steps.

    The run reads the config's own dataset through the data path every
    run uses. ``overrides`` may change what a card needs to hold the run
    and nothing else.
    """

    config: str
    # Optimizer steps of each run, and the step at which its state is
    # hashed and, in one run, saved. The resumed run trains the rest.
    steps: int
    save_at: int
    # Steps of the run that only lists what has no deterministic form.
    list_steps: int
    overrides: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class Timing:
    """How long one cell trains."""

    # Optimizer steps before timing starts. The first one also allocates the
    # optimizers' state, and with torch.compile it compiles.
    warmup_steps: int
    # Timed optimizer steps: at least this many, then more until
    # ``target_seconds`` have passed, and never more than ``max_steps``.
    min_steps: int
    target_seconds: float
    max_steps: int


@dataclass(frozen=True)
class Plan:
    mode: Mode
    purpose: Purpose
    # The precision the cells ask for, and whether a card without it may use
    # its own (a T4 computes in fp16). Only a smoke run allows that.
    precision: str
    allow_mixed_precision: bool
    first_contact: FirstContact | None
    # Whether a first contact that is not in order stops the session before
    # the grid. The harness has a flag to go on regardless.
    first_contact_required: bool
    rows: tuple[Row, ...]
    # Shapes measured once more with torch.compile, at the largest micro-batch
    # that fitted without it.
    compiled: tuple[Row, ...]
    # The shape whose checkpoint is written and sized, or None.
    checkpoint: Shape | None
    timing: Timing
    # Minutes the whole session should take. A target, not a promise: no GPU
    # speed is known before the probe has run.
    minutes: float | None
    # The trial of deterministic mode, in place of a grid, or None.
    repeat: Repeat | None = None


def _flagship(depth: int, context: int) -> Shape:
    return Shape(depth=depth, context=context, vocab=FLAGSHIP_VOCAB)


G1_SHAPE = Shape(depth=12, context=1024, vocab=GPT2_VOCAB)
G2_SHAPE = Shape(depth=16, context=1024, vocab=GPT2_VOCAB)
FLAGSHIP_SHAPE = _flagship(24, 2048)

# With torch.compile the first steps compile, and a later one can compile
# again, so a compiled cell warms up for at least this many steps.
COMPILED_WARMUP_STEPS = 3
_MEASURED = Timing(warmup_steps=2, min_steps=3, target_seconds=8.0, max_steps=50)
_FIRST_CONTACT = FirstContact(config="bench", batch=8, micro_batch=4, steps=50, steps_after=2)

_TINY = {"width_per_layer": 32, "head_dim": 16, "value_embedding_tables": 1}
TINY_SHAPES = (
    Shape(depth=2, context=64, vocab=300, **_TINY),
    Shape(depth=2, context=128, vocab=300, **_TINY),
)


def _rows(shapes: list[tuple[Shape, str]]) -> tuple[Row, ...]:
    return tuple(
        Row(shape=shape, micro_batches=MICRO_BATCHES, stands_for=stands_for)
        for shape, stands_for in shapes
    )


def build_plan(mode: Mode) -> Plan:
    """The plan of one mode. Rows are in the order they run."""
    if mode == "full":
        return Plan(
            mode=mode,
            purpose="measure",
            precision="bf16",
            allow_mixed_precision=False,
            first_contact=_FIRST_CONTACT,
            first_contact_required=True,
            rows=_rows(
                [
                    # Gate shapes first.
                    (FLAGSHIP_SHAPE, "flagship"),
                    (_flagship(24, 1024), "flagship"),
                    (G1_SHAPE, "G1"),
                    (G2_SHAPE, "G2"),
                    # Then the depths between, and the rest of the grid.
                    (_flagship(20, 2048), ""),
                    (_flagship(20, 1024), ""),
                    (_flagship(22, 2048), ""),
                    (_flagship(22, 1024), ""),
                    (_flagship(16, 2048), ""),
                    (_flagship(16, 1024), ""),
                    (_flagship(12, 2048), ""),
                    (_flagship(12, 1024), ""),
                ]
            ),
            compiled=_rows([(G1_SHAPE, "G1"), (G2_SHAPE, "G2"), (FLAGSHIP_SHAPE, "flagship")]),
            # The flagship's depth at the shorter context. The model has no
            # table of positions, so its parameters, and with them the
            # checkpoint, are the same at both contexts (tested); the shorter
            # one needs less memory to take the one step before the save.
            checkpoint=_flagship(24, 1024),
            timing=_MEASURED,
            minutes=60.0,
        )
    if mode == "reduced":
        return Plan(
            mode=mode,
            purpose="measure",
            precision="bf16",
            allow_mixed_precision=False,
            first_contact=None,
            first_contact_required=False,
            rows=_rows(
                [
                    (FLAGSHIP_SHAPE, "flagship"),
                    (_flagship(24, 1024), "flagship"),
                    (_flagship(12, 2048), ""),
                    (_flagship(12, 1024), ""),
                ]
            ),
            compiled=_rows([(FLAGSHIP_SHAPE, "flagship"), (_flagship(12, 1024), "")]),
            checkpoint=None,
            timing=_MEASURED,
            minutes=20.0,
        )
    if mode == "smoke":
        return Plan(
            mode=mode,
            purpose="smoke",
            precision="bf16",
            allow_mixed_precision=True,
            first_contact=_FIRST_CONTACT,
            # A smoke run exists to find what fails, so it goes on.
            first_contact_required=False,
            rows=(
                # The smallest cell of the grid.
                Row(shape=_flagship(12, 1024), micro_batches=(1,)),
                # A cell no card can hold, so the out-of-memory path is tried
                # on a real GPU before a unit is spent.
                Row(shape=FLAGSHIP_SHAPE, micro_batches=(32,), stands_for="cannot fit"),
            ),
            compiled=(),
            checkpoint=None,
            timing=Timing(warmup_steps=1, min_steps=2, target_seconds=2.0, max_steps=5),
            minutes=20.0,
        )
    if mode == "tiny":
        return Plan(
            mode=mode,
            purpose="tiny",
            precision="fp32",
            allow_mixed_precision=False,
            first_contact=FirstContact(
                config="tiny", batch=8, micro_batch=4, steps=50, steps_after=2
            ),
            first_contact_required=True,
            rows=tuple(
                Row(shape=shape, micro_batches=(1, 2, 4), batch=4, stands_for="tiny")
                for shape in TINY_SHAPES
            ),
            compiled=(),
            checkpoint=TINY_SHAPES[0],
            timing=Timing(warmup_steps=1, min_steps=2, target_seconds=0.0, max_steps=2),
            minutes=None,
        )
    if mode in ("repeat", "repeat-smoke", "repeat-tiny"):
        return _repeat_plan(mode)
    raise PlanError(f"unknown probe mode {mode!r}")


def _repeat_plan(mode: Mode) -> Plan:
    """A plan with no grid: the trial of deterministic mode."""
    if mode == "repeat":
        purpose: Purpose = "measure"
        # Room for nine tasks at a speed nobody has measured. The unit limit,
        # not this target, is what caps the cost.
        precision, mixed, minutes = "bf16", False, 30.0
        # The acceptance run's model and data, as that config has them.
        repeat = Repeat(config="accept", steps=40, save_at=20, list_steps=3)
    elif mode == "repeat-smoke":
        purpose = "smoke"
        precision, mixed, minutes = "bf16", True, 30.0
        repeat = Repeat(
            config="accept",
            steps=10,
            save_at=5,
            list_steps=3,
            # A card without native bf16 computes in its own precision, and
            # a smaller micro-batch leaves a T4 room. Neither is the run a
            # measurement is made on.
            overrides=(
                ("train.allow_mixed_precision", True),
                ("train.micro_batch_size", 4),
            ),
        )
    else:
        purpose = "tiny"
        precision, mixed, minutes = "fp32", False, None
        repeat = Repeat(config="tiny", steps=8, save_at=4, list_steps=2)
    return Plan(
        mode=mode,
        purpose=purpose,
        precision=precision,
        allow_mixed_precision=mixed,
        first_contact=None,
        first_contact_required=False,
        rows=(),
        compiled=(),
        checkpoint=None,
        timing=_MEASURED,
        minutes=minutes,
        repeat=repeat,
    )


def mode_for_card(gpu_type: str, *, smoke: bool, native_bf16: bool) -> Mode:
    """The plan a card gets when none is named.

    A CPU gets the tiny plan, which tries the harness and measures nothing.
    An L4 gets the full grid and an A100 the reduced one. Any GPU runs the
    smoke plan when asked. A T4, or any card without native bf16, runs
    nothing else: gate runs are bf16 on an L4 or an A100, so if neither can
    be selected the probe stops there.
    """
    if gpu_type == "cpu":
        return "tiny"
    if smoke:
        return "smoke"
    if gpu_type == "L4" and native_bf16:
        return "full"
    if gpu_type == "A100" and native_bf16:
        return "reduced"
    if not native_bf16:
        raise PlanError(
            f"this runtime's GPU is a {gpu_type}, which has no native bf16. G0 is measured on "
            "an L4 and an A100 only. If neither can be selected, stop here and report it; "
            "nothing else runs. To try the software on this card, pass --smoke."
        )
    raise PlanError(
        f"this runtime's GPU is a {gpu_type}, and the probe has a grid for the L4 and the A100 "
        "only. Name one with --grid full or --grid reduced if this card should be measured."
    )


# Tasks: what one child process is asked to do, as JSON.


def cell_config(
    shape: Shape, *, batch: int, micro_batch: int, precision: str, allow_mixed_precision: bool
) -> Config:
    """The config of one grid cell, built in code.

    It is provisional, names no tokenizer and no dataset, and so can never
    start a run. The optimizer, the schedule and every model switch are the
    defaults the gate configs use; only the shape is set here.
    """
    return Config.from_dict(
        {
            "meta": {
                "name": f"probe-{shape.label}",
                "description": "A shape-probe cell on random tokens",
                "status": "provisional",
                "provisional_reason": (
                    "A shape-probe cell: random tokens, no tokenizer and no dataset. "
                    "It measures memory and speed and cannot start a run."
                ),
                "gate": "G0",
            },
            "model": {
                "depth": shape.depth,
                "context_length": shape.context,
                "width_per_layer": shape.width_per_layer,
                "head_dim": shape.head_dim,
                "value_embedding_tables": shape.value_embedding_tables,
            },
            "tokenizer": {"name": "probe-random", "vocab_size": shape.vocab, "vocab_hash": ""},
            "train": {
                "batch_size": batch,
                "micro_batch_size": micro_batch,
                # Far more than a cell trains, so the schedule stays flat and
                # the run never reaches its end.
                "total_steps": 1_000_000,
                "precision": precision,
                "allow_mixed_precision": allow_mixed_precision,
            },
            "log": {"log_interval": 1_000_000},
        }
    )


def cell_key(shape: Shape, *, batch: int, micro_batch: int, compiled: bool) -> str:
    return f"cell/{shape.label}-b{batch}-m{micro_batch}-{'compiled' if compiled else 'plain'}"


def environment_task() -> JsonDict:
    return {"kind": "environment", "key": "environment"}


def cell_task(plan: Plan, row: Row, micro_batch: int, *, compiled: bool = False) -> JsonDict:
    timing = asdict(plan.timing)
    if compiled:
        timing["warmup_steps"] = max(timing["warmup_steps"], COMPILED_WARMUP_STEPS)
    return {
        "kind": "cell",
        "key": cell_key(row.shape, batch=row.batch, micro_batch=micro_batch, compiled=compiled),
        "shape": asdict(row.shape),
        "stands_for": row.stands_for,
        "batch": row.batch,
        "micro_batch": micro_batch,
        "compiled": compiled,
        "precision": plan.precision,
        "allow_mixed_precision": plan.allow_mixed_precision,
        "timing": timing,
    }


def first_contact_task(plan: Plan) -> JsonDict:
    contact = plan.first_contact
    if contact is None:
        raise PlanError(f"the {plan.mode} plan has no first contact")
    return {"kind": "first_contact", "key": f"first_contact/{contact.config}", **asdict(contact)}


def reload_task(plan: Plan, saved: JsonDict) -> JsonDict:
    """Part A's second process. ``saved`` is the first process's result."""
    task = first_contact_task(plan)
    task.update(
        {
            "kind": "reload",
            "key": f"reload/{task['config']}",
            "expected": {
                "fixed_batch_loss_hex": saved["fixed_batch_loss_hex"],
                "losses_after_hex": saved["losses_after_hex"],
                "checkpoint_checksum": saved["checkpoint_checksum"],
            },
        }
    )
    return task


def checkpoint_task(plan: Plan) -> JsonDict:
    if plan.checkpoint is None:
        raise PlanError(f"the {plan.mode} plan writes no checkpoint")
    return {
        "kind": "checkpoint",
        "key": f"checkpoint/{plan.checkpoint.label}",
        "shape": asdict(plan.checkpoint),
        "precision": plan.precision,
        "allow_mixed_precision": plan.allow_mixed_precision,
    }


# The trial of deterministic mode: what one session runs.


def repeat_key(part: int, name: str) -> str:
    """A task's key. The part is in it, so the second session, on the same
    kind of card, never takes the first one's line for its own.
    """
    return f"repeat/p{part}/{name}"


def repeat_run_name(probe_name: str) -> str:
    """The run under which the trial's one checkpoint crosses the store."""
    return f"probe-{probe_name}"


def _repeat_base(plan: Plan, part: int, name: str, kind: str) -> JsonDict:
    repeat = plan.repeat
    if repeat is None:
        raise PlanError(f"the {plan.mode} plan has no repeat trial")
    if part not in PARTS:
        raise PlanError(f"a repeat trial has parts 1 and 2, not {part!r}")
    return {
        "kind": kind,
        "key": repeat_key(part, name),
        "part": part,
        "config": repeat.config,
        "overrides": dict(repeat.overrides),
        "environment": dict(REPEAT_ENVIRONMENT),
    }


def repeat_list_task(plan: Plan, part: int) -> JsonDict:
    """A few steps with warnings in place of errors: what has no deterministic form."""
    assert plan.repeat is not None
    task = _repeat_base(plan, part, "list", "repeat_list")
    task["steps"] = plan.repeat.list_steps
    return task


def repeat_run_task(
    plan: Plan,
    part: int,
    name: str,
    *,
    deterministic: bool,
    save: bool = False,
    save_if_missing: bool = False,
    resume: bool = False,
) -> JsonDict:
    """One run from the seed, or the second half of one from the saved checkpoint."""
    assert plan.repeat is not None
    task = _repeat_base(plan, part, name, "repeat_run")
    task.update(
        {
            "deterministic": deterministic,
            "steps": plan.repeat.steps,
            "save_at": plan.repeat.save_at,
            "save": save,
            # Save only when the scratch folder holds no checkpoint yet.
            "save_if_missing": save_if_missing,
            "resume": resume,
        }
    )
    return task


def repeat_forward_task(plan: Plan, part: int, name: str, *, deterministic: bool) -> JsonDict:
    """The saved checkpoint, loaded, and its loss on the validation tokens, forward only."""
    task = _repeat_base(plan, part, name, "repeat_forward")
    task["deterministic"] = deterministic
    return task


def repeat_store_task(plan: Plan, part: int, action: str, *, store: str, run: str) -> JsonDict:
    """The checkpoint to the real store, back from it, or out of it."""
    if action not in ("upload", "download", "remove"):
        raise PlanError(f"unknown store action {action!r}")
    task = _repeat_base(plan, part, action, "repeat_store")
    task.update({"action": action, "store": store, "run": run})
    return task


def repeat_tasks(plan: Plan, part: int, *, store: str, run: str) -> list[JsonDict]:
    """What one session of the trial runs, in order.

    Part 1, on one machine: what has no deterministic form; a run in
    deterministic mode that saves its state half way; the same run again;
    the same pair without deterministic mode, which is expected to differ;
    the deterministic run's second half from the saved state, in a new
    process; the saved state's loss, forward only, in both modes; and the
    saved state to the store. If PyTorch refuses the deterministic run,
    the normal-mode run's state is the one saved, so that what needs no
    deterministic mode is still measured.

    Part 2, on another machine: the saved state back from the store; the
    list again; the run from the seed; its second half from the state the
    first machine saved; that state's loss in both modes; and the state
    out of the store.
    """

    def run_task(name: str, **more: bool) -> JsonDict:
        return repeat_run_task(plan, part, name, **more)

    common_tail = [
        repeat_forward_task(plan, part, "forward-det", deterministic=True),
        repeat_forward_task(plan, part, "forward-plain", deterministic=False),
    ]
    if part == 1:
        return [
            repeat_list_task(plan, part),
            run_task("det-a", deterministic=True, save=True),
            run_task("det-b", deterministic=True),
            # Before the resume: if PyTorch refused the deterministic run, this
            # one's state is the checkpoint, and the rest of the part still has one.
            run_task("plain-a", deterministic=False, save_if_missing=True),
            run_task("plain-b", deterministic=False),
            run_task("det-resume", deterministic=True, resume=True),
            *common_tail,
            repeat_store_task(plan, part, "upload", store=store, run=run),
        ]
    return [
        repeat_store_task(plan, part, "download", store=store, run=run),
        repeat_list_task(plan, part),
        run_task("det-a", deterministic=True),
        run_task("det-resume", deterministic=True, resume=True),
        *common_tail,
        repeat_store_task(plan, part, "remove", store=store, run=run),
    ]


def describe(plan: Plan) -> list[str]:
    """The plan as lines of text, in the order it runs."""
    lines = [f"plan {plan.mode}: {plan.purpose}, {plan.precision}"]
    if plan.minutes is not None:
        lines[0] += f", target {plan.minutes:g} minutes"
    lines.append("  environment")
    if plan.repeat is not None:
        repeat = plan.repeat
        lines.append(
            f"  the trial of deterministic mode: config {repeat.config}, {repeat.steps} steps, "
            f"state saved at step {repeat.save_at}; each task in a new process"
        )
        for part in PARTS:
            names = [task["key"] for task in repeat_tasks(plan, part, store="", run="")]
            lines.append(f"  part {part}: " + ", ".join(name.split("/")[-1] for name in names))
    if plan.first_contact is not None:
        contact = plan.first_contact
        lines.append(
            f"  part A: config {contact.config}, {contact.steps} steps on one fixed batch of "
            f"{contact.batch}, checkpoint, reload in a fresh process"
        )
    for row in plan.rows:
        sizes = ", ".join(str(size) for size in row.micro_batches)
        note = f"  ({row.stands_for})" if row.stands_for else ""
        lines.append(f"  row {row.shape.label}, micro-batch {sizes}{note}")
    for row in plan.compiled:
        lines.append(
            f"  torch.compile on {row.shape.label}, at the largest micro-batch that fitted"
        )
    if plan.checkpoint is not None:
        lines.append(f"  checkpoint of {plan.checkpoint.label}: size and save time")
    return lines
