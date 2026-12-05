"""What the shape probe runs and in what order (FR-BEN, gate G0). No model is built here."""

import subprocess
import sys

import pytest

from cassandra_enos.config import Config, ProvisionalConfigError
from cassandra_enos.device import DeviceInfo
from cassandra_enos.model import count_parameters
from cassandra_enos.probe.plan import (
    COMPILED_WARMUP_STEPS,
    FLAGSHIP_SHAPE,
    FLAGSHIP_VOCAB,
    G1_SHAPE,
    G2_SHAPE,
    MICRO_BATCHES,
    MODES,
    Plan,
    PlanError,
    Row,
    Shape,
    build_plan,
    cell_config,
    cell_key,
    cell_task,
    checkpoint_task,
    describe,
    first_contact_task,
    mode_for_card,
    reload_task,
)
from cassandra_enos.run import prepare_synthetic

from .conftest import CLEAN_CODE

T4 = DeviceInfo("cuda", "Tesla T4", "T4", 15 * 10**9, ("fp16", "fp32"))
L4 = DeviceInfo("cuda", "NVIDIA L4", "L4", 22 * 10**9, ("bf16", "fp16", "fp32"))
A100 = DeviceInfo("cuda", "NVIDIA A100-SXM4-40GB", "A100", 40 * 10**9, ("bf16", "fp16", "fp32"))


def shapes(rows: tuple[Row, ...]) -> list[tuple[int, int, int]]:
    return [(row.shape.depth, row.shape.context, row.shape.vocab) for row in rows]


def test_the_full_plan_is_the_owners_grid_with_gate_shapes_first() -> None:
    plan = build_plan("full")
    order = shapes(plan.rows)
    # Gate shapes first: the flagship at both contexts, then G1 and G2.
    assert order[:4] == [
        (24, 2048, 32_768),
        (24, 1024, 32_768),
        (12, 1024, 50_257),
        (16, 1024, 50_257),
    ]
    # The whole grid at the flagship's vocabulary: five depths, two contexts.
    grid = {(depth, context) for depth, context, vocab in order if vocab == FLAGSHIP_VOCAB}
    assert grid == {(d, c) for d in (12, 16, 20, 22, 24) for c in (1024, 2048)}
    assert len(order) == 12
    assert all(row.micro_batches == (1, 2, 4, 8, 16, 32) for row in plan.rows)
    assert all(row.batch == 32 for row in plan.rows)
    assert plan.purpose == "measure"
    assert plan.precision == "bf16"
    assert not plan.allow_mixed_precision
    assert plan.minutes == 60
    assert plan.first_contact is not None
    assert plan.first_contact.config == "bench"
    assert plan.first_contact.steps == 50
    # torch.compile on the three shapes nearest G1, G2 and the flagship.
    assert [row.shape for row in plan.compiled] == [G1_SHAPE, G2_SHAPE, FLAGSHIP_SHAPE]
    assert plan.checkpoint is not None
    assert plan.checkpoint.depth == 24


def test_the_gate_rows_have_the_shapes_of_the_gate_configs() -> None:
    for shape, name in ((G1_SHAPE, "g1"), (G2_SHAPE, "g2")):
        gate = Config.named(name)
        ours = cell_config(
            shape, batch=32, micro_batch=4, precision="bf16", allow_mixed_precision=False
        )
        assert ours.model == gate.model
        assert ours.tokenizer.vocab_size == gate.tokenizer.vocab_size
        # The optimizer and the schedule are the gate's own: nothing is tuned for the probe.
        assert ours.optim == gate.optim
        assert ours.schedule == gate.schedule
        assert ours.train.batch_size == gate.train.batch_size == 32
    enos = Config.named("enos")
    assert (FLAGSHIP_SHAPE.depth, FLAGSHIP_SHAPE.vocab) == (
        enos.model.depth,
        enos.tokenizer.vocab_size,
    )


def test_the_reduced_plan_is_depths_12_and_24_at_both_contexts() -> None:
    plan = build_plan("reduced")
    assert set(shapes(plan.rows)) == {(d, c, 32_768) for d in (12, 24) for c in (1024, 2048)}
    assert shapes(plan.rows)[0] == (24, 2048, 32_768)
    assert plan.minutes == 20
    assert plan.purpose == "measure"
    assert plan.first_contact is None
    assert plan.checkpoint is None


def test_the_smoke_plan_is_a_trial_that_measures_nothing() -> None:
    plan = build_plan("smoke")
    assert plan.purpose == "smoke"
    # A T4 has no bf16, so a smoke run may compute in the card's own precision.
    assert plan.allow_mixed_precision
    assert plan.first_contact is not None
    # A smoke run exists to find what fails, so a failed first contact does not end it.
    assert not plan.first_contact_required
    assert plan.rows[0].micro_batches == (1,)
    assert shapes(plan.rows)[0] == (12, 1024, 32_768)


def test_a_cell_can_never_start_a_run() -> None:
    config = cell_config(
        G1_SHAPE, batch=32, micro_batch=8, precision="bf16", allow_mixed_precision=False
    )
    assert config.meta.status == "provisional"
    assert config.meta.gate == "G0"
    with pytest.raises(ProvisionalConfigError):
        config.require_ready()


@pytest.mark.parametrize(
    ("mode", "device", "precision"),
    [("full", L4, "bf16"), ("reduced", A100, "bf16"), ("smoke", T4, "fp16"), ("smoke", L4, "bf16")],
    ids=["full-L4", "reduced-A100", "smoke-T4", "smoke-L4"],
)
def test_every_cell_of_a_plan_is_accepted_on_its_card(
    mode: str, device: DeviceInfo, precision: str
) -> None:
    """Every config of the real plans is built and checked, without a GPU or a model."""
    plan: Plan = build_plan(mode)  # type: ignore[arg-type]
    tasks = [
        cell_task(plan, row, micro_batch) for row in plan.rows for micro_batch in row.micro_batches
    ]
    tasks += [cell_task(plan, row, 1, compiled=True) for row in plan.compiled]
    if plan.checkpoint is not None:
        tasks.append({**checkpoint_task(plan), "batch": 1, "micro_batch": 1})
    assert tasks
    for task in tasks:
        config = cell_config(
            Shape(**task["shape"]),
            batch=task["batch"],
            micro_batch=task["micro_batch"],
            precision=task["precision"],
            allow_mixed_precision=task["allow_mixed_precision"],
        )
        setup = prepare_synthetic(config, seed=0, device=device, code=CLEAN_CODE)
        assert setup.precision == precision
        assert setup.memory.total > 0
        assert config.train.accumulation_steps * task["micro_batch"] == task["batch"]


def test_a_measuring_plan_is_refused_on_a_card_without_bf16() -> None:
    plan = build_plan("full")
    task = cell_task(plan, plan.rows[0], 1)
    config = cell_config(
        Shape(**task["shape"]),
        batch=32,
        micro_batch=1,
        precision=task["precision"],
        allow_mixed_precision=task["allow_mixed_precision"],
    )
    with pytest.raises(Exception, match="bf16"):
        prepare_synthetic(config, seed=0, device=T4, code=CLEAN_CODE)


def test_the_checkpoint_shape_has_the_flagships_parameters() -> None:
    """Depth 24 has the same parameters at both contexts, so its checkpoint is sized at 1,024."""
    plan = build_plan("full")
    assert plan.checkpoint is not None

    def parameters(shape: Shape) -> int:
        config = cell_config(
            shape, batch=1, micro_batch=1, precision="bf16", allow_mixed_precision=False
        )
        return count_parameters(config.model, config.tokenizer.vocab_size).total

    assert parameters(plan.checkpoint) == parameters(FLAGSHIP_SHAPE) == 931_135_494


def test_the_card_decides_the_plan() -> None:
    assert mode_for_card("cpu", smoke=False, native_bf16=False) == "tiny"
    assert mode_for_card("L4", smoke=False, native_bf16=True) == "full"
    assert mode_for_card("A100", smoke=False, native_bf16=True) == "reduced"
    assert mode_for_card("T4", smoke=True, native_bf16=False) == "smoke"
    assert mode_for_card("L4", smoke=True, native_bf16=True) == "smoke"


def test_a_t4_runs_nothing_unless_it_is_a_smoke_run() -> None:
    with pytest.raises(PlanError, match="nothing else runs"):
        mode_for_card("T4", smoke=False, native_bf16=False)
    with pytest.raises(PlanError, match="--grid"):
        mode_for_card("H100", smoke=False, native_bf16=True)


def test_task_keys_name_the_configuration() -> None:
    plan = build_plan("full")
    task = cell_task(plan, plan.rows[0], 2)
    assert task["key"] == "cell/d24-c2048-v32768-b32-m2-plain"
    assert task["key"] == cell_key(FLAGSHIP_SHAPE, batch=32, micro_batch=2, compiled=False)
    compiled = cell_task(plan, plan.rows[0], 2, compiled=True)
    assert compiled["key"].endswith("-compiled")
    assert compiled["timing"]["warmup_steps"] >= COMPILED_WARMUP_STEPS
    assert task["timing"]["warmup_steps"] == plan.timing.warmup_steps
    # Every key of a plan is its own.
    keys = [cell_task(plan, row, m)["key"] for row in plan.rows for m in MICRO_BATCHES]
    assert len(set(keys)) == len(keys) == 72


def test_part_a_is_two_tasks_and_the_second_carries_what_the_first_saw() -> None:
    plan = build_plan("full")
    first = first_contact_task(plan)
    assert (first["kind"], first["key"]) == ("first_contact", "first_contact/bench")
    saved = {
        "fixed_batch_loss_hex": "0x1.0p-1",
        "losses_after_hex": ["0x1.0p-2"],
        "checkpoint_checksum": "a" * 64,
    }
    second = reload_task(plan, saved)
    assert (second["kind"], second["key"]) == ("reload", "reload/bench")
    assert second["expected"] == saved
    with pytest.raises(PlanError):
        first_contact_task(build_plan("reduced"))
    with pytest.raises(PlanError):
        checkpoint_task(build_plan("reduced"))


def test_the_parent_process_s_modules_import_no_pytorch() -> None:
    """The harness never touches the GPU: a child process measures an empty card."""
    script = "; ".join(
        [
            "import sys",
            "import cassandra_enos.probe.harness, cassandra_enos.probe.plan",
            "import cassandra_enos.probe.results",
            "sys.exit(1 if 'torch' in sys.modules else 0)",
        ]
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, check=False)
    assert done.returncode == 0, done.stderr.decode()


def test_every_plan_can_be_described() -> None:
    for mode in MODES:
        lines = describe(build_plan(mode))
        assert lines[0].startswith(f"plan {mode}:")
    text = "\n".join(describe(build_plan("full")))
    assert "target 60 minutes" in text
    assert "row d24-c2048-v32768, micro-batch 1, 2, 4, 8, 16, 32  (flagship)" in text
    assert "torch.compile on d12-c1024-v50257" in text
    with pytest.raises(PlanError):
        build_plan("everything")  # type: ignore[arg-type]
