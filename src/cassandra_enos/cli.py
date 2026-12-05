"""The ``enos`` command line.

Each SRS command is a subcommand, added by the milestone that implements it.
Built so far: ``config``, ``tokenizer``, ``data``, ``bench``, ``probe``,
``train``, ``relay`` and ``eval``.
"""

import argparse
import os
import re
import signal
import sys
import threading
import tomllib
from collections.abc import Sequence
from pathlib import Path
from types import FrameType
from typing import cast

import torch

from cassandra_enos import __version__
from cassandra_enos.accounts import AccountLabelError
from cassandra_enos.bench import (
    DEFAULT_SIZES,
    BenchError,
    append_to_log,
    format_record,
    run_benchmark,
)
from cassandra_enos.clock import SystemClock
from cassandra_enos.config import Config, ConfigError, named_configs
from cassandra_enos.data import (
    ChecksumMismatchError,
    DataError,
    FetchError,
    ManifestError,
    ShardFormatError,
    ShardStore,
    load_manifest,
)
from cassandra_enos.device import PRECISIONS, DeviceInfo, Precision, PrecisionMismatchError
from cassandra_enos.eval.passline import (
    PassLineError,
    load_pass_line,
    registering_commit,
    require_registered_before,
)
from cassandra_enos.eval.record import RecordError
from cassandra_enos.eval.run_eval import EvalError, evaluate_val_loss
from cassandra_enos.model import (
    MemoryEstimateError,
    check_memory,
    count_parameters,
    estimate_training_memory,
)
from cassandra_enos.probe.harness import (
    DEFAULT_MAX_UNITS,
    DEFAULT_NAME,
    DEFAULT_TASK_TIMEOUT_MINUTES,
    STORE_PATIENCE_SECONDS,
    ProbeError,
    ProbeOptions,
    run_probe,
)
from cassandra_enos.probe.plan import MODES, PlanError, build_plan
from cassandra_enos.probe.plan import describe as describe_plan
from cassandra_enos.probe.results import ResultsError
from cassandra_enos.provenance import UNKNOWN_COMMIT, ProvenanceError, read_code_state, repo_root
from cassandra_enos.pyguard import python_refusal
from cassandra_enos.relay.acceptance import (
    ACCEPTANCE_DIR,
    AcceptanceError,
    GateRunRefusedError,
    accept,
)
from cassandra_enos.relay.accounting import (
    Usage,
    by_account,
    by_gate,
    by_run,
    read_all_run_logs,
)
from cassandra_enos.relay.baton import BatonError, BatonLostError, describe, read_baton
from cassandra_enos.relay.checkpoint import CheckpointError, read_latest
from cassandra_enos.relay.hf import HubStorage
from cassandra_enos.relay.hub import HuggingFaceHub
from cassandra_enos.relay.local import LocalFolderStorage
from cassandra_enos.relay.resume import ResumeRefusedError
from cassandra_enos.relay.runlog import RunLogError, SegmentRecord, read_run_log
from cassandra_enos.relay.storage import Reclaimable, Storage, StorageError
from cassandra_enos.relay.storecheck import check_store
from cassandra_enos.relay.turn import (
    TurnError,
    TurnRequest,
    TurnResult,
    compact_store,
    default_run_name,
    free_baton,
    read_run_info,
    run_turn,
)
from cassandra_enos.state import StateError
from cassandra_enos.tokenizer import load_tokenizer, tokenizer_names

_GIB = 1 << 30
DEFAULT_CACHE_DIR = Path("local") / "cache"
DEFAULT_BENCH_DIR = Path("local") / "bench"
DEFAULT_SCRATCH_DIR = Path("local") / "relay"
DEFAULT_PROBE_DIR = Path("local") / "probe"
DEFAULT_RESULTS_DIR = Path("local") / "results"
STORE_VARIABLE = "ENOS_STORE"
# The exit code of a turn that stopped because the session was taken over.
EXIT_TAKEN_OVER = 3


class CommandError(RuntimeError):
    """A command was given something it cannot work with."""


SHARED_BENCH_LOG = "registry/benchmark_log.jsonl"


def _load_config(name_or_path: str) -> Config:
    if name_or_path.endswith(".toml") or "/" in name_or_path:
        return Config.load(Path(name_or_path))
    return Config.named(name_or_path)


def _config_list(_: argparse.Namespace) -> int:
    for name in named_configs():
        config = Config.named(name)
        print(f"{name:<8} {config.meta.status:<12} {config.meta.description}")
    return 0


def _config_show(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    model = config.model
    parameters = count_parameters(model, config.tokenizer.vocab_size)
    precision: Precision = args.precision or cast(Precision, config.train.precision)
    memory = estimate_training_memory(config, precision)

    print(f"config          {config.meta.name}")
    print(f"status          {config.meta.status}")
    if config.is_provisional:
        print(f"                {config.meta.provisional_reason}")
    print(f"canonical hash  {config.canonical_hash()}")
    print(
        f"model           depth {model.depth}, width {model.width}, {model.n_heads} heads, "
        f"context {model.context_length}"
    )
    print(f"tokenizer       {config.tokenizer.name}, {config.tokenizer.vocab_size:,} tokens")
    print(f"parameters      {parameters.total:,}")
    print(f"  matrices      {parameters.matrix:,}")
    print(f"  embeddings    {parameters.embedding:,}")
    print(f"  output layer  {parameters.unembedding:,}")
    print(f"  scalars       {parameters.scalar:,}")
    print(
        f"memory estimate {memory.total / _GIB:.2f} GiB in {precision} at "
        f"{config.train.micro_batch} sequences per forward pass (arithmetic, not calibrated)"
    )
    print(f"  weights       {memory.weights / _GIB:.2f} GiB")
    print(f"  gradients     {memory.gradients / _GIB:.2f} GiB")
    print(f"  optimizer     {memory.optimizer_state / _GIB:.2f} GiB")
    print(f"  activations   {memory.activations / _GIB:.2f} GiB")

    if args.gpu_memory_gb is not None:
        gpu = DeviceInfo(
            kind="cuda",
            name="stated",
            gpu_type=f"a {args.gpu_memory_gb:g} GB GPU",
            total_memory_bytes=int(args.gpu_memory_gb * 1e9),
            supported_precisions=PRECISIONS,
        )
        try:
            check_memory(memory, gpu, factor=config.train.memory_factor)
        except MemoryEstimateError as error:
            print(f"fit             NO: {error}")
            return 1
        print(
            f"fit             the estimate times {config.train.memory_factor:g} is "
            f"within {args.gpu_memory_gb:g} GB"
        )
    return 0


def _tokenizer(args: argparse.Namespace) -> int:
    tokenizer = load_tokenizer(args.name)
    print(f"tokenizer   {tokenizer.name}")
    print(f"vocab size  {tokenizer.vocab_size}")
    print(f"vocab hash  {tokenizer.vocab_hash}")
    if args.encode is not None:
        print(f"tokens      {tokenizer.encode(args.encode)}")
    return 0


def _manifest_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() or path.exists() else repo_root() / path


def _data_info(args: argparse.Namespace) -> int:
    manifest = load_manifest(_manifest_path(args.manifest))
    print(f"dataset             {manifest.name}")
    print(f"language            {manifest.language}")
    print(f"licence             {manifest.licence}")
    print(f"train shards        {len(manifest.split('train'))}")
    print(f"val shards          {len(manifest.split('val'))}")
    print(f"manifest hash       {manifest.identity_hash()}")
    print(f"val split checksum  {manifest.val_split_checksum()}")
    return 0


def _data_prepare(args: argparse.Namespace) -> int:
    manifest = load_manifest(_manifest_path(args.manifest))
    store = ShardStore(manifest, load_tokenizer(args.tokenizer), Path(args.cache_dir))
    splits = [args.split] if args.split else ["train", "val"]
    for split in splits:
        indices = range(store.count(split)) if args.shards is None else args.shards
        for index in indices:
            if not 0 <= index < store.count(split):
                raise ManifestError(f"the {split} split has no shard {index}")
            tokens = store.tokens(split, index)
            name = manifest.split(split)[index].name
            print(f"{split} {index} {name}: verified, {len(tokens):,} tokens")
    return 0


def _parse_override(text: str) -> tuple[str, object]:
    """Turn ``section.field=value`` into a config override, reading the value as TOML."""
    dotted, separator, raw = text.partition("=")
    if not separator or not dotted:
        raise ConfigError(f"expected section.field=value, got {text!r}")
    try:
        value: object = tomllib.loads(f"value = {raw}")["value"]
    except tomllib.TOMLDecodeError:
        value = raw
    return dotted, value


def _bench(args: argparse.Namespace) -> int:
    config = _load_config(args.config)
    if args.set:
        config = config.with_overrides(dict(_parse_override(item) for item in args.set))
    record = run_benchmark(
        config,
        account=args.account,
        burn_rate=args.burn_rate,
        cache_dir=Path(args.cache_dir),
        sizes=args.sizes,
        steps=args.steps,
        warmup_steps=args.warmup,
        time_budget_seconds=None if args.minutes <= 0 else args.minutes * 60.0,
        compile_model=args.compile,
        allow_dirty=args.allow_dirty,
    )
    print(format_record(record))

    output_dir = Path(args.output_dir)
    stamp = record.date.replace(":", "").replace("-", "")[:15]
    suffix = "-compiled" if record.compiled else ""
    gpu = "".join(char if char.isalnum() else "-" for char in record.gpu_type)
    single = output_dir / f"{stamp}-{record.account}-{gpu}{suffix}.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    single.write_text(record.to_json_line() + "\n", encoding="utf-8", newline="\n")
    append_to_log(output_dir / "benchmark_log.jsonl", record)

    print()
    print(f"Saved to {single}")
    print(f"To share this result, add the line below as a new last line of {SHARED_BENCH_LOG}")
    print("in the repository and commit it:")
    print()
    print(record.to_json_line())
    return 0


def _probe(args: argparse.Namespace) -> int:
    if args.plan:
        if args.grid == "auto":
            raise CommandError("--plan prints one plan: name it with --grid")
        for line in describe_plan(build_plan(args.grid)):
            print(line)
        return 0
    if not args.account:
        raise CommandError("--account is required: a label for the account, never an email")
    report = run_probe(
        # A write that fails is given up on sooner than the relay would: the
        # line is on local disk already, and the GPU is waiting.
        _open_store(args.store, retry_seconds=STORE_PATIENCE_SECONDS),
        ProbeOptions(
            account=args.account,
            burn_rate=args.burn_rate,
            smoke=args.smoke,
            grid=args.grid,
            minutes=args.minutes,
            max_units=args.max_units,
            units_spent=args.units_spent,
            name=args.name,
            scratch=Path(args.scratch_dir),
            allow_dirty=args.allow_dirty,
            redo=args.redo,
            past_first_contact=args.past_first_contact,
            simulate_oom_from=args.simulate_oom_from,
            task_timeout_minutes=args.task_timeout_minutes,
        ),
    )
    return 0 if report.complete else 1


_HUB_REPOSITORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")


def _open_store(
    value: str | None, *, hub_atomic: bool = False, retry_seconds: float | None = None
) -> Storage:
    """The checkpoint store named by ``--store`` or the ENOS_STORE variable.

    ``hf:<organisation>/<name>`` is a Hugging Face repository; the token is
    read by the client library from the HF_TOKEN environment variable, never
    by this program. ``local:<folder>`` or a plain path is a local folder.

    ``hub_atomic`` says whether a baton claim may rely on the Hugging Face
    store's conditional write alone (``relay.hub_conditional_write_atomic``).
    ``retry_seconds`` is how long one write to the Hugging Face store is
    retried; None leaves the store's own five minutes.
    """
    spec = value or os.environ.get(STORE_VARIABLE, "")
    if not spec:
        raise CommandError(
            f"name the checkpoint store with --store or the {STORE_VARIABLE} variable"
        )
    scheme, separator, rest = spec.partition(":")
    if separator and scheme == "hf":
        if not _HUB_REPOSITORY.fullmatch(rest):
            raise CommandError(
                f"a Hugging Face store is named hf:<organisation>/<repository>, not {spec!r}"
            )
        if retry_seconds is None:
            return HubStorage(HuggingFaceHub(rest), atomic=hub_atomic)
        return HubStorage(HuggingFaceHub(rest), atomic=hub_atomic, retry_seconds=retry_seconds)
    return LocalFolderStorage(Path(rest if separator and scheme == "local" else spec))


def _config_with_overrides(args: argparse.Namespace) -> Config:
    config = _load_config(args.config)
    if args.set:
        config = config.with_overrides(dict(_parse_override(item) for item in args.set))
    return config


def _print_turn(result: TurnResult, total_steps: int) -> None:
    record = result.record
    print()
    print(
        f"segment   steps {record.start_step} to {record.end_step} of {total_steps} "
        f"({record.account}, {record.gpu_type}, {record.precision})"
    )
    print(f"stopped   {record.stop_reason}")
    print(
        f"time      {record.seconds / 3600.0:.2f} hours, {record.compute_units:.2f} compute units"
    )
    print(f"speed     {record.tokens_per_second:,.0f} tokens per second")
    if record.overrides:
        print(f"overrides {', '.join(record.overrides)}")
    for failure in result.failed_saves:
        print(f"save failed: {failure}")
    if result.fallback:
        print("resumed from an older checkpoint: the newest failed verification")
    if not result.logged:
        print("run log   NOT written yet: the line waits in the baton for the next claim")
    if result.complete:
        print(f"run       {result.run} is complete; its baton is closed")
    else:
        print(f"run       {result.run} is not complete; the baton is free")


def _train(args: argparse.Namespace) -> int:
    config = _config_with_overrides(args)
    storage = _open_store(args.store, hub_atomic=config.relay.hub_conditional_write_atomic)
    stop = threading.Event()

    def on_interrupt(signum: int, frame: FrameType | None) -> None:
        if stop.is_set():
            raise KeyboardInterrupt
        stop.set()
        print(
            "\nStopping after this step. The segment will save and release the baton. "
            "Interrupt again to abort without saving.",
            flush=True,
        )

    try:
        previous = signal.signal(signal.SIGINT, on_interrupt)
    except ValueError:
        # Not the main thread: no handler, and an interrupt ends the process.
        previous = None
    try:
        result = run_turn(
            storage,
            TurnRequest(
                config=config,
                seed=args.seed,
                account=args.account,
                burn_rate=args.burn_rate,
                hours=args.hours,
                run=args.run or "",
                max_steps=args.max_steps,
                takeover=args.takeover,
                allow_dirty=args.allow_dirty,
                allow_memory_overrun=args.allow_memory_overrun,
                allow_code_change=args.allow_code_change,
                allow_torch_change=args.allow_torch_change,
                resume_after_non_finite=args.resume_after_non_finite,
                compile_model=args.compile,
            ),
            cache_dir=Path(args.cache_dir),
            scratch=Path(args.scratch_dir),
            stop_requested=stop.is_set,
        )
    except BatonLostError as lost:
        print(f"enos: {lost}", file=sys.stderr)
        return EXIT_TAKEN_OVER
    finally:
        if previous is not None:
            signal.signal(signal.SIGINT, previous)
    _print_turn(result, config.train.total_steps)
    return 0


def _line(record: SegmentRecord) -> str:
    flags = [
        name for name, on in (("takeover", record.takeover), ("fallback", record.fallback)) if on
    ]
    flags += list(record.overrides)
    return (
        f"  {record.epoch:>5}  {record.account:<16} {record.gpu_type:<6} "
        f"{record.start_step:>8} to {record.end_step:<8} {record.seconds / 3600.0:>7.2f} h "
        f"{record.compute_units:>8.2f} cu  {record.stop_reason}"
        + (f"  [{', '.join(flags)}]" if flags else "")
    )


def _relay_status(args: argparse.Namespace) -> int:
    storage = _open_store(args.store)
    found = read_baton(storage, args.run)
    if found is None:
        print(f"run {args.run!r} has no baton: nobody has claimed it yet")
        return 0
    baton = found[0]
    text = describe(baton, SystemClock().now())
    print(text[0].upper() + text[1:])
    print(
        f"run        config hash {baton.identity.config_hash[:12]}, seed {baton.identity.seed}, "
        f"{baton.identity.total_steps} steps"
    )
    latest = read_latest(storage, args.run)
    if latest is None or not latest[0].checkpoints:
        print("checkpoint none yet")
    else:
        newest = latest[0].checkpoints[0]
        print(f"checkpoint step {newest.step}, written in epoch {newest.epoch}")
    waiting = len(baton.lost) + len(baton.closed)
    if waiting:
        print(f"run log    {waiting} line(s) wait in the baton for the next claim")
    if isinstance(storage, Reclaimable):
        print(
            f"store      {storage.stored_bytes() / 2**30:.1f} GiB held, all runs and old "
            "versions included"
        )
    lines = read_run_log(storage, args.run)
    print(f"run log    {len(lines)} segment(s)")
    for record in lines:
        print(_line(record))
    return 0


def _relay_free(args: argparse.Namespace) -> int:
    storage = _open_store(args.store)
    try:
        commit = read_code_state().commit
    except ProvenanceError:
        commit = UNKNOWN_COMMIT
    released = free_baton(
        storage,
        args.run,
        account=args.account,
        own_only=args.relay_command == "release",
        clock=SystemClock(),
        code_commit=commit,
        torch_version=torch.__version__,
    )
    print(f"The baton of run {args.run!r} is free. Epoch {released.record.epoch} was used for it.")
    for record in read_run_log(storage, args.run)[-2:]:
        print(_line(record))
    return 0


def _usage_table(title: str, groups: dict[str, Usage]) -> None:
    print(title)
    for name, usage in groups.items():
        hours = ", ".join(f"{gpu} {value:.2f} h" for gpu, value in usage.gpu_hours_by_type.items())
        bound = (
            f"  (lower bound: {usage.lost_segments} lost session(s))"
            if usage.is_lower_bound
            else ""
        )
        print(
            f"  {name:<24} {usage.segments:>3} segment(s)  {usage.compute_units:>9.2f} cu  "
            f"L4 {usage.l4_hours:.2f} h  [{hours or 'no GPU time'}]  "
            f"{usage.tokens_trained:,} tokens{bound}"
        )


def _relay_usage(args: argparse.Namespace) -> int:
    storage = _open_store(args.store)
    records = read_all_run_logs(storage)
    if args.run:
        records = [record for record in records if record.run == args.run]
    if not records:
        print("no run-log line found")
        return 0
    _usage_table("per run", by_run(records))
    _usage_table("per gate", by_gate(records))
    _usage_table("per account", by_account(records))
    return 0


def _relay_compact(args: argparse.Namespace) -> int:
    storage = _open_store(args.store)
    if not isinstance(storage, Reclaimable):
        print("This store frees space when an object is deleted. There is nothing to reclaim.")
        return 0
    return 0 if compact_store(storage, say=print) else 1


def _relay_check_store(args: argparse.Namespace) -> int:
    storage = _open_store(args.store)
    report = check_store(
        storage,
        scratch=Path(args.scratch_dir) / "check-store",
        clock=SystemClock(),
        size_bytes=int(args.size_mb * 1_000_000),
        races=args.races,
        compact=args.compact,
    )
    for line in report.lines():
        print(line)
    print()
    if report.ok:
        print("Every check passed. Paste this report to the team.")
        if isinstance(storage, HubStorage):
            print(
                "If this was the team's repository, relay.hub_conditional_write_atomic may now "
                "be set to true, in one commit."
            )
    else:
        print("At least one check FAILED. Do not start a run on this store. Paste this report.")
    return 0 if report.ok else 1


def _relay_accept(args: argparse.Namespace) -> int:
    storage = _open_store(args.store)
    clock = SystemClock()
    record = accept(
        storage,
        seed_runs=args.seeds,
        relay_run=args.relay,
        mixed_run=args.mixed,
        repeat_run=args.repeat,
        compiled_run=args.compiled,
        compiled_relay_run=args.compiled_relay,
        now=clock.now(),
        not_tested=tuple(args.not_tested or ()),
    )
    notes = list(record.not_tested)
    if not record.on_gpus:
        notes.append("Trained on a CPU: this says nothing about a GPU, bf16 or fp16")
    if record.mixed is None:
        notes.append(
            "No relay with segments on different GPU types was run. It is not required (FR-RLY-17)"
        )
    if record.compiled is None or record.compiled_relay is None:
        notes.append(
            "The compiled run and the compiled relay were not both run: gate runs may not "
            "use torch.compile on this record"
        )
    record = type(record)(**{**record.__dict__, "not_tested": tuple(notes)})

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = record.created_at[:10].replace("-", "")
    path = out_dir / f"{stamp}-{record.code_commit[:12]}.json"
    path.write_text(record.to_json(), encoding="utf-8", newline="\n")

    def verdict(within: bool | None) -> str:
        return "not run" if within is None else ("within" if within else "OUTSIDE")

    print(f"seeds      {', '.join(f'{run.seed}: {run.val_loss:.6f}' for run in record.seeds)}")
    print(f"tolerance  {record.tolerance:.6f} (highest minus lowest)")
    print(f"relay      differs by {record.relay_difference:.6f}: {verdict(record.relay_within)}")
    if record.mixed is not None and record.mixed_difference is not None:
        print(
            f"mixed      differs by {record.mixed_difference:.6f}: "
            f"{verdict(record.mixed_within)} ({', '.join(record.mixed.gpu_types)})"
        )
    else:
        print("mixed      not run (not required)")
    for label, difference, within in (
        ("compiled  ", record.compiled_difference, record.compiled_within),
        ("comp relay", record.compiled_relay_difference, record.compiled_relay_within),
    ):
        if difference is None:
            print(f"{label} not run")
        else:
            print(f"{label} differs by {difference:.6f}: {verdict(within)}")
    if record.repeat_difference is not None:
        print(f"repeat     differs by {record.repeat_difference:.6f} (reported, not judged)")
    if record.repeat_exceeds_tolerance:
        print(
            "WARNING    the same seed run twice differs by more than the five seeds do. The "
            "comparison cannot tell a broken relay from run-to-run noise. Tell the team "
            "before reading the relay's result either way."
        )
    print(f"evaluated  on {record.eval_gpu_type} in {record.eval_precision}")
    print(f"wrote      {path}")
    if record.satisfies_gate_guard:
        print(f"This record lets gate runs start once it is committed under {ACCEPTANCE_DIR}/.")
        if record.satisfies_compiled_guard:
            print("It lets them train with torch.compile too.")
        else:
            print("It does NOT let them train with torch.compile:")
            if record.compiled is None or record.compiled_relay is None:
                print("  the compiled run and the compiled relay were not both run")
            if record.compiled_within is False or record.compiled_relay_within is False:
                print("  a compiled run is OUTSIDE the tolerance")
    else:
        print("This record does NOT let a gate run start (FR-RLY-18):")
        for note in notes:
            print(f"  {note}")
        if not record.relay_within or record.mixed_within is False:
            print("  a relay is outside the tolerance")
    # The exit code is the plain verdict's arithmetic. A compiled run outside
    # the tolerance is printed above and does not fail the command: plain
    # gate runs do not depend on it.
    return 0 if record.relay_within and record.mixed_within is not False else 1


def _eval_val_loss(args: argparse.Namespace) -> int:
    config = _config_with_overrides(args)
    storage = _open_store(args.store, hub_atomic=config.relay.hub_conditional_write_atomic)
    run = args.run or default_run_name(config, args.seed)
    pass_line = None
    pass_line_commit = ""
    if args.pass_line:
        path = Path(args.pass_line).resolve()
        pass_line = load_pass_line(path)
        pass_line_commit = registering_commit(path)
        info = read_run_info(storage, run)
        if info is not None:
            # A pass line is registered before the run it judges (FR-EVL-05).
            require_registered_before(pass_line_commit, str(info["code_commit"]))
    record = evaluate_val_loss(
        storage,
        run,
        config,
        cache_dir=Path(args.cache_dir),
        scratch=Path(args.scratch_dir) / "eval",
        allow_dirty=args.allow_dirty,
        allow_code_change=args.allow_code_change,
        pass_line=pass_line,
        pass_line_commit=pass_line_commit,
        not_tested=tuple(args.not_tested or ()),
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{run}-{record.metric}-step{record.checkpoint_step}.json"
    path.write_text(record.to_json(), encoding="utf-8", newline="\n")

    print(f"run         {run}, step {record.checkpoint_step}")
    print(f"val loss    {record.value:.6f} over {record.val_tokens:,} tokens")
    print(f"measured on {record.eval_gpu_type} in {record.eval_precision}")
    if record.pass_line is not None:
        print(
            f"pass line   {record.pass_line.gate}: {record.metric} {record.pass_line.direction} "
            f"{record.pass_line.threshold} -> {'PASS' if record.passed else 'FAIL'}"
        )
    print("not tested:")
    for note in record.not_tested:
        print(f"  {note}")
    print(f"The record is in the store, and a copy is at {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="enos",
        description="Train, relay and evaluate the Cassandra Enos model.",
    )
    parser.add_argument("--version", action="version", version=f"cassandra-enos {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    config = commands.add_parser("config", help="list named configs or inspect one")
    config_commands = config.add_subparsers(dest="config_command", required=True)
    config_list = config_commands.add_parser("list", help="list the named configs")
    config_list.set_defaults(handler=_config_list)
    config_show = config_commands.add_parser(
        "show", help="print a config's hash, parameter count and memory estimate"
    )
    config_show.add_argument("config", help="a config name such as g1, or a path to a .toml file")
    config_show.add_argument(
        "--gpu-memory-gb", type=float, help="check the memory estimate against this much memory"
    )
    config_show.add_argument(
        "--precision", choices=PRECISIONS, help="estimate for this precision mode"
    )
    config_show.set_defaults(handler=_config_show)

    tokenizer = commands.add_parser("tokenizer", help="load a tokenizer and print its hash")
    tokenizer.add_argument("name", choices=tokenizer_names())
    tokenizer.add_argument("--encode", metavar="TEXT", help="also print the token ids of TEXT")
    tokenizer.set_defaults(handler=_tokenizer)

    data = commands.add_parser("data", help="inspect a dataset, or fetch, verify and tokenise it")
    data_commands = data.add_subparsers(dest="data_command", required=True)
    data_info = data_commands.add_parser("info", help="print a manifest's hash and split checksum")
    data_info.add_argument("manifest", help="path of a dataset manifest")
    data_info.set_defaults(handler=_data_info)
    data_prepare = data_commands.add_parser(
        "prepare", help="fetch shards, verify their checksums and tokenise them"
    )
    data_prepare.add_argument("manifest", help="path of a dataset manifest")
    data_prepare.add_argument("--tokenizer", required=True, choices=tokenizer_names())
    data_prepare.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    data_prepare.add_argument("--split", choices=("train", "val"))
    data_prepare.add_argument("--shards", type=int, nargs="+", metavar="INDEX")
    data_prepare.set_defaults(handler=_data_prepare)

    bench = commands.add_parser(
        "bench", help="run the G0 benchmark and write a benchmark-log record"
    )
    bench.add_argument(
        "--account", required=True, help="a label for your account, never an email address"
    )
    bench.add_argument(
        "--burn-rate",
        required=True,
        type=float,
        metavar="UNITS_PER_HOUR",
        help="compute units per hour this runtime burns, as Colab shows it",
    )
    bench.add_argument("--config", default="bench", help="a config name or a path (default: bench)")
    bench.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_SIZES),
        metavar="N",
        help="batch sizes to try, in increasing order (sequences per forward pass)",
    )
    bench.add_argument("--steps", type=int, default=30, help="timed steps per batch size")
    bench.add_argument("--warmup", type=int, default=5, help="untimed steps before timing")
    bench.add_argument(
        "--minutes", type=float, default=10.0, help="time budget for the sweep; 0 for none"
    )
    bench.add_argument("--compile", action="store_true", help="train with torch.compile")
    bench.add_argument(
        "--allow-dirty",
        action="store_true",
        help="run with uncommitted code changes; the record says so",
    )
    bench.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    bench.add_argument("--output-dir", default=str(DEFAULT_BENCH_DIR))
    bench.add_argument(
        "--set",
        action="append",
        metavar="SECTION.FIELD=VALUE",
        help="override a config field for this benchmark; may be repeated",
    )
    bench.set_defaults(handler=_bench)

    def store_argument(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "--store",
            help="the checkpoint store: hf:<organisation>/<repository> or a folder. "
            f"Default: the {STORE_VARIABLE} variable",
        )

    probe = commands.add_parser(
        "probe",
        help="gate G0: first contact with a GPU, and a grid of model shapes on random tokens",
    )
    probe.add_argument("--account", help="a label for your account, never an email address")
    probe.add_argument(
        "--burn-rate",
        type=float,
        metavar="UNITS_PER_HOUR",
        help="compute units per hour this runtime burns, as Colab shows it. Required to "
        "measure; a smoke run on a free runtime has none",
    )
    probe.add_argument(
        "--smoke",
        action="store_true",
        help="try the software on whatever GPU this is. Measures nothing and counts for nothing",
    )
    probe.add_argument(
        "--grid",
        choices=["auto", *MODES],
        default="auto",
        help="the plan to run. auto: full on an L4, reduced on an A100, tiny on a CPU",
    )
    probe.add_argument(
        "--minutes", type=float, help="how long this session may take (default: the plan's target)"
    )
    probe.add_argument(
        "--max-units",
        type=float,
        default=DEFAULT_MAX_UNITS,
        help="stop before the probe as a whole passes this many compute units",
    )
    probe.add_argument(
        "--units-spent",
        type=float,
        help="units the probe spent before this session, from Colab's balance. The command "
        "also counts earlier sessions by its own clock and uses the larger figure",
    )
    probe.add_argument("--name", default=DEFAULT_NAME, help="the probe's name in the store")
    probe.add_argument("--scratch-dir", default=str(DEFAULT_PROBE_DIR))
    probe.add_argument(
        "--allow-dirty",
        action="store_true",
        help="run with uncommitted code changes; every line says so",
    )
    probe.add_argument(
        "--redo", action="store_true", help="run every task again, whatever is recorded"
    )
    probe.add_argument(
        "--past-first-contact",
        action="store_true",
        help="run the grid although the first contact was not in order",
    )
    probe.add_argument(
        "--simulate-oom-from",
        type=int,
        metavar="MICRO_BATCH",
        help="on the CPU trial only: cells at this micro-batch and above raise out of memory",
    )
    probe.add_argument("--task-timeout-minutes", type=float, default=DEFAULT_TASK_TIMEOUT_MINUTES)
    probe.add_argument(
        "--plan", action="store_true", help="print the plan named by --grid and run nothing"
    )
    store_argument(probe)
    probe.set_defaults(handler=_probe)

    train = commands.add_parser(
        "train", help="take one relay turn: claim, resume, train, save, release"
    )
    train.add_argument("--config", required=True, help="a config name such as g1, or a path")
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--run", help="the run's name (default: <config>-seed<seed>)")
    train.add_argument(
        "--account", required=True, help="a label for your account, never an email address"
    )
    train.add_argument(
        "--burn-rate",
        required=True,
        type=float,
        metavar="UNITS_PER_HOUR",
        help="compute units per hour this runtime burns, as Colab shows it; 0 on a CPU",
    )
    train.add_argument(
        "--hours",
        required=True,
        type=float,
        help="the session time you expect to have; training stops before it to save",
    )
    train.add_argument("--max-steps", type=int, help="stop after this many steps")
    train.add_argument(
        "--takeover",
        action="store_true",
        help="take over a baton that is stale, or your own from a session that died",
    )
    store_argument(train)
    train.add_argument("--compile", action="store_true", help="train with torch.compile")
    for flag, text in (
        ("--allow-dirty", "train with uncommitted code changes"),
        ("--allow-memory-overrun", "train although the memory estimate exceeds the GPU"),
        ("--allow-code-change", "continue a run whose checkpoint was trained on other code"),
        ("--allow-torch-change", "continue a run that started on another PyTorch version"),
        ("--resume-after-non-finite", "continue a run whose last segment hit a non-finite loss"),
    ):
        train.add_argument(flag, action="store_true", help=f"{text}; recorded in the run log")
    train.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    train.add_argument("--scratch-dir", default=str(DEFAULT_SCRATCH_DIR))
    train.add_argument(
        "--set", action="append", metavar="SECTION.FIELD=VALUE", help="override a config field"
    )
    train.set_defaults(handler=_train)

    relay = commands.add_parser("relay", help="the baton, the run log and what the runs cost")
    relay_commands = relay.add_subparsers(dest="relay_command", required=True)
    status = relay_commands.add_parser("status", help="who holds a run's baton, and its segments")
    status.add_argument("--run", required=True)
    store_argument(status)
    status.set_defaults(handler=_relay_status)
    for name, text in (
        ("release", "free your own baton after your session died"),
        ("takeover", "take a stale baton over and free it for whoever trains next"),
    ):
        free = relay_commands.add_parser(name, help=text)
        free.add_argument("--run", required=True)
        free.add_argument("--account", required=True, help="your account's label")
        store_argument(free)
        free.set_defaults(handler=_relay_free)
    usage = relay_commands.add_parser(
        "usage", help="compute units, hours and tokens per run, gate and account"
    )
    usage.add_argument("--run", help="only this run")
    store_argument(usage)
    usage.set_defaults(handler=_relay_usage)
    compact = relay_commands.add_parser(
        "compact", help="reclaim the space deleted checkpoints still hold (Hugging Face store)"
    )
    store_argument(compact)
    compact.set_defaults(handler=_relay_compact)
    check = relay_commands.add_parser(
        "check-store", help="try the checkpoint store and report what works"
    )
    check.add_argument(
        "--size-mb", type=float, default=64.0, help="size of the file uploaded to measure speed"
    )
    check.add_argument("--races", type=int, default=5, help="rounds of two writers at once")
    check.add_argument(
        "--compact",
        action="store_true",
        help="also squash the whole store's history, which cannot be undone",
    )
    check.add_argument("--scratch-dir", default=str(DEFAULT_SCRATCH_DIR))
    store_argument(check)
    check.set_defaults(handler=_relay_check_store)
    accept_command = relay_commands.add_parser(
        "accept", help="compare the relay acceptance runs and write the acceptance record"
    )
    accept_command.add_argument(
        "--seeds", required=True, nargs="+", metavar="RUN", help="the five uninterrupted runs"
    )
    accept_command.add_argument("--relay", required=True, metavar="RUN", help="the relayed run")
    accept_command.add_argument(
        "--mixed", metavar="RUN", help="a relay on mixed GPU types (not required)"
    )
    accept_command.add_argument(
        "--compiled", metavar="RUN", help="the relay's seed, uninterrupted, with torch.compile"
    )
    accept_command.add_argument(
        "--compiled-relay",
        metavar="RUN",
        help="a four-segment relay with torch.compile in every segment",
    )
    accept_command.add_argument("--repeat", metavar="RUN", help="the relay's seed, run again")
    accept_command.add_argument("--not-tested", action="append", metavar="TEXT")
    accept_command.add_argument("--out-dir", default=ACCEPTANCE_DIR)
    store_argument(accept_command)
    accept_command.set_defaults(handler=_relay_accept)

    evaluate = commands.add_parser("eval", help="evaluate a run and write a result record")
    eval_commands = evaluate.add_subparsers(dest="eval_command", required=True)
    val_loss = eval_commands.add_parser(
        "val-loss", help="validation loss of a run's newest checkpoint"
    )
    val_loss.add_argument("--config", required=True, help="the run's config")
    val_loss.add_argument("--seed", type=int, default=0)
    val_loss.add_argument("--run", help="the run's name (default: <config>-seed<seed>)")
    val_loss.add_argument("--pass-line", metavar="PATH", help="a registered pass line to judge by")
    val_loss.add_argument(
        "--not-tested", action="append", metavar="TEXT", help="what this result does not show"
    )
    val_loss.add_argument("--allow-dirty", action="store_true")
    val_loss.add_argument(
        "--allow-code-change",
        action="store_true",
        help="evaluate with code that differs from the code the checkpoint was trained on; "
        "the record says so",
    )
    store_argument(val_loss)
    val_loss.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    val_loss.add_argument("--scratch-dir", default=str(DEFAULT_SCRATCH_DIR))
    val_loss.add_argument("--out-dir", default=str(DEFAULT_RESULTS_DIR))
    val_loss.add_argument(
        "--set", action="append", metavar="SECTION.FIELD=VALUE", help="override a config field"
    )
    val_loss.set_defaults(handler=_eval_val_loss)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    # Checked again here, so the command refuses however it was started. The
    # installed command checks first, in ``entry``, before PyTorch is imported.
    refusal = python_refusal()
    if refusal is not None:
        print(f"enos: error: {refusal}", file=sys.stderr)
        return 2
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0
    try:
        return int(handler(args))
    except (
        AcceptanceError,
        AccountLabelError,
        BatonError,
        BenchError,
        CheckpointError,
        ChecksumMismatchError,
        CommandError,
        ConfigError,
        DataError,
        EvalError,
        FetchError,
        GateRunRefusedError,
        ManifestError,
        MemoryEstimateError,
        PassLineError,
        PlanError,
        PrecisionMismatchError,
        ProbeError,
        ProvenanceError,
        RecordError,
        ResultsError,
        ResumeRefusedError,
        RunLogError,
        ShardFormatError,
        StateError,
        StorageError,
        TurnError,
    ) as error:
        print(f"enos: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
