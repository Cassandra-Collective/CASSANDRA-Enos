"""Result records: the machine-readable outcome of one evaluation (FR-EVL-06).

A number reaches a report or a model card only from a result record. Each
record says what was measured, on which checkpoint, against which registered
pass line, on what hardware and budget, on how many seeds, and what was not
tested. That last field may not be left empty.
"""

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from cassandra_enos.eval.passline import PassLine

RECORD_SCHEMA = 1


class RecordError(ValueError):
    """A result record is incomplete or inconsistent."""


@dataclass(frozen=True)
class PassLineReference:
    gate: str
    metric: str
    threshold: float
    direction: str
    # The commit that registered the pass line (FR-EVL-05).
    registered_commit: str


@dataclass(frozen=True)
class ResultRecord:
    run: str
    checkpoint_checksum: str
    checkpoint_step: int
    metric: str
    value: float
    # GPU types the run trained on. A relayed run can have more than one.
    gpu_types: tuple[str, ...]
    # Hours on L4 cards only. Hours on every type are in gpu_hours_by_type.
    l4_hours: float
    gpu_hours_by_type: dict[str, float]
    compute_units: float
    tokens_trained: int
    seeds: tuple[int, ...]
    code_commit: str
    config_hash: str
    tokenizer_hash: str
    # What this result does not show. Required, and never empty.
    not_tested: tuple[str, ...]
    created_at: str
    val_split_checksum: str = ""
    val_tokens: int = 0
    pass_line: PassLineReference | None = None
    passed: bool | None = None
    # The device and the precision the evaluation itself ran in. Two losses
    # are only comparable when these agree.
    eval_gpu_type: str = ""
    eval_precision: str = ""
    # The commit of the code that evaluated. ``code_commit`` above is the one
    # the checkpoint was trained on.
    eval_code_commit: str = ""
    # True when the result rests on one seed (FR-EVL-08). Derived from seeds.
    single_seed: bool = field(default=False)
    schema: int = RECORD_SCHEMA

    def __post_init__(self) -> None:
        if not self.seeds:
            raise RecordError("a result record needs at least one seed")
        if not self.not_tested or not all(item.strip() for item in self.not_tested):
            raise RecordError("a result record must say what was not tested")
        if self.single_seed != (len(set(self.seeds)) == 1):
            raise RecordError("single_seed does not match the seeds listed")
        if (self.pass_line is None) != (self.passed is None):
            raise RecordError("passed is set exactly when there is a pass line")

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, indent=1, allow_nan=False) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "ResultRecord":
        data: dict[str, Any] = json.loads(text)
        if data.get("schema") != RECORD_SCHEMA:
            raise RecordError(f"unsupported result-record schema {data.get('schema')!r}")
        pass_line = data.get("pass_line")
        data["pass_line"] = None if pass_line is None else PassLineReference(**pass_line)
        for key in ("gpu_types", "seeds", "not_tested"):
            data[key] = tuple(data[key])
        return cls(**data)


def build_result_record(
    *,
    run: str,
    checkpoint_checksum: str,
    checkpoint_step: int,
    metric: str,
    value: float,
    gpu_hours_by_type: dict[str, float],
    compute_units: float,
    tokens_trained: int,
    seeds: tuple[int, ...],
    code_commit: str,
    config_hash: str,
    tokenizer_hash: str,
    not_tested: tuple[str, ...],
    created_at: float,
    val_split_checksum: str = "",
    val_tokens: int = 0,
    pass_line: PassLine | None = None,
    pass_line_commit: str = "",
    eval_gpu_type: str = "",
    eval_precision: str = "",
    eval_code_commit: str = "",
) -> ResultRecord:
    """Assemble a record, deriving pass or fail and the single-seed label."""
    reference: PassLineReference | None = None
    passed: bool | None = None
    if pass_line is not None:
        if not pass_line_commit:
            raise RecordError("a pass line must come with the commit that registered it")
        if pass_line.metric != metric:
            raise RecordError(
                f"the pass line is for {pass_line.metric!r}, but the result is {metric!r}"
            )
        if pass_line.val_split_checksum and pass_line.val_split_checksum != val_split_checksum:
            raise RecordError("the result was measured on a different validation split")
        reference = PassLineReference(
            gate=pass_line.gate,
            metric=pass_line.metric,
            threshold=pass_line.threshold,
            direction=pass_line.direction,
            registered_commit=pass_line_commit,
        )
        passed = pass_line.passes(value)
    seeds = tuple(seeds)
    not_tested = tuple(not_tested)
    if len(set(seeds)) == 1 and not any("seed" in item.lower() for item in not_tested):
        not_tested = (*not_tested, "Measured on one seed; the spread between seeds is unknown")
    return ResultRecord(
        run=run,
        checkpoint_checksum=checkpoint_checksum,
        checkpoint_step=checkpoint_step,
        metric=metric,
        value=value,
        gpu_types=tuple(sorted(gpu_hours_by_type)),
        l4_hours=gpu_hours_by_type.get("L4", 0.0),
        gpu_hours_by_type=dict(gpu_hours_by_type),
        compute_units=compute_units,
        tokens_trained=tokens_trained,
        seeds=seeds,
        code_commit=code_commit,
        config_hash=config_hash,
        tokenizer_hash=tokenizer_hash,
        not_tested=not_tested,
        created_at=datetime.fromtimestamp(created_at, tz=UTC).isoformat(timespec="seconds"),
        val_split_checksum=val_split_checksum,
        val_tokens=val_tokens,
        pass_line=reference,
        passed=passed,
        eval_gpu_type=eval_gpu_type,
        eval_precision=eval_precision,
        eval_code_commit=eval_code_commit,
        single_seed=len(set(seeds)) == 1,
    )
