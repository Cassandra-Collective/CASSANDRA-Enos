"""The checks a segment must pass before it may continue a run (FR-RLY-09).

A run is its config, seed and code commit. A segment that would continue it
with another config, another seed, other code or another PyTorch would turn
it into a different run halfway through, and its result would mean nothing.

Each check returns the overrides that were used to pass it, as the short
strings the run log records, and raises ``ResumeRefusedError`` otherwise.
Nothing here writes to the store. The turn runs these before it claims the
baton, so a refusal leaves no trace, and again on the checkpoint it actually
loaded.
"""

from collections.abc import Callable, Sequence

from cassandra_enos.provenance import CodeState, ProvenanceError
from cassandra_enos.relay.baton import RunIdentity
from cassandra_enos.relay.runlog import NON_FINITE_LOSS, SegmentRecord
from cassandra_enos.state import JsonDict

# Whether the code that affects results differs between two commits.
CodeComparison = Callable[[str, str], bool]


class ResumeRefusedError(RuntimeError):
    """This session may not continue the run."""


def check_checkpoint(
    manifest: JsonDict,
    *,
    identity: RunIdentity,
    code: CodeState,
    code_differs: CodeComparison,
    allow_code_change: bool,
) -> tuple[str, ...]:
    """Compare a checkpoint's manifest with this session's config, seed and code.

    Config hash and seed must match; nothing overrides that. The code commit
    must be the same, or the two commits must not differ in the code that
    affects results. A difference there is allowed only by the explicit
    override, which is returned so it reaches the run log with both commits.
    """
    step = manifest.get("step")
    if manifest.get("config_hash") != identity.config_hash:
        raise ResumeRefusedError(
            f"the checkpoint at step {step} was trained with config hash "
            f"{str(manifest.get('config_hash'))[:12]}, and this session's config hashes to "
            f"{identity.config_hash[:12]}. Refusing to train."
        )
    if manifest.get("seed") != identity.seed:
        raise ResumeRefusedError(
            f"the checkpoint at step {step} belongs to seed {manifest.get('seed')}, not seed "
            f"{identity.seed}. Refusing to train."
        )

    trained_on = str(manifest.get("code_commit"))
    if trained_on == code.commit:
        return ()
    try:
        differs = code_differs(trained_on, code.commit)
        why = "the code that affects results differs between them"
    except ProvenanceError as error:
        # A commit this checkout does not have cannot be shown to be the same.
        differs = True
        why = f"they could not be compared ({error})"
    if not differs:
        return ()
    if not allow_code_change:
        raise ResumeRefusedError(
            f"the checkpoint at step {step} was trained on commit {trained_on[:12]}, this "
            f"checkout is at {code.commit[:12]}, and {why}. Refusing to train. Check out "
            f"{trained_on[:12]}, or pass the explicit override, which is recorded in the run log."
        )
    return (f"code_change {trained_on[:12]}..{code.commit[:12]}",)


def torch_release(version: str) -> str:
    """A PyTorch version without its build tag: ``2.10.0+cu126`` is ``2.10.0``."""
    return version.split("+")[0]


def check_torch_version(started_with: str | None, now: str, *, allow: bool) -> tuple[str, ...]:
    """Refuse a PyTorch release other than the one the run started on, unless overridden.

    Only the release is compared. The build tag differs between runtimes
    that install the same release, and the installer ignores it too. The
    full string is still written in every run-log line.
    """
    if started_with is None or torch_release(started_with) == torch_release(now):
        return ()
    if not allow:
        raise ResumeRefusedError(
            f"the run started on PyTorch {started_with} and this session has {now}. Refusing "
            "to train. Install the run's version, or pass the explicit override, which is "
            "recorded in the run log."
        )
    return (f"torch_version {started_with}->{now}",)


def check_non_finite(
    lines: Sequence[SegmentRecord], latest_step: int | None, *, allow: bool
) -> tuple[str, ...]:
    """Refuse to repeat a segment that ended on a non-finite loss, unless overridden.

    The guard holds for as long as the run has made no progress since: the
    newest checkpoint is still at the step where that segment ended. Empty
    lines written after it, such as a refusal or a freed baton, do not lift it.
    """
    failed = [line for line in lines if line.stop_reason == NON_FINITE_LOSS]
    if not failed:
        return ()
    last = max(failed, key=lambda line: line.epoch)
    if (latest_step or 0) != last.end_step:
        return ()
    if not allow:
        raise ResumeRefusedError(
            f"the segment of {last.account} (epoch {last.epoch}) stopped on a non-finite loss "
            f"after step {last.end_step}, and the run has not moved since. The same data and "
            "seed are likely to fail the same way. Refusing to train. Look at what happened, "
            "then pass the explicit override, which is recorded in the run log."
        )
    return ("resume_after_non_finite",)
