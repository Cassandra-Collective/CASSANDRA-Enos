"""Schedules as pure functions of the global step (FR-TRN-02).

Nothing here reads a clock, a session count or any state other than its
arguments, so a resumed run follows exactly the schedule an uninterrupted
run would. ``step`` is the zero-based index of the update about to be made.
"""

from cassandra_enos.config import OptimConfig, ScheduleConfig


def lr_multiplier(step: int, total_steps: int, schedule: ScheduleConfig) -> float:
    """Linear warm-up, a flat middle, then a linear decay to ``final_lr_fraction``."""
    if step < 0:
        raise ValueError("step must not be negative")
    if step < schedule.warmup_steps:
        return (step + 1) / schedule.warmup_steps
    cooldown_steps = int(total_steps * schedule.cooldown_fraction)
    cooldown_start = total_steps - cooldown_steps
    if cooldown_steps == 0 or step < cooldown_start:
        return 1.0
    progress = min((step - cooldown_start) / cooldown_steps, 1.0)
    return 1.0 - progress * (1.0 - schedule.final_lr_fraction)


def muon_momentum(step: int, optim: OptimConfig) -> float:
    """Momentum warmed linearly from its start value to its final value."""
    if step < 0:
        raise ValueError("step must not be negative")
    if optim.muon_momentum_warmup_steps == 0:
        return optim.muon_momentum
    fraction = min(step / optim.muon_momentum_warmup_steps, 1.0)
    return (1.0 - fraction) * optim.muon_momentum_start + fraction * optim.muon_momentum
