"""Time as an injected dependency.

Checkpoint intervals, time budgets and heartbeat ages all depend on time. The
trainer and the relay layer take a ``Clock`` instead of calling ``time``
directly, so tests can move time forward without sleeping.
"""

import time
from typing import Protocol


class Clock(Protocol):
    def now(self) -> float:
        """Wall-clock time in seconds since the epoch. Used for records."""
        ...

    def monotonic(self) -> float:
        """A clock that never goes backwards. Used for durations."""
        ...

    def sleep(self, seconds: float) -> None:
        """Wait. Used where the relay must give another session time to be seen."""
        ...


class SystemClock:
    def now(self) -> float:
        return time.time()

    def monotonic(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


class FakeClock:
    """A clock that only moves when told to. For tests."""

    def __init__(self, start: float = 1_800_000_000.0) -> None:
        self._now = start

    def now(self) -> float:
        return self._now

    def monotonic(self) -> float:
        return self._now

    def sleep(self, seconds: float) -> None:
        """Waiting only moves this clock forward. Nothing really waits."""
        self.advance(seconds)

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("a clock cannot move backwards")
        self._now += seconds
