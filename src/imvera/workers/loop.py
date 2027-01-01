"""When `imvera watch` runs: at start, after file changes have settled, and on an interval.

The loop knows nothing about what a run does; the CLI passes the run in. Changes are
reported from the watcher's thread and stopping from signal handlers, so both only record
the fact and wake the loop.
"""

import logging
import threading
import time
from collections.abc import Callable
from datetime import timedelta
from enum import StrEnum

logger = logging.getLogger(__name__)


class Trigger(StrEnum):
    """Why a run started."""

    START = "start"
    CHANGE = "change"
    """Files under the roots changed, and then nothing changed for the debounce time."""
    INTERVAL = "interval"


type Run = Callable[[Trigger], None]


class WatchLoop:
    def __init__(
        self,
        run: Run,
        *,
        interval: timedelta,
        debounce: timedelta,
    ) -> None:
        """`interval` 0 runs only at start and after changes."""
        self._run = run
        self._interval = interval.total_seconds() or None
        self._debounce = max(0.0, debounce.total_seconds())
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stopping = threading.Event()
        self._last_change: float | None = None
        """When the latest change not yet covered by a run was seen."""

    @property
    def stopping(self) -> bool:
        return self._stopping.is_set()

    def notify_change(self) -> None:
        """Record a change under the roots. Safe to call from any thread."""
        with self._lock:
            self._last_change = time.monotonic()
        self._wake.set()

    def stop(self) -> None:
        """Stop after the current run. Safe to call from any thread and signal handlers."""
        self._stopping.set()
        self._wake.set()

    def run(self, *, once: bool = False) -> None:
        """Run at start, then (unless `once`) whenever a change settled or the interval
        passed, until `stop()`."""
        self._start(Trigger.START)
        next_due = self._next_due()
        while not once and not self._stopping.is_set():
            now = time.monotonic()
            with self._lock:
                last_change = self._last_change
            if last_change is not None and now - last_change >= self._debounce:
                self._start(Trigger.CHANGE)
                next_due = self._next_due()
            elif next_due is not None and now >= next_due:
                self._start(Trigger.INTERVAL)
                next_due = self._next_due()
            else:
                self._wait(self._timeout(now, last_change, next_due))

    def _start(self, trigger: Trigger) -> None:
        # A run covers every change seen so far; changes made while it runs (including its
        # own, e.g. files moved to the trash) lead to another run.
        with self._lock:
            self._last_change = None
        logger.info("Running (%s)", trigger.value)
        self._run(trigger)

    def _next_due(self) -> float | None:
        return None if self._interval is None else time.monotonic() + self._interval

    def _timeout(
        self, now: float, last_change: float | None, next_due: float | None
    ) -> float | None:
        """Seconds until the pending change settles or the next interval run; None (wait
        for a change or stop) while neither is pending."""
        deadlines: list[float] = []
        if next_due is not None:
            deadlines.append(next_due)
        if last_change is not None:
            deadlines.append(last_change + self._debounce)
        return max(0.0, min(deadlines) - now) if deadlines else None

    def _wait(self, timeout: float | None) -> None:
        # A change or stop() wakes the loop early; it re-reads the state either way, so a
        # wake-up cleared here is never lost.
        self._wake.wait(timeout)
        self._wake.clear()
