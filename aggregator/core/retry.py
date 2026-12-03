"""Retry a network call through a transient upstream failure.

A single HTTP 500 from one TickTick project failed two whole ingest runs on
2026-10-02 and woke the failure notifier for an outage that healed by the next
request. Each source owns the judgement of what is transient (it knows its own
transport's error shapes); this module owns the schedule, so every source
backs off the same way.

The schedule is short on purpose. It rides out a blip, not an outage: a source
that is still failing after the last attempt raises exactly as it did before,
and the run reports it.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import TypeVar

log = logging.getLogger(__name__)

T = TypeVar("T")

#: Seconds to wait before each retry. Two retries, so three attempts in all.
DEFAULT_DELAYS: tuple[float, ...] = (2.0, 8.0)

# A SHUTDOWN REQUEST REACHES THE BACKOFF. Sync sources run in worker threads
# that the runner's chunk-boundary stop flag cannot reach, and a source may
# wait out a rate limit for minutes, against the unit's 90 seconds between
# SIGTERM and SIGKILL. ``graceful_shutdown`` sets this event; a wait in
# progress then returns at once and the call gives up, raising the failure it
# was waiting to retry, so the run reports it and exits cleanly.
_stopping = threading.Event()


def request_stop() -> None:
    """Cut every backoff wait short and stop retrying, process-wide."""
    _stopping.set()


def clear_stop() -> None:
    """Re-arm retries, for the next run in the same process."""
    _stopping.clear()


def stop_requested() -> bool:
    return _stopping.is_set()


def _wait_unless_stopped(seconds: float) -> bool:
    """Wait ``seconds``; True when a stop request ended the wait early."""
    return _stopping.wait(seconds)


# Module attribute rather than a direct call so tests can replace it. Returns
# True when the wait was cut short by a stop request.
_sleep: Callable[[float], bool | None] = _wait_unless_stopped


def call_with_retry(
    fn: Callable[[], T],
    *,
    is_transient: Callable[[BaseException], bool],
    what: str,
    delays: tuple[float, ...] = DEFAULT_DELAYS,
) -> T:
    """Return ``fn()``, retrying after each transient failure in ``delays``.

    A failure ``is_transient`` rejects propagates at once; the last transient
    failure propagates once ``delays`` is spent. ``what`` names the call in the
    retry log line and must not carry a credential.
    """
    for delay in delays:
        try:
            return fn()
        except Exception as e:
            if not is_transient(e):
                raise
            if stop_requested():
                raise
            log.warning("%s: transient failure (%s); retrying in %.0fs", what, e, delay)
            if _sleep(delay):
                log.warning("%s: shutdown requested; not retrying", what)
                raise
    return fn()
