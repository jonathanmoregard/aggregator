"""The shared transient-retry helper: retry what may heal, raise what won't."""

from __future__ import annotations

import pytest

from aggregator.core import retry


class TransientError(Exception):
    pass


class PermanentError(Exception):
    pass


def _flaky(failures: list[Exception], value="ok"):
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if failures:
            raise failures.pop(0)
        return value

    return fn, calls


def _is_transient(exc: BaseException) -> bool:
    return isinstance(exc, TransientError)


def test_returns_after_transient_failures_heal(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(retry, "_sleep", slept.append)
    fn, calls = _flaky([TransientError("500"), TransientError("500")])
    assert retry.call_with_retry(fn, is_transient=_is_transient, what="x") == "ok"
    assert calls["n"] == 3
    assert slept == list(retry.DEFAULT_DELAYS)


def test_permanent_failure_raises_at_once(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(retry, "_sleep", slept.append)
    fn, calls = _flaky([PermanentError("401")])
    with pytest.raises(PermanentError):
        retry.call_with_retry(fn, is_transient=_is_transient, what="x")
    assert calls["n"] == 1
    assert slept == []


def test_persistent_transient_failure_raises_the_last_error(monkeypatch):
    monkeypatch.setattr(retry, "_sleep", lambda _s: None)
    errs = [TransientError(str(i)) for i in range(len(retry.DEFAULT_DELAYS) + 1)]
    last = errs[-1]
    fn, calls = _flaky(list(errs))
    with pytest.raises(TransientError) as excinfo:
        retry.call_with_retry(fn, is_transient=_is_transient, what="x")
    assert excinfo.value is last
    assert calls["n"] == len(retry.DEFAULT_DELAYS) + 1


def test_each_retry_is_logged(monkeypatch, caplog):
    monkeypatch.setattr(retry, "_sleep", lambda _s: None)
    fn, _ = _flaky([TransientError("boom")])
    with caplog.at_level("WARNING", logger="aggregator.core.retry"):
        retry.call_with_retry(fn, is_transient=_is_transient, what="thing GET /x")
    assert "thing GET /x" in caplog.text
    assert "boom" in caplog.text


# --- a shutdown request ends the backoff, not SIGKILL --------------------------


def test_a_stop_request_ends_the_wait_and_the_retries(monkeypatch):
    # The GitHub source waits minutes out a rate limit, in a worker thread
    # the chunk-boundary stop flag cannot reach, while the unit allows 90s
    # between SIGTERM and SIGKILL. A stop must cut the wait short and give up.
    import threading
    import time

    monkeypatch.setattr(retry, "_sleep", retry._wait_unless_stopped)
    calls = {"n": 0}

    def always_transient():
        calls["n"] += 1
        raise TransientError("rate limited")

    outcome: list[BaseException] = []

    def run():
        try:
            retry.call_with_retry(
                always_transient, is_transient=_is_transient, what="t",
                delays=(60.0, 60.0),
            )
        except BaseException as e:  # noqa: BLE001
            outcome.append(e)

    worker = threading.Thread(target=run)
    started = time.monotonic()
    worker.start()
    time.sleep(0.1)
    try:
        retry.request_stop()
        worker.join(timeout=5)
    finally:
        retry.clear_stop()
    assert not worker.is_alive()
    assert time.monotonic() - started < 5
    assert len(outcome) == 1 and isinstance(outcome[0], TransientError)
    assert calls["n"] == 1


def test_a_cleared_stop_lets_the_next_run_retry_again(monkeypatch):
    retry.request_stop()
    retry.clear_stop()
    waits: list[float] = []
    monkeypatch.setattr(retry, "_sleep", lambda s: waits.append(s) or False)
    fn, calls = _flaky([TransientError("x")])
    assert retry.call_with_retry(fn, is_transient=_is_transient, what="t") == "ok"
    assert calls["n"] == 2


def test_the_shipped_wait_is_the_interruptible_one():
    # conftest stubs ``_sleep`` for every test, so only a fresh interpreter
    # sees the production default. ``time.sleep`` there would pass every other
    # test while SIGTERM silently stopped ending the backoff.
    import subprocess
    import sys

    probe = (
        "from aggregator.core import retry; "
        "assert retry._sleep is retry._wait_unless_stopped, retry._sleep"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)
