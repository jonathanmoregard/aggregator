"""Does the aggregator MCP server answer a client? Started the way the client starts it.

Kept out of ``schema_probe.py``, which never runs anything: this check is
nothing but running the server. It is stdlib-only for the same reason that
file is — both are imported by the console script on a session-start budget,
and run as bare files under a plain ``python3``. The JSON-RPC is hand-framed
rather than taken from the MCP SDK for that reason: the SDK is not importable
from a plain ``python3`` and costs a second of imports, while the stdio framing
is one JSON object per line.
"""
from __future__ import annotations

import contextlib
import json
import os
import selectors
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass

SEARCH_TOOL = "aggregator_search_memory"

_PROTOCOL_VERSION = "2025-06-18"
_STOP_GRACE_S = 0.5
_STDERR_TAIL_BYTES = 400


@dataclass(frozen=True)
class Answer:
    reachable: bool
    detail: str


class _NoAnswerError(Exception):
    pass


class _Stdio:
    def __init__(self, proc: subprocess.Popen, timeout_s: float) -> None:
        self._proc = proc
        self._timeout_s = timeout_s
        self._deadline = time.monotonic() + timeout_s
        self._buffer = b""
        self._selector = selectors.DefaultSelector()
        self._selector.register(proc.stdout, selectors.EVENT_READ)

    def send(self, message: dict) -> None:
        try:
            self._proc.stdin.write(json.dumps(message).encode() + b"\n")
            self._proc.stdin.flush()
        except OSError as exc:
            raise _NoAnswerError(f"stopped reading its stdin ({type(exc).__name__})") from exc

    def reply(self, request_id: int, method: str) -> dict:
        while True:
            line, sep, rest = self._buffer.partition(b"\n")
            if sep:
                self._buffer = rest
                message = _parse(line)
                if message is not None and message.get("id") == request_id:
                    return message
                continue
            self._buffer += self._read_chunk(method)

    def _read_chunk(self, method: str) -> bytes:
        remaining = self._deadline - time.monotonic()
        if remaining <= 0 or not self._selector.select(remaining):
            raise _NoAnswerError(f"gave no answer to {method} within {self._timeout_s}s")
        chunk = os.read(self._proc.stdout.fileno(), 65536)
        if not chunk:
            raise _NoAnswerError(f"closed its stdout before answering {method}")
        return chunk


def _parse(line: bytes) -> dict | None:
    try:
        message = json.loads(line)
    except ValueError:
        return None
    return message if isinstance(message, dict) else None


def _error_text(reply: dict) -> str | None:
    error = reply.get("error")
    if error is None:
        return None
    if isinstance(error, dict):
        return str(error.get("message") or error)
    return str(error)


def _handshake(stdio: _Stdio) -> None:
    stdio.send(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": _PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "aggregator-schema-probe", "version": "1"},
            },
        }
    )
    error = _error_text(stdio.reply(1, "initialize"))
    if error is not None:
        raise _NoAnswerError(f"answered initialize with an error: {error}")

    stdio.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
    stdio.send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    reply = stdio.reply(2, "tools/list")
    error = _error_text(reply)
    if error is not None:
        raise _NoAnswerError(f"answered tools/list with an error: {error}")
    tools = (reply.get("result") or {}).get("tools") or []
    names = [t.get("name") for t in tools if isinstance(t, dict)]
    if SEARCH_TOOL not in names:
        raise _NoAnswerError(f"listed no {SEARCH_TOOL} tool (listed: {names})")


def _stop(proc: subprocess.Popen) -> None:
    # The MCP stdio shutdown sequence, applied to the whole process group so a
    # wrapper's children cannot outlive the probe. Signalled before the leader
    # is reaped, so the group id cannot have been reused yet.
    with contextlib.suppress(OSError):
        proc.stdin.close()
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        try:
            proc.wait(timeout=_STOP_GRACE_S)
            break
        except subprocess.TimeoutExpired:
            continue
    proc.wait()


def _tail(stderr) -> str:
    stderr.seek(0, os.SEEK_END)
    stderr.seek(max(0, stderr.tell() - _STDERR_TAIL_BYTES))
    return " ".join(stderr.read().decode("utf-8", "replace").split())


def check(argv: list[str], *, env: dict[str, str], timeout_s: float) -> Answer:
    """Run ``initialize`` then ``tools/list``; reachable only if the search tool is offered."""
    with tempfile.TemporaryFile() as stderr:
        try:
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr,
                env=env,
                start_new_session=True,
            )
        except (OSError, ValueError) as exc:
            return Answer(False, f"could not be started: {exc}")
        try:
            _handshake(_Stdio(proc, timeout_s))
            failure = None
        except _NoAnswerError as exc:
            failure = str(exc)
        finally:
            _stop(proc)
        if failure is None:
            return Answer(True, "")
        if proc.returncode >= 0:
            failure = f"{failure} (exit code {proc.returncode})"
        tail = _tail(stderr)
        if tail:
            failure = f"{failure}; its stderr ends: {tail}"
        return Answer(False, failure)
