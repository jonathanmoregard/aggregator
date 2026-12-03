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
import time
from dataclasses import dataclass

SEARCH_TOOL = "aggregator_search_memory"

_PROTOCOL_VERSION = "2025-06-18"
_STOP_GRACE_S = 0.5
_STDERR_TAIL_BYTES = 400
# The real server's largest message, tools/list, measured 15 KB.
_MAX_FRAME_BYTES = 1024 * 1024


@dataclass(frozen=True)
class Answer:
    # None: no answer before the deadline, which a cold or loaded host can cause on its own.
    reachable: bool | None
    detail: str


class _NoAnswerError(Exception):
    pass


class _TimeoutError(_NoAnswerError):
    pass


class _Stdio:
    def __init__(self, proc: subprocess.Popen, timeout_s: float) -> None:
        self._proc = proc
        self._timeout_s = timeout_s
        self._deadline = time.monotonic() + timeout_s
        self._buffer = b""
        self.stderr_tail = b""
        self._selector = selectors.DefaultSelector()
        self._selector.register(proc.stdout, selectors.EVENT_READ)
        self._selector.register(proc.stderr, selectors.EVENT_READ)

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
                # A server's own request may reuse our id; only a reply lacks "method".
                if message is not None and message.get("id") == request_id and "method" not in message:
                    return message
                continue
            if len(self._buffer) > _MAX_FRAME_BYTES:
                raise _NoAnswerError(
                    f"sent over {_MAX_FRAME_BYTES} bytes without ending a message while answering {method}"
                )
            self._buffer += self._read_stdout(method)

    def _read_stdout(self, method: str) -> bytes:
        while True:
            remaining = self._deadline - time.monotonic()
            ready = self._selector.select(remaining) if remaining > 0 else []
            if not ready:
                raise _TimeoutError(f"gave no answer to {method} within {self._timeout_s}s")
            for key, _ in ready:
                if key.fileobj is self._proc.stderr:
                    self._keep_stderr(os.read(self._proc.stderr.fileno(), 65536))
                    continue
                chunk = os.read(self._proc.stdout.fileno(), 65536)
                if not chunk:
                    raise _NoAnswerError(f"closed its stdout before answering {method}")
                return chunk

    def _keep_stderr(self, chunk: bytes) -> None:
        if not chunk:
            self._selector.unregister(self._proc.stderr)
        self.stderr_tail = (self.stderr_tail + chunk)[-_STDERR_TAIL_BYTES:]

    def drain_stderr(self) -> None:
        # Bounded: a process that left the group may still hold the pipe and keep writing.
        os.set_blocking(self._proc.stderr.fileno(), False)
        with contextlib.suppress(BlockingIOError):
            for _ in range(16):
                chunk = os.read(self._proc.stderr.fileno(), 65536)
                if not chunk:
                    break
                self.stderr_tail = (self.stderr_tail + chunk)[-_STDERR_TAIL_BYTES:]


def _parse(line: bytes) -> dict | None:
    try:
        message = json.loads(line)
    except (ValueError, RecursionError):
        return None
    return message if isinstance(message, dict) else None


def _result(reply: dict, method: str) -> dict:
    error = reply.get("error")
    if error is not None:
        text = (error.get("message") or error) if isinstance(error, dict) else error
        raise _NoAnswerError(f"answered {method} with an error: {text}")
    result = reply.get("result")
    if not isinstance(result, dict):
        raise _NoAnswerError(f"answered {method} with a malformed result: {result!r:.200}")
    return result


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
    _result(stdio.reply(1, "initialize"), "initialize")

    stdio.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
    stdio.send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tools = _result(stdio.reply(2, "tools/list"), "tools/list").get("tools")
    if not isinstance(tools, list):
        raise _NoAnswerError(f"answered tools/list with a malformed tool list: {tools!r:.200}")
    names = [t.get("name") for t in tools if isinstance(t, dict)]
    if SEARCH_TOOL not in names:
        raise _NoAnswerError(f"listed no {SEARCH_TOOL} tool (listed: {names})")


def _stop(proc: subprocess.Popen) -> None:
    # The MCP stdio shutdown sequence, applied to the whole process group so a
    # wrapper's children cannot outlive the probe. SIGKILL follows whatever the
    # leader did, and the leader is reaped only afterwards, so the group id
    # cannot have been reused in between.
    with contextlib.suppress(OSError):
        proc.stdin.close()
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    _wait_unreaped(proc.pid, _STOP_GRACE_S)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


def _wait_unreaped(pid: int, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            if os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is not None:
                return
        except ChildProcessError:
            return
        time.sleep(0.01)


def check(argv: list[str], *, env: dict[str, str], timeout_s: float) -> Answer:
    """Run ``initialize`` then ``tools/list``; reachable only if the search tool is offered."""
    try:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            start_new_session=True,
        )
    except OSError as exc:
        # Not str(exc): its filename is the command after ${VAR} expansion.
        return Answer(False, f"could not be started: {exc.strerror or type(exc).__name__}")
    except ValueError as exc:
        return Answer(False, f"could not be started: {exc}")
    with proc:
        stdio = _Stdio(proc, timeout_s)
        try:
            _handshake(stdio)
            return Answer(True, "")
        except _NoAnswerError as exc:
            failure = exc
        finally:
            _stop(proc)
        stdio.drain_stderr()
    detail = str(failure)
    if proc.returncode >= 0:
        detail = f"{detail} (exit code {proc.returncode})"
    tail = " ".join(stdio.stderr_tail.decode("utf-8", "replace").split())
    if tail:
        detail = f"{detail}; its stderr ends: {tail}"
    return Answer(None if isinstance(failure, _TimeoutError) else False, detail)
