"""The live half of recall health: does the configured MCP server answer?"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from aggregator.health import mcp_probe
from aggregator.health import schema_probe as sp
from tests.test_schema_health_probe import _fake_tree, _fake_writer, _stamp_cache

_STUB = r'''
import json, os, subprocess, sys, time

mode = sys.argv[1]
TOOLS = [{"name": "aggregator_search_memory", "inputSchema": {"type": "object"}}]

if mode == "exit":
    sys.stderr.write("boom: libfoo.so.1 not found\n")
    sys.exit(3)
if mode == "silent":
    time.sleep(600)
if mode == "grandchild":
    child = subprocess.Popen(["sleep", "600"])
    with open(sys.argv[2], "w") as fh:
        fh.write(str(child.pid))
    time.sleep(600)
if mode == "needs-env" and (os.environ.get("STUB_TOKEN") != "t0k" or sys.argv[2:] != ["--flag"]):
    sys.exit(4)

def send(msg):
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    if msg["method"] == "initialize":
        if mode == "init-error":
            send({"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32603,
                  "message": "Client failed to connect: All connection attempts failed"}})
            continue
        if mode == "notify-first":
            sys.stdout.write("not json at all\n")
            send({"jsonrpc": "2.0", "method": "notifications/message",
                  "params": {"level": "info", "data": "starting"}})
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {
            "protocolVersion": msg["params"]["protocolVersion"], "capabilities": {"tools": {}},
            "serverInfo": {"name": "stub", "version": "0"}}})
    elif msg["method"] == "tools/list":
        tools = [] if mode == "no-search-tool" else TOOLS
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"tools": tools}})
'''

_TIMEOUT_S = 2.0


@pytest.fixture
def stub(tmp_path):
    path = tmp_path / "stub_mcp.py"
    path.write_text(_STUB, encoding="utf-8")

    def argv(*mode: str) -> list[str]:
        return [sys.executable, str(path), *mode]

    return argv


def _check(argv: list[str], env: dict[str, str] | None = None, timeout_s: float = _TIMEOUT_S):
    return mcp_probe.check(argv, env=dict(os.environ) if env is None else env, timeout_s=timeout_s)


def test_a_server_that_completes_the_handshake_is_reachable(stub):
    answer = _check(stub("ok"))
    assert answer.reachable, answer.detail


def test_an_initialize_error_is_unreachable_and_quoted(stub):
    answer = _check(stub("init-error"))
    assert not answer.reachable
    assert "All connection attempts failed" in answer.detail


def test_a_tool_list_without_the_search_tool_is_unreachable(stub):
    # FastMCP's proxy answers tools/list with [] when its backend is gone.
    answer = _check(stub("no-search-tool"))
    assert not answer.reachable
    assert mcp_probe.SEARCH_TOOL in answer.detail


def test_a_server_that_exits_is_unreachable_and_quotes_its_stderr(stub):
    start = time.monotonic()
    answer = _check(stub("exit"))
    assert not answer.reachable
    assert "libfoo.so.1" in answer.detail
    assert time.monotonic() - start < _TIMEOUT_S


def test_a_silent_server_is_unreachable_within_the_bound(stub):
    start = time.monotonic()
    answer = _check(stub("silent"))
    elapsed = time.monotonic() - start
    assert not answer.reachable
    assert str(_TIMEOUT_S) in answer.detail
    assert elapsed < _TIMEOUT_S + 1.5


def test_nothing_the_server_started_outlives_the_probe(stub, tmp_path):
    pid_file = tmp_path / "grandchild.pid"
    answer = _check(stub("grandchild", str(pid_file)), timeout_s=5.0)
    assert not answer.reachable
    pid = int(pid_file.read_text())
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            state = Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0]
        except FileNotFoundError:
            return
        if state == "Z":
            return
        time.sleep(0.05)
    pytest.fail(f"grandchild {pid} still running after the probe returned")


def test_noise_and_notifications_before_the_reply_are_skipped(stub):
    answer = _check(stub("notify-first"))
    assert answer.reachable, answer.detail


def test_a_command_that_cannot_be_started_is_unreachable(tmp_path):
    answer = _check([str(tmp_path / "no-such-binary")])
    assert not answer.reachable
    assert "no-such-binary" in answer.detail


def test_the_real_server_answers_the_probe(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("AGGREGATOR_MCP_BACKEND")}
    env["XDG_DATA_HOME"] = str(tmp_path / "data")
    answer = _check([sys.executable, "-m", "aggregator.mcp"], env=env, timeout_s=60)
    assert answer.reachable, answer.detail


# --- folded into the schema probe's verdict ---------------------------------


def _home_with_server(home: Path, entry: dict | None) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    if entry is not None:
        doc = {"mcpServers": {"research-agent": {"command": "true"}, "aggregator": entry}}
        (home / ".claude.json").write_text(json.dumps(doc), encoding="utf-8")
    return home


def _run_cli(tmp_path: Path, entry: dict | None, *, cache: int = 6):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.update(
        {
            "HOME": str(_home_with_server(tmp_path / "home", entry)),
            "AGGREGATOR_CACHE_DB": str(_stamp_cache(tmp_path / "cache.db", cache)),
            "AGGREGATOR_READER_DIR": str(_fake_tree(tmp_path / "reader", 6)),
            "AGGREGATOR_WRITER_BIN": str(_fake_writer(tmp_path / "writer", 6)),
        }
    )
    proc = subprocess.run(
        [sys.executable, sp.__file__, "--json"],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    return proc, json.loads(proc.stdout) if proc.stdout else None


def _entry(argv: list[str], **extra) -> dict:
    return {"type": "stdio", "command": argv[0], "args": argv[1:], "env": {}, **extra}


def test_cli_reports_an_unreachable_server_with_its_own_state_and_exit_code(stub, tmp_path):
    proc, doc = _run_cli(tmp_path, _entry(stub("init-error")))
    assert proc.returncode == sp.EXIT_UNREACHABLE, proc.stderr
    assert doc["state"] == sp.UNREACHABLE
    assert doc["severity"] == sp.DOWN
    assert doc["server_reachable"] is False
    assert "All connection attempts failed" in doc["summary"]


def test_cli_stays_silent_when_the_configured_server_answers(stub, tmp_path):
    proc, doc = _run_cli(tmp_path, _entry(stub("ok")))
    assert proc.returncode == 0, proc.stderr
    assert doc["state"] == sp.FINE
    assert doc["findings"] == []
    assert doc["server_reachable"] is True


def test_the_server_is_started_with_the_entry_s_args_and_env(stub, tmp_path):
    argv = stub("needs-env", "--flag")
    proc, doc = _run_cli(tmp_path, _entry(argv, env={"STUB_TOKEN": "t0k"}))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert doc["server_reachable"] is True


def test_no_configured_server_means_no_live_check(tmp_path):
    proc, doc = _run_cli(tmp_path, None)
    assert proc.returncode == 0, proc.stderr
    assert doc["state"] == sp.FINE
    assert doc["server_reachable"] is None


def test_unreachable_outranks_dead_and_both_findings_survive(stub, tmp_path):
    proc, doc = _run_cli(tmp_path, _entry(stub("exit")), cache=5)
    assert doc["state"] == sp.UNREACHABLE
    assert set(doc["states"]) == {sp.UNREACHABLE, sp.DEAD}
    assert proc.returncode == sp.EXIT_UNREACHABLE


def test_the_console_script_main_runs_the_live_check(stub, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(_home_with_server(tmp_path / "home", _entry(stub("silent")))))
    monkeypatch.setenv("AGGREGATOR_CACHE_DB", str(_stamp_cache(tmp_path / "cache.db", 6)))
    monkeypatch.setenv("AGGREGATOR_READER_DIR", str(_fake_tree(tmp_path / "reader", 6)))
    monkeypatch.setenv("AGGREGATOR_WRITER_BIN", str(_fake_writer(tmp_path / "writer", 6)))

    start = time.monotonic()
    code = sp.main(["--json"])
    elapsed = time.monotonic() - start

    assert code == sp.EXIT_UNREACHABLE
    assert json.loads(capsys.readouterr().out)["state"] == sp.UNREACHABLE
    # The SessionStart hook kills the probe at 5 s and loses the verdict.
    assert elapsed < 5.0


def test_the_live_probe_imports_nothing_heavy():
    code = (
        "import sys\n"
        "import aggregator.health.mcp_probe\n"
        "heavy = sorted(m for m in sys.modules if m.split('.')[0] in {\n"
        "    'spacy', 'presidio_analyzer', 'presidio_anonymizer', 'fastmcp', 'mcp',\n"
        "    'pydantic', 'anyio', 'httpx',\n"
        "})\n"
        "assert not heavy, heavy\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
