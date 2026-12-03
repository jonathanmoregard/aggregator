"""The live half of recall health: does the configured MCP server answer?"""
from __future__ import annotations

import json
import os
import signal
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
if mode in ("child-ignores-term", "orphan-ignores-term"):
    subprocess.Popen([sys.executable, "-c",
        "import os, signal, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "open(sys.argv[1], 'w').write(str(os.getpid()))\n"
        "time.sleep(600)\n", sys.argv[2]])
    if mode == "orphan-ignores-term":
        sys.exit(0)
    time.sleep(600)
if mode == "slow-clean-exit":
    def on_term(*_):
        time.sleep(0.2)
        open(sys.argv[2], "w").write("clean")
        sys.exit(0)
    import signal
    signal.signal(signal.SIGTERM, on_term)
    time.sleep(600)
if mode == "stdout-flood-lines":
    while True:
        os.write(1, b"x" * 65535 + b"\n")
if mode == "stdout-flood-raw":
    while True:
        os.write(1, b"x" * 65536)
if mode == "stderr-flood":
    for _ in range(1024):
        os.write(2, b"e" * 65536)
    with open(sys.argv[2], "w") as fh:
        fh.write(str(os.fstat(2).st_size))
if mode == "needs-env" and (os.environ.get("STUB_TOKEN") != "t0k" or sys.argv[2:] != ["--flag"]):
    sys.exit(4)
if mode == "record":
    with open(sys.argv[2], "w") as fh:
        json.dump({"args": sys.argv[3:], "env": {k: os.environ.get(k) for k in ("STUB_E", "STUB_D")}}, fh)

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
        if mode == "init-result-list":
            send({"jsonrpc": "2.0", "id": msg["id"], "result": ["not", "an", "object"]})
            continue
        if mode == "deep-json":
            sys.stdout.write('{"jsonrpc": "2.0", "id": 1, "result": ' + "[" * 100000 + "]" * 100000 + "}\n")
            sys.stdout.flush()
            continue
        if mode == "notify-first":
            sys.stdout.write("not json at all\n")
            send({"jsonrpc": "2.0", "method": "notifications/message",
                  "params": {"level": "info", "data": "starting"}})
        if mode == "request-reusing-ids":
            send({"jsonrpc": "2.0", "id": msg["id"], "method": "ping"})
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {
            "protocolVersion": msg["params"]["protocolVersion"], "capabilities": {"tools": {}},
            "serverInfo": {"name": "stub", "version": "0"}}})
    elif msg["method"] == "tools/list":
        if mode == "request-reusing-ids":
            send({"jsonrpc": "2.0", "id": msg["id"], "method": "ping"})
        result = {"tools": [] if mode == "no-search-tool" else TOOLS}
        if mode == "large-tools-list":
            result = {"tools": [*TOOLS, {"name": "big", "description": "d" * 512 * 1024}]}
        if mode == "tools-result-list":
            result = TOOLS
        if mode == "tools-not-list":
            result = {"tools": 5}
        send({"jsonrpc": "2.0", "id": msg["id"], "result": result})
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
    assert answer.reachable is False
    assert "All connection attempts failed" in answer.detail


def test_a_tool_list_without_the_search_tool_is_unreachable(stub):
    # FastMCP's proxy answers tools/list with [] when its backend is gone.
    answer = _check(stub("no-search-tool"))
    assert answer.reachable is False
    assert mcp_probe.SEARCH_TOOL in answer.detail


def test_a_server_that_exits_is_unreachable_and_quotes_its_stderr(stub):
    start = time.monotonic()
    answer = _check(stub("exit"))
    assert answer.reachable is False
    assert "libfoo.so.1" in answer.detail
    assert time.monotonic() - start < _TIMEOUT_S


def test_a_silent_server_is_undetermined_within_the_bound(stub):
    # A cold, loaded host measured 4.0 s to a live answer, so silence is not proof of an outage.
    start = time.monotonic()
    answer = _check(stub("silent"))
    elapsed = time.monotonic() - start
    assert answer.reachable is None
    assert str(_TIMEOUT_S) in answer.detail
    assert elapsed < _TIMEOUT_S + 1.5


def test_nothing_the_server_started_outlives_the_probe(stub, tmp_path):
    pid_file = tmp_path / "grandchild.pid"
    answer = _check(stub("grandchild", str(pid_file)), timeout_s=5.0)
    assert not answer.reachable
    _assert_gone(int(pid_file.read_text()))


def _assert_gone(pid: int) -> None:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            state = Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0]
        except FileNotFoundError:
            return
        if state == "Z":
            return
        time.sleep(0.05)
    os.kill(pid, signal.SIGKILL)
    pytest.fail(f"process {pid} still running after the probe returned")


@pytest.mark.parametrize("mode", ["child-ignores-term", "orphan-ignores-term"])
def test_a_child_that_ignores_sigterm_is_killed(stub, tmp_path, mode):
    pid_file = tmp_path / "child.pid"
    answer = _check(stub(mode, str(pid_file)), timeout_s=1.5)
    assert not answer.reachable
    _assert_gone(int(pid_file.read_text()))


def test_a_server_gets_the_stop_grace_to_exit_on_sigterm(stub, tmp_path):
    marker = tmp_path / "exited"
    _check(stub("slow-clean-exit", str(marker)), timeout_s=1.0)
    assert marker.read_text() == "clean"


@pytest.mark.parametrize("mode", ["tools-result-list", "tools-not-list", "init-result-list"])
def test_a_malformed_reply_is_unreachable(stub, mode):
    answer = _check(stub(mode))
    assert answer.reachable is False
    assert "malformed" in answer.detail


def test_a_reply_too_deeply_nested_to_parse_is_not_a_crash(stub):
    answer = _check(stub("deep-json"), timeout_s=1.0)
    assert not answer.reachable


@pytest.mark.parametrize("mode", ["stdout-flood-lines", "stdout-flood-raw"])
def test_a_server_flooding_stdout_is_cut_off_at_the_deadline(stub, mode):
    start = time.monotonic()
    answer = _check(stub(mode), timeout_s=1.0)
    assert not answer.reachable
    assert time.monotonic() - start < 2.5


def test_an_unended_stdout_frame_is_given_up_at_the_size_cap(stub):
    start = time.monotonic()
    answer = _check(stub("stdout-flood-raw"), timeout_s=5.0)
    assert answer.reachable is False
    assert "without ending a message" in answer.detail
    assert time.monotonic() - start < 2.0


def test_a_reply_spanning_many_reads_is_still_accepted(stub):
    answer = _check(stub("large-tools-list"))
    assert answer.reachable, answer.detail


def test_server_stderr_is_drained_and_not_stored(stub, tmp_path):
    report = tmp_path / "stderr-size"
    answer = _check(stub("stderr-flood", str(report)), timeout_s=10.0)
    assert answer.reachable, answer.detail
    # A file grows with every byte the server writes; a drained pipe does not.
    assert int(report.read_text()) < 1024 * 1024


def test_noise_and_notifications_before_the_reply_are_skipped(stub):
    answer = _check(stub("notify-first"))
    assert answer.reachable, answer.detail


def test_a_server_request_reusing_the_probe_s_id_is_not_taken_for_the_reply(stub):
    # Each side numbers its own requests, so a server's ping may carry id 1 or 2.
    answer = _check(stub("request-reusing-ids"))
    assert answer.reachable, answer.detail


def test_a_command_that_cannot_be_started_is_unreachable(tmp_path):
    answer = _check([str(tmp_path / "no-such-binary")])
    assert answer.reachable is False
    assert "No such file or directory" in answer.detail


def test_the_real_server_answers_the_probe(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("AGGREGATOR_MCP_BACKEND")}
    env["XDG_DATA_HOME"] = str(tmp_path / "data")
    answer = _check([sys.executable, "-m", "aggregator.mcp"], env=env, timeout_s=60)
    assert answer.reachable, answer.detail


# --- folded into the schema probe's verdict ---------------------------------


def _home_with_server(home: Path, entry: object) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    if entry is not None:
        doc = {"mcpServers": {"research-agent": {"command": "true"}, "aggregator": entry}}
        (home / ".claude.json").write_text(json.dumps(doc), encoding="utf-8")
    return home


def _run_cli(
    tmp_path: Path,
    entry: object,
    *,
    cache: int = 6,
    reader_override: bool = True,
    extra_env: dict[str, str] | None = None,
):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("AGGREGATOR_READER_DIR", None)
    env.update(
        {
            "HOME": str(_home_with_server(tmp_path / "home", entry)),
            "AGGREGATOR_CACHE_DB": str(_stamp_cache(tmp_path / "cache.db", cache)),
            "AGGREGATOR_WRITER_BIN": str(_fake_writer(tmp_path / "writer", 6)),
            **(extra_env or {}),
        }
    )
    if reader_override:
        env["AGGREGATOR_READER_DIR"] = str(_fake_tree(tmp_path / "reader", 6))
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


def test_variable_references_are_expanded_as_claude_code_expands_them(stub, tmp_path):
    # Observed from Claude Code 2.1.335 starting a ~/.claude.json entry: an empty
    # variable counts as set, and an unresolvable reference is passed as written.
    python, script, _ = stub("record")
    record = tmp_path / "launch.json"
    entry = {
        "command": "${STUB_PYTHON}",
        "args": [script, "record", "${STUB_OUT}", "${STUB_SET}", "${STUB_EMPTY:-dflt}",
                 "${STUB_UNSET:-dflt}", "${STUB_UNSET}", "${STUB_UNSET:-unterminated"],
        "env": {"STUB_E": "${STUB_SET}", "STUB_D": "${STUB_UNSET:-envdflt}"},
    }
    extra_env = {"STUB_PYTHON": python, "STUB_OUT": str(record), "STUB_SET": "val", "STUB_EMPTY": ""}
    proc, doc = _run_cli(tmp_path, entry, extra_env=extra_env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(record.read_text()) == {
        "args": ["val", "", "dflt", "${STUB_UNSET}", "${STUB_UNSET:-unterminated"],
        "env": {"STUB_E": "val", "STUB_D": "envdflt"},
    }


def test_an_expanded_command_that_cannot_start_is_quoted_as_written(tmp_path):
    entry = {"command": "${STUB_BIN}", "args": []}
    missing = str(tmp_path / "s3cret-value" / "bin")
    proc, doc = _run_cli(tmp_path, entry, extra_env={"STUB_BIN": missing})
    assert proc.returncode == sp.EXIT_UNREACHABLE, proc.stdout + proc.stderr
    assert "${STUB_BIN}" in doc["summary"]
    assert "s3cret-value" not in proc.stdout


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


def test_cli_turns_a_malformed_reply_into_a_verdict_not_a_traceback(stub, tmp_path):
    proc, doc = _run_cli(tmp_path, _entry(stub("tools-not-list")))
    assert proc.returncode == sp.EXIT_UNREACHABLE, proc.stderr
    assert doc["server_reachable"] is False


def test_an_unparseable_config_is_not_reported_healthy(tmp_path):
    home = _home_with_server(tmp_path / "home", None)
    (home / ".claude.json").write_text("{not json", encoding="utf-8")
    proc, doc = _run_cli(tmp_path, None)
    assert proc.returncode == sp.EXIT_UNKNOWN, proc.stdout + proc.stderr
    assert doc["state"] == sp.UNKNOWN
    assert doc["server_reachable"] is None


def test_an_unparseable_config_is_reported_once(tmp_path):
    home = _home_with_server(tmp_path / "home", None)
    (home / ".claude.json").write_text("{not json", encoding="utf-8")
    proc, doc = _run_cli(tmp_path, None, reader_override=False)
    assert [f["state"] for f in doc["findings"]] == [sp.UNKNOWN], doc["summary"]


_ANSWERING = object()


@pytest.mark.parametrize(
    "entry",
    [
        # Claude Code skips an entry whose type it does not know, however good its command.
        {"type": "stdoi", "command": _ANSWERING},
        {"type": "STDIO", "command": _ANSWERING},
        {"type": "sse-ide", "command": _ANSWERING},
        {"type": None, "command": _ANSWERING},
        {"args": ["--flag"]},
        {"command": "", "args": ["--flag"]},
        {"command": 5, "args": ["--flag"]},
        {"type": "stdio", "args": ["run", "--directory", "/srv/aggregator", "aggregator-mcp"]},
        "not an object",
    ],
)
def test_an_entry_claude_code_cannot_start_is_unreachable(stub, tmp_path, entry):
    if isinstance(entry, dict) and entry.get("command") is _ANSWERING:
        entry = _entry(stub("ok"), type=entry["type"])
    proc, doc = _run_cli(tmp_path, entry)
    assert proc.returncode == sp.EXIT_UNREACHABLE, proc.stdout + proc.stderr
    assert doc["server_reachable"] is False


@pytest.mark.parametrize("transport", ["http", "sse", "ws"])
def test_a_remote_transport_entry_is_not_live_checked(tmp_path, transport):
    proc, doc = _run_cli(tmp_path, {"type": transport, "url": "http://127.0.0.1:1/mcp"})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert doc["server_reachable"] is None


def test_the_console_script_main_runs_the_live_check(stub, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(_home_with_server(tmp_path / "home", _entry(stub("silent")))))
    monkeypatch.setenv("AGGREGATOR_CACHE_DB", str(_stamp_cache(tmp_path / "cache.db", 6)))
    monkeypatch.setenv("AGGREGATOR_READER_DIR", str(_fake_tree(tmp_path / "reader", 6)))
    monkeypatch.setenv("AGGREGATOR_WRITER_BIN", str(_fake_writer(tmp_path / "writer", 6)))

    start = time.monotonic()
    code = sp.main(["--json"])
    elapsed = time.monotonic() - start

    assert code == sp.EXIT_UNKNOWN
    doc = json.loads(capsys.readouterr().out)
    assert doc["state"] == sp.UNKNOWN
    assert doc["server_reachable"] is None
    assert "gave no answer" in doc["summary"]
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
