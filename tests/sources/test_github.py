"""Tests for aggregator.sources.github (M1b).

Covers:
- Scope parsing + write-scope detection (unit).
- Ingest refuses/allows write-capable tokens per env override (spec §Security).
- Subprocess-mocked default scope fetcher for both read-only and writeable headers.
- Record shape for PR and issue.
- record_shape() advertises DSL-facing filter fields.
- gh-api error path: ingest records the error and does not crash.
"""
from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from aggregator.sources.base import QueryAST
from aggregator.sources.github import (
    GhApiError,
    GitHubSource,
    ScopeFetchError,
    _default_api_fetcher,
    _default_scope_fetcher,
    _has_write_scope,
    _parse_scopes,
)

FIX = Path(__file__).parent.parent / "fixtures" / "github"


# -- pure helpers -----------------------------------------------------------


def test_parse_scopes_extracts_from_header_line():
    line = (FIX / "scopes_readonly.txt").read_text().strip()
    scopes = _parse_scopes(line)
    assert "public_repo" in scopes
    assert "repo:status" in scopes
    assert "repo" not in scopes  # readonly variant only has repo:status


def test_parse_scopes_handles_bare_csv_without_header_prefix():
    # `_parse_scopes` accepts a raw CSV as well (defensive).
    scopes = _parse_scopes("public_repo, read:org")
    assert scopes == ["public_repo", "read:org"]


def test_write_scope_detected():
    write = _parse_scopes((FIX / "scopes_writeable.txt").read_text().strip())
    read = _parse_scopes((FIX / "scopes_readonly.txt").read_text().strip())
    assert _has_write_scope(write) is True
    assert _has_write_scope(read) is False


# -- default subprocess-backed scope fetcher --------------------------------


def _fake_completed_process(stdout: str, returncode: int = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(
        args=["gh", "api", "-i", "/rate_limit"],
        returncode=returncode,
        stdout=stdout,
        stderr="",
    )


def test_default_scope_fetcher_parses_readonly_header(monkeypatch):
    header_line = (FIX / "scopes_readonly.txt").read_text().strip()
    fake_response = (
        f"HTTP/2 200\n"
        f"Content-Type: application/json\n"
        f"{header_line}\n"
        f"X-RateLimit-Remaining: 4999\n\n"
        f'{{"rate": {{}}}}'
    )
    with patch(
        "aggregator.sources.github.subprocess.run",
        return_value=_fake_completed_process(fake_response),
    ):
        scopes = _default_scope_fetcher()
    assert "public_repo" in scopes
    assert _has_write_scope(scopes) is False


def test_default_scope_fetcher_parses_writeable_header(monkeypatch):
    header_line = (FIX / "scopes_writeable.txt").read_text().strip()
    fake_response = f"HTTP/2 200\n{header_line}\n\n{{}}"
    with patch(
        "aggregator.sources.github.subprocess.run",
        return_value=_fake_completed_process(fake_response),
    ):
        scopes = _default_scope_fetcher()
    assert "repo" in scopes
    assert _has_write_scope(scopes) is True


def test_default_scope_fetcher_raises_on_gh_missing():
    """HIGH-2: pre-fix returned [] silently; post-fix raises so the check
    fails-closed rather than treating unverifiable as read-only."""
    with patch(
        "aggregator.sources.github.subprocess.run",
        side_effect=FileNotFoundError("gh not installed"),
    ), pytest.raises(ScopeFetchError):
        _default_scope_fetcher()


def test_default_scope_fetcher_raises_on_gh_failure():
    with patch(
        "aggregator.sources.github.subprocess.run",
        side_effect=subprocess.CalledProcessError(returncode=1, cmd=["gh"]),
    ), pytest.raises(ScopeFetchError):
        _default_scope_fetcher()


def test_default_scope_fetcher_raises_when_scopes_header_absent():
    """gh returned a response but no X-Oauth-Scopes header: unverifiable."""
    fake = subprocess.CompletedProcess(
        args=["gh"], returncode=0, stdout="HTTP/2 200\nContent-Type: x\n\n{}", stderr=""
    )
    with patch("aggregator.sources.github.subprocess.run", return_value=fake), \
         pytest.raises(ScopeFetchError):
        _default_scope_fetcher()


def test_ingest_accepts_write_scoped_keyring_token_without_override(monkeypatch):
    """Safety lives at GET-only API boundary, not credential scope."""
    monkeypatch.delenv("GH_TOKEN", raising=False)
    src = GitHubSource(
        _scope_fetcher=lambda: ["repo", "gist", "workflow"],
        _api_fetcher=lambda path: [],
        _gh_token_fetcher=lambda: "keyring-token",
    )
    result = src.ingest(since=None)
    assert result.errors == []


# -- ingest happy path counts records --------------------------------------


def test_ingest_counts_records_from_all_endpoints(monkeypatch):
    pr = json.loads((FIX / "pr_open_passing.json").read_text())
    issue = json.loads((FIX / "issue_assigned.json").read_text())

    def fake_fetch(path: str) -> list[dict]:
        if "is:pr" in path:
            return [pr]
        if "is:issue" in path:
            return [issue]
        return []

    src = GitHubSource(
        _scope_fetcher=lambda: ["public_repo"],
        _api_fetcher=fake_fetch,
    )
    result = src.ingest(since=None)
    # 2 pr queries (authored + review-requested) + 2 issue queries (authored + assigned) = 4
    assert result.added == 4
    assert result.errors == []


# -- default fetcher raises on transport failure (Codex Phase 2 MEDIUM #1) -


def test_default_api_fetcher_raises_on_called_process_error():
    """Pre-fix, this returned []. Post-fix it must raise GhApiError so
    iter_records' try/except surfaces the failure instead of counting a
    silent zero-add."""
    with patch(
        "aggregator.sources.github.subprocess.run",
        side_effect=subprocess.CalledProcessError(returncode=1, cmd=["gh"]),
    ), pytest.raises(GhApiError):
        _default_api_fetcher("/search/issues?q=is:pr+author:jonathanmoregard")


def test_default_api_fetcher_raises_on_gh_missing():
    with patch(
        "aggregator.sources.github.subprocess.run",
        side_effect=FileNotFoundError("gh not installed"),
    ), pytest.raises(GhApiError):
        _default_api_fetcher("/search/issues?q=is:pr+author:jonathanmoregard")


def test_default_api_fetcher_raises_on_timeout():
    with patch(
        "aggregator.sources.github.subprocess.run",
        side_effect=subprocess.TimeoutExpired(cmd=["gh"], timeout=1),
    ), pytest.raises(GhApiError):
        _default_api_fetcher("/search/issues?q=is:pr+author:jonathanmoregard")


def test_default_api_fetcher_raises_on_non_json():
    fake = subprocess.CompletedProcess(
        args=["gh"], returncode=0, stdout="not json {", stderr=""
    )
    with patch(
        "aggregator.sources.github.subprocess.run", return_value=fake
    ), pytest.raises(GhApiError):
        _default_api_fetcher("/search/issues?q=is:pr+author:jonathanmoregard")


def test_default_api_fetcher_handles_multi_page_search_via_jsonl():
    """Live-run regression: ``gh api --paginate /search/issues`` returned
    concatenated top-level page objects, not a single JSON array. First
    live GH ingest failed with
    ``Extra data: line 1 column 506309 (char 506308)`` where the second
    page's JSON glued onto the first.

    Fix: invoke gh with ``--jq '.items[]'`` so each item is emitted as
    one JSON object per line (JSONL) across all pages. The fetcher
    parses line-by-line and returns the flat list.
    """
    items_jsonl = (
        '{"id":1,"title":"first pr","html_url":"https://github.com/a/b/pull/1"}\n'
        '{"id":2,"title":"second","html_url":"https://github.com/a/b/pull/2"}\n'
        '{"id":3,"title":"third","html_url":"https://github.com/a/b/pull/3"}\n'
    )
    fake = subprocess.CompletedProcess(
        args=["gh"], returncode=0, stdout=items_jsonl, stderr=""
    )
    with patch(
        "aggregator.sources.github.subprocess.run", return_value=fake
    ) as run:
        result = _default_api_fetcher("/search/issues?q=is:pr+author:jonathanmoregard")

    assert len(result) == 3
    assert [r["id"] for r in result] == [1, 2, 3]
    # Command must use --jq to unwrap items — otherwise concatenated
    # search-response objects reappear on multi-page results.
    cmd = run.call_args[0][0]
    assert "--jq" in cmd, f"fetcher must pass --jq to gh: got {cmd}"
    # The very filter the jq tests below exercise, not a lookalike.
    from aggregator.sources.github import _ITEMS_OR_FAIL

    assert cmd[cmd.index("--jq") + 1] == _ITEMS_OR_FAIL, f"got {cmd}"


def test_default_api_fetcher_jsonl_tolerates_empty_output():
    """Empty result set from a search query — gh outputs zero lines."""
    fake = subprocess.CompletedProcess(
        args=["gh"], returncode=0, stdout="", stderr=""
    )
    with patch(
        "aggregator.sources.github.subprocess.run", return_value=fake
    ):
        result = _default_api_fetcher("/search/issues?q=is:pr+author:jonathanmoregard")
    assert result == []


def test_default_api_fetcher_uses_explicit_get():
    fake = subprocess.CompletedProcess(
        args=["gh"], returncode=0, stdout="", stderr=""
    )
    with patch(
        "aggregator.sources.github.subprocess.run", return_value=fake
    ) as run:
        _default_api_fetcher("/search/issues?q=is:pr+author:jonathanmoregard")

    assert run.call_args.args[0][0:4] == ["gh", "api", "--method", "GET"]


@pytest.mark.parametrize(
    "path",
    [
        "/repos/o/r/issues/1",
        "--method=DELETE",
        "/search/issues?q=is:pr+author:jonathanmoregard\n--method DELETE",
    ],
)
def test_default_api_fetcher_rejects_paths_outside_capability(path):
    with (
        patch("aggregator.sources.github.subprocess.run") as run,
        pytest.raises(GhApiError, match="refusing"),
    ):
        _default_api_fetcher(path)

    run.assert_not_called()


def test_iter_records_records_all_four_endpoint_errors_when_fetcher_raises(
    monkeypatch,
):
    """Codex MEDIUM #1 end-to-end: when every endpoint's fetcher raises
    (rate-limit outage / gh missing), iter_records must record one error
    per endpoint in the shared errors sink and yield zero records. Combined
    with the round-3 --rebuild guard, this makes the CLI refuse the wipe
    that pre-fix silently committed."""

    def always_raise(path: str) -> list[dict]:
        raise GhApiError(f"gh api {path} failed: mocked")

    src = GitHubSource(
        _scope_fetcher=lambda: ["public_repo"],
        _api_fetcher=always_raise,
    )
    errors: list[str] = []
    records = list(src.iter_records(since=None, errors=errors))
    assert records == []
    assert len(errors) == 4, (
        f"expected one error per endpoint, got {len(errors)}: {errors}"
    )


def test_ingest_records_errors_without_crashing(monkeypatch):

    def boom(path: str) -> list[dict]:
        raise RuntimeError("gh api transport failure")

    src = GitHubSource(
        _scope_fetcher=lambda: ["public_repo"],
        _api_fetcher=boom,
    )
    result = src.ingest(since=None)
    assert result.errors
    assert "transport failure" in result.errors[0]


# -- record shape ----------------------------------------------------------


def test_pr_to_record_shape():
    src = GitHubSource(_scope_fetcher=lambda: ["public_repo"])
    pr = json.loads((FIX / "pr_open_passing.json").read_text())
    r = src._pr_to_record(pr)
    assert r.stable_id == "github:acme/api:42"
    assert r.source == "github"
    assert "rate limiter" in r.subject.lower()
    assert r.extra["state"] == "open"
    # /search/issues never populates mergeable / mergeable_state — set to None.
    assert r.extra["mergeable"] is None
    assert r.extra["mergeable_state"] is None
    assert r.extra["checks"] == "pass"
    assert "acme/api" in r.tags


def test_pr_closed_failing_record_shape():
    src = GitHubSource(_scope_fetcher=lambda: ["public_repo"])
    pr = json.loads((FIX / "pr_closed_failing.json").read_text())
    r = src._pr_to_record(pr)
    assert r.stable_id == "github:acme/api:41"
    assert r.extra["state"] == "closed"
    # /search/issues never populates mergeable / mergeable_state — set to None.
    assert r.extra["mergeable"] is None
    assert r.extra["mergeable_state"] is None
    assert r.extra["checks"] == "fail"
    assert r.extra["author"] == "jonathan-more"
    assert r.extra["url"].endswith("/pull/41")


def test_issue_to_record_shape():
    src = GitHubSource(_scope_fetcher=lambda: ["public_repo"])
    issue = json.loads((FIX / "issue_assigned.json").read_text())
    r = src._issue_to_record(issue, kind="assigned")
    assert r.stable_id == "github:acme/api:7"
    assert r.extra["state"] == "open"
    assert "assigned" in r.tags
    assert "jonathan-more" in r.extra["assignees"]


def test_record_body_excerpt_is_bounded():
    src = GitHubSource(_scope_fetcher=lambda: ["public_repo"])
    big = "x" * 2000
    pr = {
        "repository_url": "https://api.github.com/repos/acme/api",
        "number": 1,
        "title": "big",
        "state": "open",
        "body": big,
        "html_url": "https://github.com/acme/api/pull/1",
        "pull_request": {"url": "https://api.github.com/repos/acme/api/pulls/1"},
    }
    r = src._pr_to_record(pr)
    assert len(r.extra["body_excerpt"]) == 500


def test_pr_missing_repo_returns_none_not_unknown():
    """Codex BLOCKER: pre-fix, an unparseable row fell back to
    `unknown/unknown` — which collided with every other unparseable row
    from anywhere, silently overwriting. Post-fix, an unparseable row is
    dropped (returns None) with a warning."""
    src = GitHubSource(_scope_fetcher=lambda: ["public_repo"])
    r = src._pr_to_record({"number": 5, "title": "x", "state": "open"})
    assert r is None


def test_record_shape_documents_filters():
    src = GitHubSource(_scope_fetcher=lambda: ["public_repo"])
    shape = src.record_shape()
    assert "state" in shape
    assert "mergeable" in shape
    assert "author" in shape
    assert "checks" in shape


# -- since window pushed down to GitHub search (round-2 HIGH) --------------


def test_iter_records_appends_updated_filter_to_all_endpoints(monkeypatch):
    """Round-2 HIGH: pre-fix, ``iter_records`` had ``_ = since`` and refetched
    lifetime of PRs/issues on every timer fire. Post-fix, a truthy ``since``
    must be pushed into the GitHub search query as ``+updated:>=YYYY-MM-DD``
    so the endpoint returns only the freshness window we want.
    """
    called_paths: list[str] = []

    def spy(path: str) -> list[dict]:
        called_paths.append(path)
        return []

    src = GitHubSource(
        _scope_fetcher=lambda: ["public_repo"],
        _api_fetcher=spy,
    )
    since = datetime(2026, 7, 1, tzinfo=UTC)
    list(src.iter_records(since=since))
    assert len(called_paths) == 4  # all four endpoints
    for path in called_paths:
        assert "+updated:>=2026-07-01" in path, (
            f"expected since window pushed into path, got: {path}"
        )


def test_iter_records_since_normalises_to_utc_for_search_query(monkeypatch):
    """Round-3 MEDIUM #1: GitHub's ``updated:>=YYYY-MM-DD`` search filter is
    UTC. If ``since`` carries a non-UTC tz (e.g. ``+02:00``) and we
    ``strftime`` directly, we can send yesterday's date and re-fetch a day of
    already-indexed rows (worst case: skip a day's freshness window). Fix:
    ``since.astimezone(UTC).strftime(...)`` so the date is always the UTC
    calendar date.

    Concrete case: 2026-07-01 00:30 in ``+02:00`` = 2026-06-30 22:30 UTC, so
    the correct search date is ``2026-06-30``, not ``2026-07-01``.
    """
    from datetime import timedelta, timezone

    called_paths: list[str] = []

    def spy(path: str) -> list[dict]:
        called_paths.append(path)
        return []

    src = GitHubSource(
        _scope_fetcher=lambda: ["public_repo"],
        _api_fetcher=spy,
    )
    stockholm = timezone(timedelta(hours=2))
    since = datetime(2026, 7, 1, 0, 30, tzinfo=stockholm)  # = 2026-06-30 22:30 UTC
    list(src.iter_records(since=since))
    for path in called_paths:
        assert "+updated:>=2026-06-30" in path, (
            f"expected UTC-normalised date, got: {path}"
        )


# -- search-shape parsing (Phase 2 Codex BLOCKER) --------------------------
#
# The /search/issues endpoint returns issue-shaped rows for both PRs and
# issues. Search hits have `repository_url` (never `base.repo`), lack
# `mergeable` / `mergeable_state`, and carry a `pull_request` marker on rows
# that are actually PRs. Deriving `repo` from `base.repo.full_name` (the
# PULLs endpoint shape) falls through to `unknown/unknown` on every real
# search row — so PR #42 from `acme/api` and PR #42 from `beta/svc` collide
# on the same stable_id and the second overwrites the first.


def _search_pr_row(*, repository_url: str, number: int, title: str = "pr") -> dict:
    """Build a realistic /search/issues row for a PR (has `pull_request` marker,
    `repository_url`, no `base`, no `mergeable_state`)."""
    _, _, tail = repository_url.rpartition("/repos/")
    return {
        "id": 100000 + number,
        "number": number,
        "title": title,
        "state": "open",
        "user": {"login": "jonathan-more"},
        "html_url": f"https://github.com/{tail}/pull/{number}",
        "body": "pr body",
        "created_at": "2026-07-25T10:00:00Z",
        "updated_at": "2026-07-25T12:00:00Z",
        "repository_url": repository_url,
        "pull_request": {
            "url": f"{repository_url}/pulls/{number}",
            "html_url": f"https://github.com/{tail}/pull/{number}",
        },
    }


def test_pr_search_shape_two_repos_same_number_do_not_collide():
    """Codex BLOCKER: /search/issues returns issue-shape (no base.repo). Both
    rows would fall back to `unknown/unknown` on the pre-fix code and collide
    on `github:unknown/unknown:42`, silently overwriting one repo's PR with
    the other's. Post-fix, `repo` must be derived from `repository_url` so
    the two rows land on distinct stable_ids."""
    src = GitHubSource(_scope_fetcher=lambda: ["public_repo"])
    row_acme = _search_pr_row(
        repository_url="https://api.github.com/repos/acme/api",
        number=42,
        title="acme pr",
    )
    row_beta = _search_pr_row(
        repository_url="https://api.github.com/repos/beta/svc",
        number=42,
        title="beta pr",
    )
    r_acme = src._pr_to_record(row_acme)
    r_beta = src._pr_to_record(row_beta)
    assert r_acme.stable_id == "github:acme/api:42"
    assert r_beta.stable_id == "github:beta/svc:42"
    assert r_acme.stable_id != r_beta.stable_id
    assert r_acme.extra["repo"] == "acme/api"
    assert r_beta.extra["repo"] == "beta/svc"


def test_pr_search_shape_falls_back_to_html_url_when_repository_url_absent():
    """If `repository_url` is missing (defensive), parse `html_url` instead of
    silently emitting `unknown/unknown`."""
    src = GitHubSource(_scope_fetcher=lambda: ["public_repo"])
    row = {
        "number": 7,
        "title": "x",
        "state": "open",
        "html_url": "https://github.com/gamma/tool/pull/7",
        "pull_request": {"url": "https://api.github.com/repos/gamma/tool/pulls/7"},
    }
    r = src._pr_to_record(row)
    assert r.stable_id == "github:gamma/tool:7"
    assert r.extra["repo"] == "gamma/tool"


def test_pr_search_shape_skips_when_repo_cannot_be_derived(caplog):
    """Neither `repository_url` nor a parseable `html_url`: skip the record
    (return None) and log a warning rather than emit `unknown/unknown` which
    causes cross-repo collisions."""
    import logging

    src = GitHubSource(_scope_fetcher=lambda: ["public_repo"])
    row = {"number": 5, "title": "orphan", "state": "open"}
    with caplog.at_level(logging.WARNING, logger="aggregator.sources.github"):
        r = src._pr_to_record(row)
    assert r is None
    assert any("repo" in rec.message.lower() for rec in caplog.records)


def test_pr_search_shape_drops_mergeable_fields():
    """Search results don't include `mergeable` / `mergeable_state`. We set
    both to None and document the limitation rather than emitting stale
    per-source shape that only ever gets populated by a PULLs-endpoint
    fetch we deliberately don't do."""
    src = GitHubSource(_scope_fetcher=lambda: ["public_repo"])
    row = _search_pr_row(
        repository_url="https://api.github.com/repos/acme/api", number=1
    )
    r = src._pr_to_record(row)
    assert r.extra["mergeable"] is None
    assert r.extra["mergeable_state"] is None


def test_iter_records_distinguishes_pr_from_issue_via_pull_request_marker(
    monkeypatch,
):
    """Both `is:pr` and `is:issue` endpoints hit /search/issues and return
    issue-shape rows. The way to tell a PR search hit from a real issue is
    the presence of the `pull_request` key on the row. iter_records must
    respect the endpoint's KIND (which is what already drives dispatch) —
    this test just documents that PR-endpoint rows shouldn't be issue-shaped
    in the fixtures we ship."""
    pr_row = _search_pr_row(
        repository_url="https://api.github.com/repos/acme/api", number=42
    )
    assert "pull_request" in pr_row, (
        "fixture builder must include the marker that distinguishes a PR "
        "search hit from a plain issue search hit"
    )


# -- dropped rows are loud, not just logged --------------------------------
#
# This source runs unattended on a 30-minute systemd timer, so a `log.warning`
# on a dropped row reached nobody: the run exited 0, notified nothing, and API
# rows were missing from the index. That is live silent data loss, not a
# hypothetical.


def _orphan_rows(path: str) -> list[dict]:
    """Rows with no repository_url and no parseable html_url — undrivable."""
    if "is:pr" in path:
        return [{"number": 42, "id": 9001, "title": "orphan pr", "state": "open"}]
    return [{"number": 7, "id": 9002, "title": "orphan issue", "state": "open"}]


def test_dropped_rows_reach_the_errors_sink(monkeypatch):
    """The measured defect: four rows dropped, ``errors=0``, exit 0."""
    src = GitHubSource(
        _scope_fetcher=lambda: ["public_repo"], _api_fetcher=_orphan_rows
    )
    result = src.ingest(since=None)
    assert result.added == 0
    assert len(result.errors) == 4, "one entry per endpoint that dropped rows"
    assert all("DROPPED" in e for e in result.errors)


def test_dropped_rows_do_not_abort_the_rest_of_the_endpoint(monkeypatch):
    """Per-item faults are collected, not fatal (spec §Error handling)."""
    good = _search_pr_row(
        repository_url="https://api.github.com/repos/acme/api", number=1
    )

    def fetcher(path: str) -> list[dict]:
        if "is:pr+author" in path:
            return [{"number": 42, "id": 9001, "title": "orphan"}, good]
        return []

    src = GitHubSource(_scope_fetcher=lambda: ["public_repo"], _api_fetcher=fetcher)
    errors: list[str] = []
    records = list(src.iter_records(since=None, errors=errors))
    assert [r.stable_id for r in records] == ["github:acme/api:1"]
    assert len(errors) == 1
    assert "42" in errors[0]


def test_a_flood_of_dropped_rows_is_one_error_naming_five(monkeypatch):
    """A wholesale schema change must not write one error per row into a
    desktop notification; the count is what matters, plus enough identifiers
    to go looking with."""

    def fetcher(path: str) -> list[dict]:
        if "is:pr+author" in path:
            return [{"number": n, "id": n} for n in range(50)]
        return []

    src = GitHubSource(_scope_fetcher=lambda: ["public_repo"], _api_fetcher=fetcher)
    errors: list[str] = []
    list(src.iter_records(since=None, errors=errors))
    assert len(errors) == 1
    assert "DROPPED 50 row(s)" in errors[0]
    assert errors[0].endswith(", ...")


def test_iter_records_omits_updated_filter_when_since_is_none(monkeypatch):
    """No ``since`` = no filter; behaviour unchanged from the pre-fix path."""
    called_paths: list[str] = []

    def spy(path: str) -> list[dict]:
        called_paths.append(path)
        return []

    src = GitHubSource(
        _scope_fetcher=lambda: ["public_repo"],
        _api_fetcher=spy,
    )
    list(src.iter_records(since=None))
    assert len(called_paths) == 4
    for path in called_paths:
        assert "+updated:" not in path


# --- transient gh failures are retried, permanent ones are not -------------


def _gh_err(stderr: str) -> subprocess.CalledProcessError:
    return subprocess.CalledProcessError(returncode=1, cmd=["gh"], stderr=stderr)


@pytest.mark.parametrize(
    "exc",
    [
        _gh_err("gh: Server Error (HTTP 502)"),
        _gh_err("HTTP 500: Internal Server Error (https://api.github.com/search/issues)"),
        _gh_err("HTTP 429: Too Many Requests"),
        _gh_err('Get "https://api.github.com/x": dial tcp: lookup api.github.com: no such host'),
        _gh_err("read tcp 10.0.0.2:5555->140.82.121.6:443: read: connection reset by peer"),
        _gh_err("net/http: TLS handshake timeout"),
        subprocess.TimeoutExpired(cmd=["gh"], timeout=1),
    ],
    ids=["502", "500", "429", "dns", "reset", "tls-timeout", "timeout"],
)
def test_default_api_fetcher_retries_a_transient_failure(exc):
    ok = subprocess.CompletedProcess(args=["gh"], returncode=0, stdout='{"id": 1}\n', stderr="")
    with patch("aggregator.sources.github.subprocess.run", side_effect=[exc, ok]) as run:
        items = _default_api_fetcher("/search/issues?q=is:pr+author:jonathanmoregard")
    assert items == [{"id": 1}]
    assert run.call_count == 2


@pytest.mark.parametrize(
    "exc",
    [
        _gh_err("HTTP 401: Bad credentials"),
        _gh_err("HTTP 422: Validation Failed"),
        subprocess.CalledProcessError(returncode=1, cmd=["gh"]),
        FileNotFoundError("gh not installed"),
    ],
    ids=["401", "422", "no-stderr", "gh-missing"],
)
def test_default_api_fetcher_does_not_retry_a_permanent_failure(exc):
    with patch("aggregator.sources.github.subprocess.run", side_effect=exc) as run, \
         pytest.raises(GhApiError):
        _default_api_fetcher("/search/issues?q=is:pr+author:jonathanmoregard")
    assert run.call_count == 1


@pytest.fixture
def slept(monkeypatch):
    """Record the retry schedule instead of sleeping through it."""
    from aggregator.core import retry

    waits: list[float] = []
    monkeypatch.setattr(retry, "_sleep", waits.append)
    return waits


_SEARCH = "/search/issues?q=is:issue+assignee:jonathanmoregard"


@pytest.mark.parametrize(
    "stderr",
    [
        "gh: API rate limit exceeded for installation ID 12345. (HTTP 403)",
        "gh: You have exceeded a secondary rate limit. Please wait a few minutes "
        "before you try again. (HTTP 403)",
        "gh: API rate limit exceeded (HTTP 429)",
        "HTTP 429: Too Many Requests",
    ],
    ids=["primary-403", "secondary-403", "429-worded", "429-bare"],
)
def test_rate_limit_waits_out_the_search_window(stderr, slept):
    # 2026-12-03: two consecutive runs lost the assignee query to a gh exit 1
    # that was not retried. GitHub signals rate limits as 403 as well as 429,
    # and search's window is a minute, so the 2s/8s blip schedule cannot ride
    # one out: the wait must reach past the window.
    from aggregator.sources.github import RATE_LIMIT_DELAYS

    ok = subprocess.CompletedProcess(args=["gh"], returncode=0, stdout='{"id": 1}\n', stderr="")
    with patch("aggregator.sources.github.subprocess.run", side_effect=[_gh_err(stderr), ok]) as run:
        assert _default_api_fetcher(_SEARCH) == [{"id": 1}]
    assert run.call_count == 2
    assert slept == [RATE_LIMIT_DELAYS[0]]
    assert RATE_LIMIT_DELAYS[0] >= 60


def test_a_rate_limit_that_outlasts_the_schedule_names_itself(slept):
    from aggregator.sources.github import RATE_LIMIT_DELAYS

    err = _gh_err("gh: You have exceeded a secondary rate limit. (HTTP 403)\n")
    with patch("aggregator.sources.github.subprocess.run", side_effect=err) as run, \
         pytest.raises(GhApiError, match=r"secondary rate limit.*HTTP 403"):
        _default_api_fetcher(_SEARCH)
    assert run.call_count == len(RATE_LIMIT_DELAYS) + 1
    assert slept == list(RATE_LIMIT_DELAYS)


def test_a_403_that_is_not_a_rate_limit_is_not_retried(slept):
    err = _gh_err("gh: Resource not accessible by integration (HTTP 403)")
    with patch("aggregator.sources.github.subprocess.run", side_effect=err) as run, \
         pytest.raises(GhApiError, match="Resource not accessible by integration"):
        _default_api_fetcher(_SEARCH)
    assert run.call_count == 1
    assert slept == []


def test_the_error_carries_what_gh_said_not_just_its_exit_status():
    # The 2026-12-03 notification read "returned non-zero exit status 1" and
    # nothing else: gh's stderr was captured and then dropped, so the cause
    # could not be recovered after the fact.
    err = _gh_err("some progress noise\ngh: Validation Failed (HTTP 422)\n\n")
    with patch("aggregator.sources.github.subprocess.run", side_effect=err), \
         pytest.raises(GhApiError) as caught:
        _default_api_fetcher(_SEARCH)
    assert str(caught.value).endswith("gh: Validation Failed (HTTP 422)")


def test_scope_fetch_error_carries_what_gh_said():
    err = _gh_err("gh: Bad credentials (HTTP 401)\n")
    with patch("aggregator.sources.github.subprocess.run", side_effect=err), \
         pytest.raises(ScopeFetchError) as caught:
        _default_scope_fetcher()
    assert str(caught.value).endswith("gh: Bad credentials (HTTP 401)")


def test_gh_stderr_in_the_error_is_bounded():
    err = _gh_err("gh: " + "x" * 5000)
    with patch("aggregator.sources.github.subprocess.run", side_effect=err), \
         pytest.raises(GhApiError) as caught:
        _default_api_fetcher(_SEARCH)
    assert len(str(caught.value)) < 600


def test_a_timed_out_gh_still_says_what_it_said():
    # ``TimeoutExpired.stderr`` holds bytes even under ``text=True``.
    err = subprocess.TimeoutExpired(
        ["gh"], 30, stderr=b"gh: still waiting on api.github.com\n"
    )
    with patch("aggregator.sources.github.subprocess.run", side_effect=err), \
         pytest.raises(GhApiError) as caught:
        _default_api_fetcher(_SEARCH)
    assert str(caught.value).endswith("gh: still waiting on api.github.com")


def test_a_timeout_that_cuts_a_utf8_character_still_raises_the_gh_error():
    # The kill can land mid-character; decoding must not raise in its place.
    err = subprocess.TimeoutExpired(["gh"], 30, stderr=b"gh: caf\xc3")
    with patch("aggregator.sources.github.subprocess.run", side_effect=err), \
         pytest.raises(GhApiError) as caught:
        _default_api_fetcher(_SEARCH)
    assert "gh: caf" in str(caught.value)


def test_gh_stderr_reaches_the_error_without_control_characters():
    # The message lands in the journal and a desktop notification; an escape
    # sequence from upstream must not reach either.
    err = _gh_err("gh: \x1b[31mbad\x1b[0m \x07\x9b\x80thing (HTTP 422)\n")
    with patch("aggregator.sources.github.subprocess.run", side_effect=err), \
         pytest.raises(GhApiError) as caught:
        _default_api_fetcher(_SEARCH)
    message = str(caught.value)
    assert not any(ord(c) < 32 or 0x7F <= ord(c) <= 0x9F for c in message)
    assert "bad" in message and "thing (HTTP 422)" in message


def test_default_scope_fetcher_retries_a_transient_failure():
    ok = _fake_completed_process("HTTP/2 200\nX-Oauth-Scopes: public_repo\n\n{}")
    with patch(
        "aggregator.sources.github.subprocess.run",
        side_effect=[_gh_err("HTTP 503: Service Unavailable"), ok],
    ) as run:
        assert _default_scope_fetcher() == ["public_repo"]
    assert run.call_count == 2


# -- GitHub App installation token: literal login, four global queries -------


def _recording_source(rows=None):
    seen: list[str] = []

    def fetch(path):
        seen.append(path)
        return rows(path) if rows else []

    src = GitHubSource(_scope_fetcher=lambda: [], _api_fetcher=fetch)
    return src, seen


def test_queries_never_use_at_me():
    src, seen = _recording_source()
    src.ingest(since=None)
    src.search(QueryAST(source="github"))
    assert seen and all("@me" not in p for p in seen)
    assert all("jonathanmoregard" in p for p in seen)


def test_login_is_configurable():
    seen: list[str] = []
    GitHubSource(
        _api_fetcher=lambda p: seen.append(p) or [], login="someone-else"
    ).ingest(since=None)
    assert len(seen) == 4 and all(":someone-else" in p for p in seen)


def test_exactly_four_global_queries_and_no_per_repo_fan_out():
    # The token's global search already covers its private repositories; a
    # per-repo fan-out would spend four search calls per repo against
    # GitHub's 30-per-minute search budget and fail the source.
    src, seen = _recording_source()
    result = src.ingest(since=datetime(2026, 1, 2, tzinfo=UTC))
    assert len(seen) == 4
    assert all("repo:" not in p for p in seen)
    assert all(p.endswith("+updated:>=2026-01-02") for p in seen)
    assert result.errors == []


def test_validator_accepts_login_queries_and_rejects_foreign_paths():
    from aggregator.sources.github import _validate_search_path

    _validate_search_path("/search/issues?q=is:pr+author:jonathanmoregard+updated:>=2026-01-02")
    _validate_search_path("/search/issues?q=is:issue+assignee:someone-else")
    for bad in (
        "/search/issues?q=is:pr+author:@me",
        "/search/issues?q=is:pr+author:jonathanmoregard+repo:o/.claude",
        "/search/issues?q=is:pr+author:x+repo:o/r/../../user",
        "/search/issues?q=is:pr+author:x\n--method DELETE",
    ):
        with pytest.raises(GhApiError):
            _validate_search_path(bad)


# -- a search page GitHub could not finish is a failed query --------------


def _run_search_filter(page: dict) -> subprocess.CompletedProcess:
    import shutil

    from aggregator.sources.github import _ITEMS_OR_FAIL

    # Required, not skipped: a skip here lets the filter revert to ``.items[]``
    # with the suite still green. The devShell and CI's ubuntu runner carry jq.
    jq = shutil.which("jq")
    assert jq is not None, "jq must be on PATH to test the gh search filter"
    return subprocess.run(
        [jq, "-c", _ITEMS_OR_FAIL],
        input=json.dumps(page),
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_search_filter_unwraps_a_complete_page():
    done = _run_search_filter(
        {"incomplete_results": False, "items": [{"id": 1}, {"id": 2}]}
    )
    assert done.returncode == 0
    assert [json.loads(line)["id"] for line in done.stdout.splitlines()] == [1, 2]


def test_the_search_filter_fails_a_page_github_could_not_finish():
    """GitHub search answers 200 with ``incomplete_results: true`` when it
    timed out; the items are then only part of the window. Unwrapping them as
    if whole would let the watermark move past the rows it never returned."""
    from aggregator.sources.github import INCOMPLETE_RESULTS

    done = _run_search_filter({"incomplete_results": True, "items": [{"id": 1}]})
    assert done.returncode != 0
    assert INCOMPLETE_RESULTS in done.stderr
    assert done.stdout == ""


def test_an_incomplete_search_reaches_the_caller_as_a_failed_query():
    from aggregator.sources.github import INCOMPLETE_RESULTS

    err = _gh_err(f"error: {INCOMPLETE_RESULTS}\n")
    with patch("aggregator.sources.github.subprocess.run", side_effect=err), \
         pytest.raises(GhApiError) as caught:
        _default_api_fetcher(_SEARCH)
    assert str(caught.value).endswith(INCOMPLETE_RESULTS)
