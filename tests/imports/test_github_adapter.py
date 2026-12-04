"""Tests for aggregator.imports.github.

github is the one source that already auto-imports (a systemd user timer), so
its migration must be provably behaviour-preserving: same records, same
per-endpoint error policy. It reads a live API rather than a hand-dropped
archive, so it does NOT report input freshness.

No test here touches the network: every ``GitHubSource`` is constructed with
stub ``_scope_fetcher`` / ``_api_fetcher`` seams.
"""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from aggregator.cli import _default_sources
from aggregator.imports.github import GitHubAdapter
from aggregator.imports.port import (
    ImportAdapter,
    SupportsInputFreshness,
    SupportsNonFatalErrors,
)
from aggregator.sources.base import Record
from aggregator.sources.github import GitHubSource

_PR_ROW = {
    "number": 7,
    "title": "add the import port",
    "body": "one seam for every source",
    "state": "open",
    "repository_url": "https://api.github.com/repos/jonathan/aggregator",
    "html_url": "https://github.com/jonathan/aggregator/pull/7",
    "user": {"login": "jonathan"},
    "created_at": "2026-08-01T10:00:00Z",
    "updated_at": "2026-08-02T10:00:00Z",
}


def _source(api_fetcher):
    return GitHubSource(
        _scope_fetcher=lambda: ["public_repo"],
        _api_fetcher=api_fetcher,
        _gh_token_fetcher=lambda: None,
    )


async def _drain(adapter):
    return [item async for item in adapter.get_data()]


def test_adapter_yields_the_same_records_the_source_produces(monkeypatch):

    def api(path: str) -> list[dict]:
        return [_PR_ROW] if "is:pr+author" in path else []

    items = asyncio.run(_drain(GitHubAdapter(source=_source(api))))

    assert all(isinstance(i, Record) for i in items)
    assert [i.stable_id for i in items] == ["github:jonathan/aggregator:7"]
    direct = list(_source(api).iter_records(None))
    assert items == direct


def test_adapter_conforms_to_the_port():
    """Regression guard (passes on arrival once the adapter exists)."""
    adapter = GitHubAdapter(source=_source(lambda p: []))
    assert isinstance(adapter, ImportAdapter)
    assert isinstance(adapter, SupportsNonFatalErrors)
    assert not isinstance(adapter, SupportsInputFreshness)
    assert adapter.name == "github"


def test_endpoint_failure_surfaces_through_drain_errors_without_aborting(
    monkeypatch,
):
    """Partial ingest beats total loss, but the loss must still be reported:
    three of four endpoints answering is not a clean run."""

    def api(path: str) -> list[dict]:
        if "review-requested" in path:
            raise RuntimeError("gh api: 502 Bad Gateway")
        return [_PR_ROW] if "is:pr+author" in path else []

    adapter = GitHubAdapter(source=_source(api))
    items = asyncio.run(_drain(adapter))

    assert [i.stable_id for i in items] == ["github:jonathan/aggregator:7"]
    errors = adapter.drain_errors()
    assert len(errors) == 1
    assert "502 Bad Gateway" in errors[0]


def test_cli_registry_registers_the_same_source():
    """Regression guard: the old per-source path keeps its source."""
    assert isinstance(_default_sources()["github"], GitHubSource)
    assert GitHubAdapter().name == _default_sources()["github"].name


# -- a failed endpoint holds the watermark ---------------------------------


def _ingest_once(tmp_path, api):
    """One real pass: real Store, StoreSink, Watermarks and runner."""
    from aggregator.core.store import Store
    from aggregator.imports.ingest_state import PoisonLedger, Watermarks
    from aggregator.imports.runner import run_imports
    from aggregator.imports.store_sink import StoreSink

    store = Store(tmp_path / "cache.db")
    store.migrate()
    marks = Watermarks(store)
    adapter = GitHubAdapter(source=_source(api), since=marks.plan("github").since)
    report = asyncio.run(
        run_imports(
            [adapter],
            StoreSink(store),
            batch_size=10,
            watermarks=marks,
            poison=PoisonLedger(store),
        )
    )
    return store, marks, report.adapters["github"]


def test_a_failed_endpoint_leaves_the_watermark_where_it_was(tmp_path):
    """2026-12-03: one of four search queries failed and the mark still moved
    to the newest row the other three returned. The failed query's window is
    then outside the next run's ``updated:>=`` filter: those rows are never
    fetched. The mark must stay put so the next run re-reads the window."""

    def api(path: str) -> list[dict]:
        if "assignee" in path:
            raise RuntimeError("gh api: HTTP 403: API rate limit exceeded")
        return [_PR_ROW] if "is:pr+author" in path else []

    store, marks, report = _ingest_once(tmp_path, api)
    try:
        assert marks.plan("github").cursor_value is None
        assert report.advanced_to is None
        # What did arrive is still stored: partial ingest beats total loss.
        assert store.count_by_source("github") == 1
        # Still reported as an error, and the held mark is explained.
        assert any("rate limit exceeded" in e for e in report.errors)
        assert any("watermark" in n and "assignee" in n for n in report.notes)
        # A held mark is not a failed source: no backoff for a partial pass.
        assert marks.plan("github").consecutive_failures == 0
    finally:
        store.close()


def test_a_clean_pass_still_advances_the_watermark(tmp_path):
    def api(path: str) -> list[dict]:
        return [_PR_ROW] if "is:pr+author" in path else []

    store, marks, report = _ingest_once(tmp_path, api)
    try:
        assert report.errors == []
        row_updated = datetime(2026, 8, 2, 10, 0, tzinfo=UTC)
        assert marks.plan("github").cursor_value == row_updated
        assert report.advanced_to == row_updated
    finally:
        store.close()


def test_a_failed_endpoint_keeps_an_existing_watermark(tmp_path):
    """Holding must mean "where it was", not "back to nothing": a cleared mark
    would turn the next run into a full rescan of every PR and issue."""
    from aggregator.core.store import Store
    from aggregator.imports.ingest_state import Watermarks

    earlier = datetime(2026, 7, 1, 9, 0, tzinfo=UTC)
    seeded = Store(tmp_path / "cache.db")
    seeded.migrate()
    Watermarks(seeded).advance("github", earlier, rows=0)
    seeded.close()

    def api(path: str) -> list[dict]:
        if "assignee" in path:
            raise RuntimeError("gh api: HTTP 502")
        return [_PR_ROW] if "is:pr+author" in path else []

    store, marks, report = _ingest_once(tmp_path, api)
    try:
        assert marks.plan("github").cursor_value == earlier
        assert report.advanced_to is None
        assert store.count_by_source("github") == 1
    finally:
        store.close()


def test_the_incomplete_mark_resets_on_the_next_pass():
    """One failed pass must not hold the mark on every pass after it."""
    calls = {"n": 0}

    def api(path: str) -> list[dict]:
        if "assignee" in path and calls["n"] == 0:
            calls["n"] += 1
            raise RuntimeError("gh api: HTTP 502")
        return []

    adapter = GitHubAdapter(source=_source(api))
    asyncio.run(_drain(adapter))
    assert adapter.pass_incomplete() is not None
    asyncio.run(_drain(adapter))
    assert adapter.pass_incomplete() is None
