"""GitHub source: cache PRs + issues through a GET-only ``gh api`` seam.

Credential scopes are diagnostic. Capability safety lives at the subprocess
boundary: only the source's fixed search paths are accepted, and every request
explicitly uses HTTP GET.
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime

# Reserved seam: LLM wrapper for future ingest enrichment (see spec §Error
# handling). v1 makes no LLM calls, so the import previously wired here was
# dropped (advisor round-2 BLOCKER: sessions.py had already dropped its
# equivalent; github.py still carried the dead import). When enrichment
# lands, wire the runner at the call site, not as an unused module-level
# import.
from aggregator.core.retry import call_with_retry
from aggregator.sources.base import IngestResult, QueryAST, Record, stable_id_for

log = logging.getLogger(__name__)


# Scopes that grant write capability. Presence of any of these = refuse.
# See https://docs.github.com/en/apps/oauth-apps/building-oauth-apps/scopes-for-oauth-apps
WRITE_SCOPES = {
    "repo",  # full repo access includes write
    "delete_repo",
    "admin:repo_hook",
    "admin:org",
    "admin:public_key",
    "admin:org_hook",
    "gist",  # can create gists
    "write:packages",
    "write:discussion",
    "workflow",  # can modify workflows
}
# Read-only equivalents that are FINE:
#   repo:status, public_repo, read:org, read:user, read:discussion, read:packages


class ScopeFetchError(RuntimeError):
    """Raised by ``_default_scope_fetcher`` when it cannot determine scopes."""


class GhApiError(RuntimeError):
    """Raised by ``_default_api_fetcher`` on any transport / decode failure.

    Codex Phase 2 MEDIUM #1: pre-fix, the default fetcher returned ``[]`` on
    ``CalledProcessError`` / ``FileNotFoundError`` / ``TimeoutExpired`` /
    JSON decode errors. ``iter_records`` only recorded errors in the
    ``errors`` sink when the fetcher *raised*, so real subprocess failures
    silently degraded to "zero adds" and the CLI printed ``errors=0``. Rate
    limits and gh outages became invisible. Post-fix, the fetcher raises
    ``GhApiError`` on any failure so ``iter_records``' surrounding
    try/except records the error and — combined with the round-3
    ``--rebuild`` guard — refuses the wipe.
    """


#: GitHub login the author/assignee/review queries are issued for.
#:
#: Not ``@me``: a GitHub App installation token has no user, so ``@me`` (and
#: ``/user``) return nothing or 403 for it. A literal login works for both an
#: App token and a personal token. Override per instance via ``login=``.
#:
#: The four global queries cover every repository the token can read, private
#: ones included, for both token kinds (the App is installed on all
#: repositories with Issues and Pull requests read). There is deliberately no
#: per-repository fan-out: GitHub search allows 30 calls a minute, and four
#: per repository exhausts that on the first run and fails the source.
GITHUB_LOGIN = "jonathanmoregard"

_SEARCH_PATH = re.compile(
    r"/search/issues\?q=is:"
    r"(?:pr\+(?:author|review-requested)|issue\+(?:author|assignee))"
    r":[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})"
    r"(?:\+updated:>=\d{4}-\d{2}-\d{2})?\Z"
)


def _validate_search_path(path: str) -> None:
    """Reject anything outside this source's fixed read-only API surface."""
    if _SEARCH_PATH.fullmatch(path) is None:
        raise GhApiError(
            "refusing GitHub API path outside GET-only search capability"
        )


def _parse_scopes(scopes_header: str) -> list[str]:
    """Parse an 'X-Oauth-Scopes: a, b, c' header line into a list.

    Accepts either the raw header line ('X-Oauth-Scopes: a, b') or a bare CSV
    ('a, b'). Case-insensitive on the header prefix.
    """
    line = scopes_header.strip()
    lower = line.lower()
    if lower.startswith("x-oauth-scopes:"):
        _, _, val = line.partition(":")
    else:
        val = line
    return [s.strip() for s in val.split(",") if s.strip()]


def _has_write_scope(scopes: list[str]) -> bool:
    return any(s in WRITE_SCOPES for s in scopes)


# What ``gh`` prints on stderr when the failure is the network or GitHub's
# side rather than the request: a 5xx status, or a Go net/http transport error
# (DNS, refused/reset connection, timeouts, truncated reads). These heal in
# seconds, so they ride the short default schedule.
_TRANSIENT_GH_STDERR = re.compile(
    r"HTTP 5\d\d\b"
    r"|no such host|connection (refused|reset)|i/o timeout|TLS handshake timeout"
    r"|context deadline exceeded|unexpected EOF|network is unreachable",
    re.IGNORECASE,
)

# GitHub's rate limits, primary and secondary. GitHub answers them with 403 as
# often as 429, so the status alone cannot separate a rate limit from a real
# permission refusal; the wording can. Every caller of the App installation
# token (each Claude sandbox, every ``gh search``) draws on the same search
# quota of 30 requests a minute, so this source can be limited by traffic that
# is not its own. 2026-12-03: two consecutive runs lost the assignee query to
# an unretried gh exit 1 while every other query and the token were fine.
_RATE_LIMITED_GH_STDERR = re.compile(
    r"HTTP 429\b|rate limit|abuse detection",
    re.IGNORECASE,
)

#: Waits before each retry of a rate-limited call. The search window resets
#: every minute and GitHub asks for at least a minute after a secondary limit,
#: so the first wait covers one full window and the second a further two.
RATE_LIMIT_DELAYS: tuple[float, ...] = (65.0, 120.0)

#: How much of gh's stderr an error message carries. Enough for gh's one-line
#: verdict ("gh: <message> (HTTP <status>)"), never a page of noise.
_STDERR_LIMIT = 300
# GitHub search answers 200 with ``incomplete_results: true`` when it timed out
# assembling the page, and the items it returns are then only part of the
# window. ``.items[]`` alone would drop that flag and the mark would move past
# rows nobody fetched. ``error`` makes gh exit 1 with this text on stderr, so the
# query fails like any other and the runner holds the mark.
INCOMPLETE_RESULTS = "GitHub search returned incomplete_results: true"
_ITEMS_OR_FAIL = (
    f'if .incomplete_results then error("{INCOMPLETE_RESULTS}") else .items[] end'
)
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def _is_transient_gh_failure(exc: BaseException) -> bool:
    """Whether a failed ``gh`` call might succeed if simply run again soon.

    A timeout is a hang on the wire. A non-zero exit is transient only when
    stderr names a server or transport fault; a 4xx, a missing ``gh``, or a
    failure with no stderr to read is not retried here. Rate limits are
    retryable too, but on their own schedule: see ``_is_rate_limited``.
    """
    if isinstance(exc, subprocess.TimeoutExpired):
        return True
    if isinstance(exc, subprocess.CalledProcessError):
        return bool(exc.stderr and _TRANSIENT_GH_STDERR.search(exc.stderr))
    return False


def _is_rate_limited(exc: BaseException) -> bool:
    """Whether GitHub refused the call for its rate, not for its content."""
    return (
        isinstance(exc, subprocess.CalledProcessError)
        and bool(exc.stderr)
        and _RATE_LIMITED_GH_STDERR.search(exc.stderr) is not None
    )


def _gh_said(exc: BaseException) -> str:
    """The last line gh wrote to stderr, bounded; empty when there is none.

    ``str(CalledProcessError)`` is only "returned non-zero exit status 1": the
    reason lives on stderr, and without it a failure in an unattended run
    cannot be diagnosed afterwards. gh puts its verdict on the last line.

    ``TimeoutExpired.stderr`` is bytes even under ``text=True``, so bytes are
    decoded. Control characters are dropped: the line ends up in the journal
    and a desktop notification, and an escape sequence must reach neither.
    """
    stderr = getattr(exc, "stderr", None)
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", errors="replace")
    if not isinstance(stderr, str):
        return ""
    lines = [
        clean
        for line in stderr.splitlines()
        if (clean := _CONTROL_CHARS.sub("", line).strip())
    ]
    if not lines:
        return ""
    last = lines[-1]
    return last if len(last) <= _STDERR_LIMIT else last[:_STDERR_LIMIT] + "..."


def _run_gh(argv: list[str], *, timeout: int) -> subprocess.CompletedProcess:
    """Run one read-only ``gh`` call, retrying through transient failures.

    Two schedules, nested: the inner one rides out a network or server blip
    in seconds; the outer one waits out a rate limit in minutes.
    """
    what = " ".join(argv)

    def attempt() -> subprocess.CompletedProcess:
        return call_with_retry(
            lambda: subprocess.run(
                argv, check=True, capture_output=True, text=True, timeout=timeout
            ),
            is_transient=_is_transient_gh_failure,
            what=what,
        )

    return call_with_retry(
        attempt, is_transient=_is_rate_limited, what=what, delays=RATE_LIMIT_DELAYS
    )


def _gh_failure_message(what: str, exc: BaseException) -> str:
    said = _gh_said(exc)
    return f"{what} failed: {exc}" + (f": {said}" if said else "")


def _default_scope_fetcher() -> list[str]:
    """Call `gh api -i /rate_limit` and parse X-Oauth-Scopes from headers.

    On failure (missing gh, non-zero exit, timeout) raises
    ``ScopeFetchError`` so diagnostics never turn an unavailable scope check
    into a false claim that the token is narrow.

    An empty ``X-Oauth-Scopes`` header (no scopes assigned) is still
    returned as ``[]`` — that's a valid response from GitHub, not a fetch
    failure.
    """
    try:
        result = _run_gh(["gh", "api", "--method", "GET", "-i", "/rate_limit"], timeout=30)
        out = result.stdout
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as e:
        message = _gh_failure_message("gh api -i /rate_limit", e)
        log.warning("%s", message)
        raise ScopeFetchError(message) from e
    for line in out.splitlines():
        if line.lower().startswith("x-oauth-scopes:"):
            return _parse_scopes(line)
    # Header absent from response: gh returned something but not the scopes
    # header we expected. Treat as unverifiable — same fail-closed policy.
    raise ScopeFetchError("no X-Oauth-Scopes header in gh api response")


def _default_gh_token_fetcher() -> str | None:
    """Return the token ``gh`` would use for API calls (``gh auth token``).

    Returns ``None`` on any failure — gh not installed, not logged in, or
    otherwise unable to produce a token. Callers should treat ``None`` as
    "no token available via gh CLI"; the caller decides whether the env
    var provides one instead.

    Kept separate from ``_default_scope_fetcher`` because the scope check
    calls ``gh api`` which already inherits ``GH_TOKEN`` from env, whereas
    this function is a diagnostic surface used only by
    ``aggregator github-token-status`` (never by ingest).
    """
    try:
        result = subprocess.run(
            ["gh", "auth", "token"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (
        subprocess.CalledProcessError,
        FileNotFoundError,
        subprocess.TimeoutExpired,
    ) as e:
        log.debug("gh auth token failed: %s", e)
        return None
    token = result.stdout.strip()
    return token or None


@dataclass
class TokenStatus:
    """Diagnostic snapshot of the token the ingest path would use.

    Populated by ``token_status()``; consumed by the
    ``aggregator github-token-status`` CLI subcommand. Pure data — no
    references to live subprocess handles or connections — so it JSON-
    serialises trivially and can be diffed between runs.

    Fields:

    * ``source`` — ``"env"`` (``GH_TOKEN`` was set and non-empty),
      ``"gh-cli"`` (fell back to ``gh auth token``), or ``"none"``
      (neither produced a token).
    * ``scopes`` — parsed ``X-Oauth-Scopes`` header from ``gh api -i
      /rate_limit``. Empty on scope-fetch failure (see ``scope_error``).
    * ``write_capable`` — True when any scope in ``scopes`` is in
      ``WRITE_SCOPES``.
    * ``scope_error`` — string form of the fetcher exception when scope
      fetch failed. ``None`` on success.
    * ``recommendation`` — human-readable single-line-ish advice: what
      the current state means and what to do about it. Consumed
      verbatim by the CLI so callers get one authoritative message.
    """

    source: str
    scopes: list[str]
    write_capable: bool
    scope_error: str | None
    recommendation: str


def _recommendation_for(
    source: str,
    scopes: list[str],
    write_capable: bool,
    scope_error: str | None,
) -> str:
    """Compose the human-readable advice string for a TokenStatus.

    Design goal: one line that says *why* and *what to do*. The CLI
    prints this verbatim as the final line so operators don't have to
    read the full status dump to know the next step.
    """
    if source == "none":
        return (
            "No token found. Run `gh auth login` and rerun ingest; the "
            "GitHub adapter permits only GET-only search requests."
        )
    if scope_error is not None:
        return (
            f"Cannot report token scopes ({scope_error}). Ingest remains "
            "constrained to GET-only search requests."
        )
    offending = sorted(set(scopes) & WRITE_SCOPES)
    if write_capable:
        return (
            f"Token has write scopes {offending}; GitHub ingest remains "
            "constrained to GET-only search requests."
        )
    return (
        f"Token is read-only (scopes={scopes}, source={source}). "
        "Ingest will proceed."
    )


def token_status(
    _scope_fetcher: Callable[[], list[str]] = _default_scope_fetcher,
    _gh_token_fetcher: Callable[[], str | None] = _default_gh_token_fetcher,
) -> TokenStatus:
    """Resolve which token the ingest path would use + its scopes.

    Read-only diagnostic — no side effects, no writes, safe to call any
    number of times. Wraps the scope fetcher in try/except so scope
    lookup failure surfaces as ``scope_error`` on the return value rather
    than raising. Scope reporting is not the ingest authorization boundary.

    Args:
      _scope_fetcher: injectable seam; defaults to gh-CLI-backed. Tests
        pass a lambda to bypass subprocess.
      _gh_token_fetcher: injectable seam for ``gh auth token``. Only
        consulted when ``GH_TOKEN`` is unset — env wins verbatim.

    Returns:
      ``TokenStatus`` snapshot; see the dataclass docstring.
    """
    env_token = (
        os.environ.get("GH_TOKEN", "").strip()
        or os.environ.get("GITHUB_TOKEN", "").strip()
    )

    if env_token:
        source = "env"
    else:
        # Fall back to gh's stored credential. If that too is empty, source=none.
        gh_token = _gh_token_fetcher()
        source = "gh-cli" if gh_token else "none"

    scopes: list[str] = []
    scope_error: str | None = None
    # Scope-fetching is worth attempting even for source=none because a
    # future gh could produce scopes without producing a token (weird), and
    # a lie of omission ("scopes: []") is worse than the underlying error.
    try:
        scopes = _scope_fetcher()
    except Exception as e:  # noqa: BLE001 -- diagnostic; ANY failure is data
        scope_error = str(e)
    write_capable = _has_write_scope(scopes)

    return TokenStatus(
        source=source,
        scopes=list(scopes),
        write_capable=write_capable,
        scope_error=scope_error,
        recommendation=_recommendation_for(
            source, scopes, write_capable, scope_error,
        ),
    )


def _default_api_fetcher(path: str) -> list[dict]:
    """Call ``gh api <path> --paginate --jq '.items[]'`` and return the
    JSON-decoded item list.

    Live-run bug (2026-08-02, first real ingest): plain
    ``gh api --paginate /search/issues`` returns concatenated top-level
    page objects (one per page), not a single JSON array. ``json.loads``
    over the concatenated buffer fails with
    ``Extra data: line 1 column N`` at the second page's start. Fix:
    pass ``--jq '.items[]'`` so gh emits one item as JSON per line
    across all pages; parse line-by-line (JSONL). Works for search
    endpoints; for future non-search endpoints returning bare arrays,
    ``--jq '.[]'`` would be the equivalent.

    Codex Phase 2 MEDIUM #1 (still applies): any subprocess or parse
    failure raises ``GhApiError``; ``iter_records`` surfaces it through
    the shared errors sink instead of degrading silently to zero-adds.
    """
    _validate_search_path(path)
    try:
        result = _run_gh(
            ["gh", "api", "--method", "GET", "--paginate", "--jq", _ITEMS_OR_FAIL, path],
            timeout=120,
        )
        out = result.stdout
    except (
        subprocess.CalledProcessError,
        FileNotFoundError,
        subprocess.TimeoutExpired,
    ) as e:
        message = _gh_failure_message(f"gh api {path}", e)
        log.warning("%s", message)
        raise GhApiError(message) from e
    items: list[dict] = []
    for lineno, line in enumerate(out.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            log.warning(
                "gh api %s line %d not JSON: %s", path, lineno, e
            )
            raise GhApiError(
                f"gh api {path} returned non-JSON on line {lineno}: {e}"
            ) from e
        items.append(obj)
    return items


class GitHubSource:
    """Source implementation for GitHub PRs + issues via `gh api`.

    Instances take injectable `_scope_fetcher` and `_api_fetcher` seams so unit
    tests never hit the real gh CLI. The default fetchers shell out via
    subprocess.
    """

    name = "github"

    def rebuild_input(self) -> str:
        """``sources.base.SupportsRebuild`` — why ``--rebuild`` is allowed here.

        A live API. Every PR and issue the store holds is still served by
        ``gh api``, so a re-scan reproduces the whole population and a row it
        drops really has gone from GitHub.
        """
        return "the GitHub API via `gh api`, which serves the whole history live"

    def __init__(
        self,
        _scope_fetcher: Callable[[], list[str]] = _default_scope_fetcher,
        _api_fetcher: Callable[[str], list[dict]] = _default_api_fetcher,
        _gh_token_fetcher: Callable[[], str | None] = _default_gh_token_fetcher,
        login: str = GITHUB_LOGIN,
    ):
        self.login = login
        self._scope_fetcher = _scope_fetcher
        self._api_fetcher = _api_fetcher
        self._gh_token_fetcher = _gh_token_fetcher
        # Queries the last ``iter_records`` pass could not fetch; see
        # ``pass_incomplete``.
        self._unfetched: list[str] = []

    def pass_incomplete(self) -> str | None:
        """Name the queries the last pass could not fetch, or ``None``.

        A failed query's rows were never seen, so the newest row the other
        queries returned is no high-water mark for them. The runner keeps the
        mark where it was. See ``imports/port.SupportsIncompletePass``.
        """
        if not self._unfetched:
            return None
        return "query failed, its window was not fetched: " + ", ".join(
            self._unfetched
        )

    def token_status(self) -> TokenStatus:
        """Return a ``TokenStatus`` snapshot for the token this instance
        would use at ingest time.

        Delegates to the module-level ``token_status()`` function so the
        instance and standalone forms stay in lockstep (identical
        recommendation text, same env-var precedence).
        """
        return token_status(
            _scope_fetcher=self._scope_fetcher,
            _gh_token_fetcher=self._gh_token_fetcher,
        )

    def record_shape(self) -> dict[str, str]:
        """Return the DSL-facing field surface. Consumed by M2 help generator.

        ``mergeable`` / ``mergeable_state`` are advertised as always-``None`` in
        v1: we source PRs via ``/search/issues`` (issue-shape rows) rather than
        the PULLs endpoint, and search hits don't include those fields. A
        follow-up per-PR fetch would populate them but the extra API cost +
        rate-limit hazard fails the low-maintenance principle. Kept in the
        shape so DSL/help output is stable; downstream filters that reference
        them are no-ops today (Codex Phase 2 BLOCKER)."""
        return {
            "repo": "str (owner/name)",
            "number": "int",
            "state": "'open'|'closed'",
            "mergeable": "None (search API does not return this)",
            "checks": "'pass'|'fail'|'pending'|None",
            "author": "str (@login)",
            "url": "str",
            "body_excerpt": "str (first 500 chars)",
        }

    def _pr_to_record(self, pr: dict) -> Record | None:
        """Convert a /search/issues search hit (PR variant) to a ``Record``.

        Codex Phase 2 BLOCKER: pre-fix we read ``pr["base"]["repo"]["full_name"]``
        which is the shape returned by ``/repos/OWNER/REPO/pulls/N`` (PULLs
        endpoint), NOT ``/search/issues`` (which is what all four iterator
        endpoints hit). Search hits use ``repository_url`` and never populate
        ``base``, ``mergeable``, or ``mergeable_state``. Falling back to
        ``unknown/unknown`` caused every PR to collide on
        ``github:unknown/unknown:<n>``, silently overwriting rows across
        repos. Now we derive ``repo`` from ``repository_url`` (or ``html_url``
        as a defensive fallback) and drop unparseable rows entirely rather
        than emit a collision-prone sentinel.
        """
        repo = _extract_repo(pr)
        if repo is None:
            log.warning(
                "github PR row missing repository_url and unparseable html_url; "
                "skipping (number=%r, id=%r)",
                pr.get("number"), pr.get("id"),
            )
            return None
        number = pr.get("number", 0)
        checks = (pr.get("_checks") or {}).get("summary")
        body = pr.get("body") or ""
        return Record(
            stable_id=stable_id_for("github", f"{repo}:{number}"),
            source="github",
            subject=(pr.get("title") or "")[:280],
            body=body,
            tags=[repo, "pr", pr.get("state", "unknown")],
            created_at=_parse_iso(pr.get("created_at")),
            updated_at=_parse_iso(pr.get("updated_at")),
            extra={
                "repo": repo,
                "number": number,
                "state": pr.get("state"),
                # /search/issues never returns these; kept in the shape for
                # DSL stability, always None. See ``record_shape`` docstring.
                "mergeable": None,
                "mergeable_state": None,
                "checks": checks,
                "author": (pr.get("user") or {}).get("login"),
                "url": pr.get("html_url"),
                "body_excerpt": body[:500],
                "kind": "pr",
            },
        )

    def _issue_to_record(self, issue: dict, *, kind: str) -> Record | None:
        """Convert a /search/issues search hit (issue variant) to a ``Record``.

        Same derivation logic as ``_pr_to_record``: derive ``repo`` from
        ``repository_url`` (or ``html_url`` as a defensive fallback); skip
        the row rather than emit ``unknown/unknown`` on missing/malformed
        input (Codex Phase 2 BLOCKER).
        """
        repo = _extract_repo(issue)
        if repo is None:
            log.warning(
                "github issue row missing repository_url and unparseable "
                "html_url; skipping (number=%r, id=%r)",
                issue.get("number"), issue.get("id"),
            )
            return None
        number = issue.get("number", 0)
        body = issue.get("body") or ""
        return Record(
            stable_id=stable_id_for("github", f"{repo}:{number}"),
            source="github",
            subject=(issue.get("title") or "")[:280],
            body=body,
            tags=[repo, "issue", issue.get("state", "unknown"), kind],
            created_at=_parse_iso(issue.get("created_at")),
            updated_at=_parse_iso(issue.get("updated_at")),
            extra={
                "repo": repo,
                "number": number,
                "state": issue.get("state"),
                "author": (issue.get("user") or {}).get("login"),
                "assignees": [a.get("login") for a in issue.get("assignees", [])],
                "url": issue.get("html_url"),
                "body_excerpt": body[:500],
                "kind": f"issue-{kind}",
            },
        )

    # Four search endpoints fanned across (kind, subkind, path). Class-level so
    # ``iter_records`` and ``ingest`` share the definition.
    _ENDPOINTS: list[tuple[str, str, str]] = [
        ("pr", "authored", "/search/issues?q=is:pr+author:{login}"),
        ("pr", "review-requested", "/search/issues?q=is:pr+review-requested:{login}"),
        ("issue", "authored", "/search/issues?q=is:issue+author:{login}"),
        ("issue", "assigned", "/search/issues?q=is:issue+assignee:{login}"),
    ]

    def _endpoints(self) -> list[tuple[str, str, str]]:
        """The four global (kind, subkind, path) queries for ``self.login``."""
        return [
            (k, sk, tpl.format(login=self.login)) for k, sk, tpl in self._ENDPOINTS
        ]

    def iter_records(
        self,
        since: datetime | None,
        errors: list[str] | None = None,
    ) -> Iterator[Record]:
        """Yield PR + issue records from all four search endpoints.

        Per-endpoint transport failures are logged and skipped — partial
        ingest beats total loss (spec §Error handling). The default fetcher
        validates each path and explicitly requests GET before starting gh.
        When ``errors`` is provided, per-endpoint failures are appended
        (``f"{path}: {e}"``) so callers that need structured error surfacing
        (``ingest`` returns them in ``IngestResult.errors``) can share the
        same iteration path as callers that only want the records (the CLI).

        Round-2 HIGH: when ``since`` is truthy, append GitHub search's
        ``+updated:>=YYYY-MM-DD`` qualifier to each endpoint path so the
        API returns only records touched in the window we care about
        (pre-fix, every timer fire refetched lifetime PRs/issues).

        Cross-vendor HIGH-2: a row the converters cannot use is DROPPED, and
        a drop used to be a ``log.warning`` and nothing else. This source runs
        unattended on a 30-minute timer, so that log line reached nobody: the
        run exited 0, notified nothing, and API rows were silently missing
        from the index. Drops now reach ``errors`` — one entry per endpoint
        rather than per row, so a pathologically broken response cannot bury
        the report — which makes the run exit non-zero and notify, while
        still not aborting the ingest (per-item faults are collected by
        design, spec §Error handling).
        """
        self._unfetched = []
        for kind, subkind, path in self._endpoints():
            scoped_path = self._apply_since(path, since)
            try:
                rows = self._api_fetcher(scoped_path)
            except Exception as e:  # noqa: BLE001 -- degrade gracefully
                log.warning("gh api %s failed during iter_records: %s", scoped_path, e)
                self._unfetched.append(scoped_path)
                if errors is not None:
                    errors.append(f"{scoped_path}: {e}")
                continue
            dropped: list[str] = []
            for row in rows:
                if kind == "pr":
                    rec = self._pr_to_record(row)
                else:
                    rec = self._issue_to_record(row, kind=subkind)
                # Codex Phase 2 BLOCKER: converter may return None when the
                # row is malformed enough that we can't derive a repo — skip
                # rather than emit a `unknown/unknown` collision magnet.
                if rec is None:
                    dropped.append(_row_label(row))
                    continue
                yield rec
            if dropped:
                self._note_dropped(scoped_path, dropped, errors)

    @staticmethod
    def _note_dropped(scoped_path: str, dropped: list[str], errors: list[str] | None) -> None:
        """Report rows this run could not turn into records. Never silent.

        Aggregated per endpoint and capped at five identifiers: the point is to
        make the run non-zero and name enough to go looking with, not to let a
        wholesale schema change write one error per row into a desktop
        notification.
        """
        message = (
            f"{scoped_path}: DROPPED {len(dropped)} row(s) with no derivable "
            f"repo (neither repository_url nor a parseable html_url) — they are "
            f"NOT in the index: {', '.join(dropped[:5])}"
            f"{', ...' if len(dropped) > 5 else ''}"
        )
        log.warning("%s", message)
        if errors is not None:
            errors.append(message)

    @staticmethod
    def _apply_since(path: str, since: datetime | None) -> str:
        """Append ``+updated:>=YYYY-MM-DD`` to a search path when ``since``
        is truthy. All four ``_ENDPOINTS`` already contain a ``q=`` segment
        with ``+``-joined qualifiers, so appending is safe. Day-precision
        matches GitHub search's supported granularity.

        Round-3 MEDIUM #1: normalise ``since`` to UTC before formatting.
        GitHub's ``updated:>=YYYY-MM-DD`` filter is UTC; if the caller
        passes an aware ``datetime`` in a non-UTC zone (e.g. ``+02:00``)
        the raw ``strftime`` yields the local date, which can be off by
        one from the UTC calendar date and refetch (or miss) a day's
        worth of already-indexed rows. Naive datetimes are treated as UTC
        (matching the CLI's ``_cmd_ingest`` which stamps naive ``--since``
        with ``UTC``)."""
        if not since:
            return path
        aware = since if since.tzinfo is not None else since.replace(tzinfo=UTC)
        utc_date = aware.astimezone(UTC).strftime("%Y-%m-%d")
        return f"{path}+updated:>={utc_date}"

    def ingest(self, since: datetime | None) -> IngestResult:
        """Count-only path retained for protocol compat + integration tests.

        Round-2 MEDIUM: previously duplicated ``iter_records``' fan-out
        body verbatim, drifting on any change (round-2 HIGH's ``since``
        push-down would have needed doing twice). Now this delegates to
        ``iter_records`` with a shared ``errors`` sink, preserving the
        per-endpoint error surfacing that ``IngestResult.errors``
        promises while removing the duplicate loop.

        Persistence is the CLI's job — this method only counts. Scope
        check happens inside ``iter_records`` so we don't double-check.
        """
        errors: list[str] = []
        added = sum(1 for _ in self.iter_records(since, errors=errors))
        return IngestResult(added=added, updated=0, skipped=0, errors=errors)

    def search(self, ast: QueryAST) -> list[Record]:
        """M1b passthrough: iterate PRs from the authored endpoint and apply
        the subset of AST filters this source understands. Real dispatch lives
        in M2's Store (SQLite/FTS5)."""
        out: list[Record] = []
        for pr in self._api_fetcher(
            f"/search/issues?q=is:pr+author:{self.login}"
        ):
            r = self._pr_to_record(pr)
            if r is None:
                continue
            wanted_state = ast.extra.get("state")
            if wanted_state and r.extra["state"] != wanted_state:
                continue
            wanted_author = ast.extra.get("author")
            if wanted_author and r.extra["author"] != wanted_author.lstrip("@"):
                continue
            out.append(r)
        return out


def _parse_iso(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def _row_label(row: dict) -> str:
    """Whatever identifies a dropped row well enough to go find it on GitHub.

    Best effort by construction — a row is only ever labelled here *because*
    it was too malformed to convert, so every field is suspect. ``repr`` keeps
    a surprising type readable instead of raising a second time inside the
    error path.
    """
    if not isinstance(row, dict):
        return f"<non-object row {type(row).__name__}>"
    url = row.get("html_url") or row.get("url")
    if isinstance(url, str) and url:
        return url
    return f"number={row.get('number')!r} id={row.get('id')!r}"


def _extract_repo(row: dict) -> str | None:
    """Derive ``owner/name`` from a /search/issues row.

    Codex Phase 2 BLOCKER: search API rows carry ``repository_url`` (e.g.
    ``https://api.github.com/repos/acme/api``) — parse the last two segments.
    If that's missing or unparseable, fall back to ``html_url`` (e.g.
    ``https://github.com/acme/api/pull/42``) — parse segments after the host.
    If BOTH are unusable, return ``None`` so the caller can skip + log
    rather than emit a ``unknown/unknown`` sentinel that collides across
    every unparseable row.
    """
    repo_url = row.get("repository_url") or ""
    if repo_url:
        # Expect .../repos/OWNER/NAME  → OWNER/NAME
        _, sep, tail = repo_url.partition("/repos/")
        if sep and tail:
            parts = [p for p in tail.split("/") if p]
            if len(parts) >= 2:
                return f"{parts[0]}/{parts[1]}"
    html_url = row.get("html_url") or ""
    if html_url:
        # Expect https://github.com/OWNER/NAME/(pull|issues)/N  → OWNER/NAME
        _, sep, tail = html_url.partition("github.com/")
        if sep and tail:
            parts = [p for p in tail.split("/") if p]
            if len(parts) >= 2:
                return f"{parts[0]}/{parts[1]}"
    return None
