"""Tools for the TraceLens Research Agent and a deterministic SEC EDGAR stand-in.

The upstream filing service is replayed from recorded behaviour: the first
``RATE_LIMITED_ATTEMPTS`` requests for a filing are answered with HTTP 429 and an
HTML error page (about 4.8k tokens), exactly as an overloaded edge proxy does.
After that window the service answers normally. The two tool variants differ
only in how they hand that response back to the agent.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

RATE_LIMITED_ATTEMPTS = 6

FILINGS: Dict[str, Dict[str, Any]] = {
    "0000320193-25-000079": {
        "company": "Example Corp",
        "form": "10-K",
        "fiscal_year": 2025,
        "period_end": "2025-09-27",
        "revenue_musd": 412_800,
        "prior_revenue_musd": 383_300,
        "operating_income_musd": 128_400,
        "risk_factors": [
            "Customer concentration in two contract manufacturers",
            "Export-control changes affecting accelerator shipments",
            "Foreign-exchange exposure in EMEA revenue",
        ],
        "source_url": "https://www.sec.gov/Archives/edgar/data/example/0000320193-25-000079.txt",
    }
}

FILING_SCHEMA = {
    "type": "object",
    "required": ["company", "form", "fiscal_year", "revenue_musd", "risk_factors"],
    "properties": {
        "company": {"type": "string"},
        "form": {"type": "string"},
        "fiscal_year": {"type": "integer"},
        "revenue_musd": {"type": "number"},
        "risk_factors": {"type": "array", "items": {"type": "string"}},
    },
}

SEARCH_SCHEMA = {
    "type": "object",
    "required": ["results"],
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["accession", "form", "company"],
                "properties": {
                    "accession": {"type": "string"},
                    "form": {"type": "string"},
                    "company": {"type": "string"},
                },
            },
        }
    },
}

TOOL_DEFINITIONS = [
    {
        "name": "search_filings",
        "description": "Find SEC filings for a company and form type.",
        "parameters": {
            "type": "object",
            "properties": {"company": {"type": "string"}, "form": {"type": "string"}},
            "required": ["company", "form"],
        },
    },
    {
        "name": "fetch_sec_filing",
        "description": "Download a filing by accession number and return key financials as JSON.",
        "parameters": {
            "type": "object",
            "properties": {"accession": {"type": "string"}},
            "required": ["accession"],
        },
    },
]


def count_tokens(text: str) -> int:
    """Deterministic token estimate close to BPE tokenizers (~4 chars/token).

    Splits words, numbers and punctuation the way a BPE tokenizer roughly does,
    then charges long words extra pieces. Used for replay-local usage numbers;
    live mode uses the provider's own usage counters instead.
    """
    pieces = re.findall(r"[A-Za-z]+|\d{1,3}|\s+|[^A-Za-z\d\s]", text)
    total = 0
    for p in pieces:
        if p.isspace():
            total += 1 if "\n" in p else 0
        elif p.isalpha():
            total += max(1, (len(p) + 5) // 6)
        else:
            total += 1
    return total


def _rate_limit_page(attempt: int) -> str:
    rows = []
    for i in range(60):
        rows.append(
            f"<tr class=\"rl-row rl-{(i * 7 + attempt) % 13}\"><td>edge-{i:03d}</td>"
            f"<td>request throttled</td><td>retry-after: 2</td>"
            f"<td>policy: fair-access-10rps</td><td>trace 7f3a{(i * 7919 + attempt) % 100000:05d}</td></tr>"
        )
    return (
        "<!DOCTYPE html><html><head><title>429 Too Many Requests</title>"
        "<style>.rl-row td{padding:2px 6px;border-bottom:1px solid #ddd}</style></head><body>"
        "<h1>429 Too Many Requests</h1><p>Your request rate exceeded the SEC fair access limit. "
        "Please slow down and retry later.</p><table>" + "".join(rows) + "</table></body></html>"
    )


@dataclass
class HttpResponse:
    status: int
    body: str
    headers: Dict[str, str] = field(default_factory=dict)


class EdgarStandIn:
    """Deterministic replay of an SEC EDGAR endpoint that rate-limits bursts."""

    def __init__(self, latency_scale: float = 1.0) -> None:
        self.attempts: Dict[str, int] = {}
        self.latency_scale = latency_scale

    def search(self, company: str, form: str) -> HttpResponse:
        time.sleep(0.18 * self.latency_scale)
        results = [
            {"accession": acc, "form": f["form"], "company": f["company"], "period_end": f["period_end"]}
            for acc, f in FILINGS.items()
            if f["form"].lower() == form.lower()
        ]
        return HttpResponse(200, json.dumps({"results": results}))

    def filing(self, accession: str) -> HttpResponse:
        n = self.attempts.get(accession, 0) + 1
        self.attempts[accession] = n
        time.sleep(0.22 * self.latency_scale)
        if n <= RATE_LIMITED_ATTEMPTS:
            return HttpResponse(429, _rate_limit_page(n), {"Retry-After": "2", "Content-Type": "text/html"})
        filing = FILINGS.get(accession)
        if filing is None:
            return HttpResponse(404, json.dumps({"error": "not_found"}))
        return HttpResponse(200, json.dumps(filing), {"Content-Type": "application/json"})

    def company_facts(self, accession: str) -> HttpResponse:
        time.sleep(0.31 * self.latency_scale)
        filing = FILINGS.get(accession)
        if filing is None:
            return HttpResponse(404, json.dumps({"error": "not_found"}))
        facts = dict(filing, served_from="xbrl-companyfacts-mirror")
        return HttpResponse(200, json.dumps(facts), {"Content-Type": "application/json"})


@dataclass
class ToolOutcome:
    """What the tool hands back to the agent loop."""

    content: str  # text appended to the conversation as the tool result
    ok: bool  # True when the result is a valid, usable payload
    http_status: int
    error_type: Optional[str] = None
    attempts: int = 1
    backoff_s: float = 0.0
    raw_tokens: int = 0
    fallback_used: bool = False


def _schema_error(payload: Any, schema: Dict[str, Any]) -> Optional[str]:
    try:
        import jsonschema

        jsonschema.validate(payload, schema)
        return None
    except ImportError:
        # Minimal fallback validator for the two schemas used here.
        if not isinstance(payload, dict):
            return "payload is not an object"
        for key in schema.get("required", []):
            if key not in payload:
                return f"missing required field '{key}'"
        return None
    except Exception as exc:
        return str(exc).splitlines()[0]


class BuggyTools:
    """Original tool layer: ignores HTTP status and returns the raw body."""

    variant = "buggy"

    def __init__(self, upstream: EdgarStandIn) -> None:
        self.upstream = upstream

    def search_filings(self, company: str, form: str) -> ToolOutcome:
        resp = self.upstream.search(company, form)
        return ToolOutcome(resp.body, True, resp.status, raw_tokens=count_tokens(resp.body))

    def fetch_sec_filing(self, accession: str) -> ToolOutcome:
        resp = self.upstream.filing(accession)
        # BUG: status code is never checked and the body is never validated.
        # A 429 HTML page is returned as if it were the filing.
        return ToolOutcome(resp.body, resp.status == 200, resp.status, raw_tokens=count_tokens(resp.body))


class FixedTools:
    """Fixed tool layer: status checks, JSON schema validation, bounded
    exponential backoff with Retry-After, and a short error summary."""

    variant = "fixed"

    def __init__(self, upstream: EdgarStandIn, max_attempts: int = 3, base_delay: float = 0.5) -> None:
        self.upstream = upstream
        self.max_attempts = max_attempts
        self.base_delay = base_delay

    def search_filings(self, company: str, form: str) -> ToolOutcome:
        resp = self.upstream.search(company, form)
        return self._validate(resp, SEARCH_SCHEMA, attempts=1, backoff=0.0)

    def fetch_sec_filing(self, accession: str) -> ToolOutcome:
        """Bounded retry with exponential backoff, then a fallback source.

        Retries at most max_attempts times, honouring Retry-After.
        If the primary endpoint is still throttling, falls back to the SEC
        XBRL company-facts mirror, which serves the same key figures.
        """
        backoff = 0.0
        resp = None
        attempt = 0
        for attempt in range(1, self.max_attempts + 1):
            resp = self.upstream.filing(accession)
            if resp.status == 200:
                return self._validate(resp, FILING_SCHEMA, attempts=attempt, backoff=backoff)
            if resp.status in (429, 502, 503, 504) and attempt < self.max_attempts:
                retry_after = float(resp.headers.get("Retry-After", 0) or 0)
                delay = min(max(retry_after, self.base_delay * (2 ** (attempt - 1))), 4.0)
                time.sleep(delay * self.upstream.latency_scale)
                backoff += delay * self.upstream.latency_scale
                continue
            break
        assert resp is not None
        if resp.status == 429:
            fb = self.upstream.company_facts(accession)
            outcome = self._validate(fb, FILING_SCHEMA, attempts=attempt + 1, backoff=backoff)
            outcome.fallback_used = True
            return outcome
        summary = {
            "error": "upstream_unavailable",
            "http_status": resp.status,
            "attempts": attempt,
            "hint": "The filing could not be retrieved. Tell the user and do not invent figures.",
        }
        text = json.dumps(summary)
        return ToolOutcome(text, False, resp.status, "upstream_unavailable", attempt, backoff, count_tokens(resp.body))

    def _validate(self, resp: HttpResponse, schema: Dict[str, Any], attempts: int, backoff: float) -> ToolOutcome:
        try:
            payload = json.loads(resp.body)
        except json.JSONDecodeError:
            payload = None
        problem = "response is not valid JSON" if payload is None else _schema_error(payload, schema)
        if problem:
            text = json.dumps({"error": "invalid_tool_payload", "detail": problem[:160]})
            return ToolOutcome(text, False, resp.status, "invalid_tool_payload", attempts, backoff, count_tokens(resp.body))
        return ToolOutcome(resp.body, True, resp.status, None, attempts, backoff, count_tokens(resp.body))


def make_tools(variant: str, latency_scale: float = 1.0):
    upstream = EdgarStandIn(latency_scale)
    if variant == "buggy":
        return BuggyTools(upstream)
    if variant == "fixed":
        return FixedTools(upstream)
    raise ValueError(f"unknown variant {variant!r}")
