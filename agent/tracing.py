"""Sentry Agent Tracing setup and local span capture for TraceLens.

Every span in this project is created by the official ``sentry-sdk`` (3.x,
streamed spans). A small recording transport keeps a copy of every envelope the
SDK emits, so the exact spans can be inspected locally, and forwards the same
envelope bytes to Sentry whenever ``SENTRY_DSN`` is configured.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import sentry_sdk
from sentry_sdk.transport import Transport

# Host/process attributes the SDK attaches automatically. They are useful in
# Sentry but would leak machine details into a published trace export, so the
# local copy drops them. The envelope forwarded to Sentry is untouched.
_LOCAL_DROP_ATTRS = {
    "server.address",
    "process.command_args",
    "process.pid",
    "process.executable.path",
    "thread.id",
    "thread.name",
}


class RecordingTransport(Transport):
    """Keeps every envelope locally and optionally forwards it to Sentry."""

    def __init__(self, dsn: Optional[str] = None) -> None:
        super().__init__({"dsn": dsn} if dsn else None)
        self.dsn = dsn
        self.envelopes: List[Dict[str, Any]] = []
        self.forwarded = 0
        self.forward_errors: List[str] = []
        self._endpoint = None
        self._auth = None
        if dsn:
            parsed = urlparse(dsn)
            project_id = parsed.path.strip("/").split("/")[-1]
            port = f":{parsed.port}" if parsed.port else ""
            self._endpoint = f"{parsed.scheme}://{parsed.hostname}{port}/api/{project_id}/envelope/"
            self._auth = (
                "Sentry sentry_version=7, sentry_client=sentry.python/"
                f"{sentry_sdk.VERSION}, sentry_key={parsed.username}"
            )

    def capture_envelope(self, envelope: Any) -> None:
        raw = envelope.serialize()
        self.envelopes.append(_decode_envelope(raw))
        if self._endpoint:
            self._forward(raw)

    def _forward(self, raw: bytes) -> None:
        req = urllib.request.Request(
            self._endpoint,
            data=raw,
            method="POST",
            headers={
                "Content-Type": "application/x-sentry-envelope",
                "X-Sentry-Auth": self._auth,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                if 200 <= resp.status < 300:
                    self.forwarded += 1
                else:
                    self.forward_errors.append(f"HTTP {resp.status}")
        except Exception as exc:  # network problems must not crash the agent
            self.forward_errors.append(type(exc).__name__ + ": " + str(exc)[:200])


def _decode_envelope(raw: bytes) -> Dict[str, Any]:
    lines = [line for line in raw.split(b"\n") if line.strip()]
    header = json.loads(lines[0])
    items = []
    idx = 1
    while idx + 1 < len(lines):
        item_header = json.loads(lines[idx])
        payload = json.loads(lines[idx + 1])
        items.append({"header": item_header, "payload": payload})
        idx += 2
    return {"header": header, "items": items}


_TRANSPORT: Optional[RecordingTransport] = None


def init_sentry(environment: str = "benchmark") -> RecordingTransport:
    """Initialise sentry-sdk once. Uses SENTRY_DSN from the environment if set."""
    global _TRANSPORT
    dsn = os.environ.get("SENTRY_DSN", "").strip() or None
    _TRANSPORT = RecordingTransport(dsn)
    sentry_sdk.init(
        dsn=dsn or "https://local-capture@localhost.invalid/1",
        traces_sample_rate=1.0,
        transport=_TRANSPORT,
        environment=environment,
        release="tracelens-research-agent@1.0.0",
        server_name="tracelens-runner",
    )
    return _TRANSPORT


def get_transport() -> RecordingTransport:
    assert _TRANSPORT is not None, "init_sentry() must be called first"
    return _TRANSPORT


def _plain(value: Any) -> Any:
    if isinstance(value, dict) and "value" in value:
        return value["value"]
    return value


def export_spans(transport: RecordingTransport) -> List[Dict[str, Any]]:
    """Flatten captured streamed-span envelopes into plain span records."""
    spans: List[Dict[str, Any]] = []
    for env in transport.envelopes:
        for item in env["items"]:
            if item["header"].get("type") != "span":
                continue
            for s in item["payload"].get("items", []):
                attrs = {
                    k: _plain(v)
                    for k, v in s.get("attributes", {}).items()
                    if k not in _LOCAL_DROP_ATTRS
                }
                spans.append(
                    {
                        "trace_id": s["trace_id"],
                        "span_id": s["span_id"],
                        "parent_span_id": s.get("parent_span_id"),
                        "name": s["name"],
                        "op": attrs.get("sentry.op"),
                        "status": s.get("status", "ok"),
                        "is_segment": s.get("is_segment", False),
                        "start_timestamp": s["start_timestamp"],
                        "end_timestamp": s["end_timestamp"],
                        "duration_ms": round((s["end_timestamp"] - s["start_timestamp"]) * 1000, 1),
                        "attributes": attrs,
                    }
                )
    spans.sort(key=lambda s: s["start_timestamp"])
    return spans
