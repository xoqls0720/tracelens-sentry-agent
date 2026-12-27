#!/usr/bin/env bash
# Send the before/after TraceLens runs to Sentry.
# Usage: SENTRY_DSN="https://<key>@<org>.ingest.sentry.io/<project>" ./scripts/send_to_sentry.sh
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -z "${SENTRY_DSN:-}" ]; then
  echo "SENTRY_DSN is not set. Create a free Sentry project, copy its DSN, then run:"
  echo "  SENTRY_DSN=... ./scripts/send_to_sentry.sh"
  exit 1
fi

if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi

export SENTRY_AGENT_HINTS=0
"$PY" agent/run_benchmark.py

echo
echo "Done. In Sentry open:"
echo "  Dashboards -> AI Agents (Overview, Models, Tools)"
echo "  Explore -> Traces, then switch the trace to the AI Spans view"
echo "  Conversations: conv_tracelens_before_buggy and conv_tracelens_after_fixed"
