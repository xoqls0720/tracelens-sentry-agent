# TraceLens Research Agent

Debugging a broken tool-call loop and a token blow-up with Sentry Agent Tracing.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python agent/run_benchmark.py     # writes traces/before_buggy_spans.json and traces/after_fixed_spans.json
pytest -q
python -m http.server 8080 --directory demo
```

## Modes

- `python agent/research_agent.py --mode replay-local --variant buggy`
- `python agent/research_agent.py --mode replay-local --variant fixed`
- Live model: set `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL`, then `python agent/research_agent.py --mode live --variant fixed`

## Send traces to Sentry

```bash
SENTRY_DSN="https://<key>@<org>.ingest.sentry.io/<project>" ./scripts/send_to_sentry.sh
```

## Layout

- `agent/research_agent.py` agent loop and Sentry instrumentation
- `agent/tools.py` buggy and fixed tool layers, replayed SEC endpoint
- `agent/tracing.py` sentry-sdk setup, local envelope capture, forwarding to Sentry
- `agent/run_benchmark.py` before/after benchmark
- `demo/` static trace explorer
- `traces/` captured spans
- `submission/DEVTO_POST_SENTRY.md` draft post

Replay-local mode uses a deterministic model simulator with modelled latency. Token counts are measured from the conversation text.
