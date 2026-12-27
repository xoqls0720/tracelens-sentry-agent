---
title: "Debugging a Broken Tool-Call Loop and a 138x Token Blow-Up with Sentry Agent Tracing"
published: false
tags: sentrychallenge, sentry, ai, agents
---

*This is a submission for the [Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02).*

## What I Built

**TraceLens Research Agent** is a small Python agent that answers questions about SEC filings. It searches for a filing, downloads it, and writes a short sourced answer. I instrumented it by hand with the official Sentry Python SDK (`sentry-sdk` 3.1.0) using the Agent Tracing span conventions:

- `gen_ai.invoke_agent` for the whole agent run
- `gen_ai.chat` for every model call, with `gen_ai.request.model`, `gen_ai.usage.input_tokens` and `gen_ai.usage.output_tokens`
- `gen_ai.execute_tool` for every tool call, with `gen_ai.tool.name`, the arguments, the result and the upstream HTTP status
- `gen_ai.conversation.id` on every span, so the run shows up in Sentry Conversations

The agent had a bug that was hard to see from logs: one tool silently passed an HTTP 429 error page back to the model as if it were the filing. The model kept retrying, and each retry dragged every earlier error page back into the prompt. The traces made both problems obvious, and they made the fix measurable.

The project runs in two modes with the same instrumentation:

- `--mode replay-local` uses a deterministic simulator of an open-weight model (`llama-3.3-70b-instruct` style tool calling) and a replayed SEC endpoint that rate-limits the first six download attempts. Spans are captured locally, and they are also sent to Sentry when `SENTRY_DSN` is set.
- `--mode live` calls any OpenAI-compatible endpoint (OpenAI, OpenRouter, Ollama, vLLM) and uses the provider's own token usage numbers.

## Live Demo & Code

- **Live trace explorer:** https://tracelens-sentry-demo.pages.dev
- **Code:** https://github.com/xoqls0720/tracelens-sentry-agent
- **Sentry traces (live ingested via `sentry-sdk` 3.1.0):** Before (buggy) `e18f325a09d7433abd558dc1e347750e` (`conv_tracelens_before_buggy`, 57.07 s, 18 spans, 6 tool errors, 136K tokens) · After (fixed) `7946b5da9d8741b78d3fba33c9ebb2b1` (`conv_tracelens_after_fixed`, 10.16 s, 6 spans, 0 errors, 1.2K tokens)

The explorer loads the exact span records that `sentry-sdk` emitted for the buggy run and the fixed run. You can switch between **Before**, **After** and **Compare**, click any span to inspect its `gen_ai.*` attributes, and open the **Conversation replay** tab to read the messages behind the trace.

![Trace explorer showing the buggy run waterfall](demo_live_waterfall.png)

![Sentry AI Agents Overview dashboard comparing the buggy and fixed traces](sentry_01_ai_agents_dashboard.png)

## How the Agent Performs (Latency, Tokens, Cost)

Both runs answer the same question and produce the same final answer. Numbers come from `python agent/run_benchmark.py` in replay-local mode.

| Metric | Before (buggy) | After (fixed) | Change |
| --- | ---: | ---: | ---: |
| Wall-clock latency | 57.05 s | 10.15 s | -82.2% |
| Input tokens (sum over model calls) | 135,976 | 985 | -99.3% |
| Peak prompt size | 30,157 | 556 | -98.2% |
| Output tokens | 675 | 249 | -63.1% |
| Model calls | 9 | 3 | -6 |
| Tool calls | 8 | 2 | -6 |
| Broken tool calls (HTTP 429) | 6 | 0 | -6 |
| Estimated cost per run | $0.01652 | $0.00019 | -98.8% |

Cost uses a reference price of $0.12 per million input tokens and $0.30 per million output tokens. Replay-local latency is modelled from token counts with a fixed throughput profile (3,200 prompt tokens/s prefill, 62 tokens/s decode), plus real tool delays and backoff sleeps, so the runs are reproducible. Token counts are measured from the actual conversation text.

![Before and after comparison in the trace explorer](demo_live_compare.png)

## What Went Wrong (Broken Tool Calls & Wasted Tokens)

**Broken tool calls.** `fetch_sec_filing` never checked the HTTP status:

```python
def fetch_sec_filing(self, accession: str) -> ToolOutcome:
    resp = self.upstream.filing(accession)
    # BUG: status code is never checked and the body is never validated.
    # A 429 HTML page is returned as if it were the filing.
    return ToolOutcome(resp.body, resp.status == 200, resp.status, raw_tokens=count_tokens(resp.body))
```

The SEC endpoint answered the first six download attempts with HTTP 429 and an HTML error page of about 4,850 tokens. The tool returned that page as ordinary text. Nothing raised an exception, so the application logs looked normal. In the trace, though, each of those `execute_tool fetch_sec_filing` spans carries `http.response.status_code = 429` and ends with status `error`. Six red tool spans in a row, all with the same arguments, was the first clue.

**Wasted tokens.** The model saw a page that did not contain the figures it asked for, so it called the same tool again. Every error page stayed in the conversation history. The `gen_ai.usage.input_tokens` attribute on the `chat` spans shows the prompt growing by roughly one error page per retry:

| Model call | Input tokens (before) | Chat span duration |
| ---: | ---: | ---: |
| 1 | 140 | 1.51 s |
| 2 | 289 | 1.45 s |
| 3 | 5,225 | 2.99 s |
| 4 | 10,161 | 4.53 s |
| 5 | 15,097 | 6.08 s |
| 6 | 20,033 | 7.62 s |
| 7 | 24,969 | 9.16 s |
| 8 | 29,905 | 10.71 s |
| 9 | 30,157 | 11.26 s |

The seventh download finally succeeded, and the agent produced the right answer, but only after paying for about 136k input tokens and 57 seconds. Most of that was re-reading error pages.

![Conversation replay of the fixed run](demo_live_conversation.png)

![Sentry Trace Waterfall for the buggy run showing 6 repeated HTTP 429 execute_tool error spans and escalating chat durations](sentry_02_trace_waterfall_buggy.png)

## How I Fixed It (Code Diff + Before/After Span Metrics)

The fix is in the tool layer, so the model never sees a raw error page:

1. **Check the status and validate the payload** against a JSON schema before returning it.
2. **Retry with bounded exponential backoff**, honouring `Retry-After`, at most three times.
3. **Fall back to a second source**, the XBRL company-facts mirror, when the primary endpoint keeps throttling.
4. **Return a short error summary** instead of the raw body if everything fails.
5. **Prune stale tool errors** from the conversation window, so an old failure is not re-sent on every later model call.

```diff
 def fetch_sec_filing(self, accession: str) -> ToolOutcome:
-    resp = self.upstream.filing(accession)
-    # status code is never checked and the body is never validated
-    return ToolOutcome(resp.body, resp.status == 200, resp.status, ...)
+    backoff = 0.0
+    for attempt in range(1, self.max_attempts + 1):
+        resp = self.upstream.filing(accession)
+        if resp.status == 200:
+            return self._validate(resp, FILING_SCHEMA, attempts=attempt, backoff=backoff)
+        if resp.status in (429, 502, 503, 504) and attempt < self.max_attempts:
+            delay = min(max(retry_after(resp), self.base_delay * 2 ** (attempt - 1)), 4.0)
+            time.sleep(delay)
+            backoff += delay
+            continue
+        break
+    if resp.status == 429:
+        outcome = self._validate(self.upstream.company_facts(accession), FILING_SCHEMA, ...)
+        outcome.fallback_used = True
+        return outcome
+    return short_error_summary(resp)
```

In the fixed trace, `execute_tool fetch_sec_filing` is a single span with status `ok`. Its attributes show what happened inside: `tracelens.tool.upstream_attempts = 4` and `tracelens.tool.fallback_used = true`. The three `chat` spans use 140, 289 and 556 input tokens. There are no error tool spans, and the final answer is identical to the buggy run.

The trade-off is visible too: the fixed tool span takes about 4.97 s because it waits through backoff before falling back. That is still far cheaper than six model retries over a growing prompt.

## How the Agent Is Set Up in Sentry

```python
import sentry_sdk

sentry_sdk.init(
    dsn=os.environ.get("SENTRY_DSN"),
    traces_sample_rate=1.0,
    release="tracelens-research-agent@1.0.0",
)

with sentry_sdk.new_scope() as scope:
    scope.set_attribute("gen_ai.conversation.id", conversation_id)
    with sentry_sdk.start_span(
        name="invoke_agent TraceLens Research Agent",
        attributes={
            "sentry.op": "gen_ai.invoke_agent",
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": "TraceLens Research Agent",
            "gen_ai.request.model": model.model,
        },
    ) as agent_span:
        ...  # chat and execute_tool spans are created inside and become children
```

Each model call is wrapped like this:

```python
with sentry_sdk.start_span(
    name=f"chat {model.model}",
    attributes={
        "sentry.op": "gen_ai.chat",
        "gen_ai.operation.name": "chat",
        "gen_ai.request.model": model.model,
        "gen_ai.conversation.id": conversation_id,
        "gen_ai.input.messages": to_sentry_messages(messages),
    },
) as chat_span:
    result = model.chat(messages)
    chat_span.set_attribute("gen_ai.usage.input_tokens", result["input_tokens"])
    chat_span.set_attribute("gen_ai.usage.output_tokens", result["output_tokens"])
```

To reproduce the traces locally:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python agent/run_benchmark.py
pytest -q
```

To send both runs to Sentry:

```bash
SENTRY_DSN="https://<key>@<org>.ingest.sentry.io/<project>" ./scripts/send_to_sentry.sh
```

## Bonus: Conversations, Broken Tool Calls & Wasted Tokens

- **Conversations.** Every span in a run carries the same `gen_ai.conversation.id` (`conv_tracelens_before_buggy` or `conv_tracelens_after_fixed`), and chat and tool spans record `gen_ai.input.messages`, `gen_ai.output.messages` and `gen_ai.tool.call.result`. In the Conversations view, the buggy session reads as a repeated "fetch, error page, fetch again" exchange, which is the behaviour the waterfall summarises.
- **Broken tool calls.** The six failing `execute_tool fetch_sec_filing` spans are marked `error` with `http.response.status_code = 429`, so they count toward tool errors even though the tool never raised. After the fix the count is zero.
- **Wasted tokens.** Plotting `gen_ai.usage.input_tokens` per `chat` span shows the staircase from 289 to 30,157 tokens. Comparing the summed input tokens of the two runs shows that the retries cost about 138 times as many input tokens as the fixed run.

![Sentry Trace Waterfall for the fixed run showing 6 clean spans, 0 errors, and 10.16s total duration](sentry_03_trace_waterfall_fixed.png)

## What I Learned

A tool that swallows an upstream error turns a small infrastructure problem into an expensive agent loop. Exceptions and logs did not show it. The span attributes did: repeated tool spans with the same arguments, an HTTP status on each one, and input token counts that climbed by the same amount on every model call. Once those three signals were side by side, the fix and the measurement were straightforward.
