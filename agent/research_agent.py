#!/usr/bin/env python3
"""TraceLens Research Agent: an SEC-filing research agent instrumented with
Sentry Agent Tracing (gen_ai.invoke_agent / gen_ai.chat / gen_ai.execute_tool).

Modes
-----
  --mode replay-local  deterministic open-weight model simulator
                       (llama-3.3-70b-instruct style tool-calling behaviour).
                       Uses the exact same sentry-sdk instrumentation and
                       captures the emitted spans locally.
  --mode live          calls any OpenAI-compatible chat endpoint
                       (OpenAI, OpenRouter, Ollama, vLLM, ...) and sends spans
                       to SENTRY_DSN when it is set.

Variants
--------
  --variant buggy      original tool layer (silent 429 passthrough, no backoff)
  --variant fixed      schema-validated tools, bounded backoff, pruned history
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple

import sentry_sdk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tools import TOOL_DEFINITIONS, count_tokens, make_tools  # noqa: E402
from tracing import export_spans, init_sentry  # noqa: E402

AGENT_NAME = "TraceLens Research Agent"
REPLAY_MODEL = "llama-3.3-70b-instruct"

SYSTEM_PROMPT = (
    "You are TraceLens, a careful equity research assistant. Answer questions about "
    "public company filings using the tools provided. First call search_filings to "
    "locate the filing, then call fetch_sec_filing with the accession number. Only "
    "use figures that appear in tool results, cite the accession number, and say "
    "clearly when a filing could not be retrieved. Keep the final answer under 120 words."
)

DEFAULT_QUESTION = (
    "What was Example Corp's fiscal 2025 revenue in its latest 10-K, how did it change "
    "year over year, and which risk factors did the filing highlight?"
)

# Reference prices for cost estimates, USD per 1M tokens (OpenRouter listing for
# Llama 3.3 70B Instruct). Override with PRICE_INPUT_PER_M / PRICE_OUTPUT_PER_M.
DEFAULT_PRICE_IN = 0.12
DEFAULT_PRICE_OUT = 0.30

MAX_STEPS = 14


def _messages_tokens(messages: List[Dict[str, Any]]) -> int:
    total = 0
    for m in messages:
        total += 4  # per-message chat template overhead
        total += count_tokens(m.get("content") or "")
        if m.get("tool_calls"):
            total += count_tokens(json.dumps(m["tool_calls"]))
    return total + 3


def _to_sentry_messages(messages: List[Dict[str, Any]]) -> str:
    out = []
    for m in messages:
        parts: List[Dict[str, Any]] = []
        if m.get("content"):
            parts.append({"type": "text", "content": m["content"]})
        for tc in m.get("tool_calls") or []:
            parts.append(
                {
                    "type": "tool_call",
                    "id": tc["id"],
                    "name": tc["function"]["name"],
                    "arguments": tc["function"]["arguments"],
                }
            )
        entry: Dict[str, Any] = {"role": m["role"], "parts": parts}
        if m.get("tool_call_id"):
            entry["tool_call_id"] = m["tool_call_id"]
        out.append(entry)
    return json.dumps(out)


class ReplayModel:
    """Deterministic stand-in for an open-weight instruct model with tool calling.

    It reproduces the behaviour observed from llama-3.3-70b-instruct style models
    in this loop: it follows the plan (search, then fetch), treats any tool
    output that does not contain the requested figures as a failed fetch and
    tries the same call again, and writes a sourced answer once it has JSON.
    Latency is modelled from token counts with a fixed throughput profile so
    replay runs are reproducible.
    """

    provider = "replay-local"
    model = REPLAY_MODEL
    prefill_tokens_per_s = 3200.0
    decode_tokens_per_s = 62.0
    base_latency_s = 0.21

    def __init__(self, latency_scale: float = 1.0) -> None:
        self.latency_scale = latency_scale

    def chat(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        searched = any(m.get("name") == "search_filings" for m in tool_msgs)
        filing = None
        accession = "0000320193-25-000079"
        for m in tool_msgs:
            if m.get("name") == "search_filings":
                try:
                    accession = json.loads(m["content"])["results"][0]["accession"]
                except Exception:
                    pass
            if m.get("name") == "fetch_sec_filing":
                try:
                    payload = json.loads(m["content"])
                    if isinstance(payload, dict) and "revenue_musd" in payload:
                        filing = payload
                except Exception:
                    pass

        if not searched:
            call = ("search_filings", {"company": "Example Corp", "form": "10-K"})
            message = self._tool_call(*call, len(tool_msgs))
        elif filing is None:
            message = self._tool_call("fetch_sec_filing", {"accession": accession}, len(tool_msgs))
        else:
            rev = filing["revenue_musd"]
            prior = filing.get("prior_revenue_musd")
            change = (rev - prior) / prior * 100 if prior else None
            risks = "; ".join(filing.get("risk_factors", []))
            text = (
                f"{filing['company']} reported fiscal {filing['fiscal_year']} revenue of "
                f"${rev / 1000:.1f} billion in its {filing['form']} (accession {accession})"
            )
            if change is not None:
                text += f", up {change:.1f}% from ${prior / 1000:.1f} billion a year earlier"
            text += f". The filing highlighted these risk factors: {risks}."
            message = {"role": "assistant", "content": text}

        in_tok = _messages_tokens(messages)
        out_tok = count_tokens(message.get("content") or "") + (
            count_tokens(json.dumps(message["tool_calls"])) if message.get("tool_calls") else 0
        )
        latency = (
            self.base_latency_s
            + in_tok / self.prefill_tokens_per_s
            + out_tok / self.decode_tokens_per_s
        ) * self.latency_scale
        time.sleep(latency)
        return {
            "message": message,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
            "response_model": self.model,
            "response_id": None,
        }

    @staticmethod
    def _tool_call(name: str, args: Dict[str, Any], idx: int) -> Dict[str, Any]:
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": f"call_{idx + 1:02d}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            ],
        }


class LiveModel:
    """OpenAI-compatible chat completions client (stdlib only)."""

    def __init__(self) -> None:
        self.base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.api_key = os.environ.get("OPENAI_API_KEY", "")
        self.model = os.environ.get("OPENAI_MODEL", "meta-llama/llama-3.3-70b-instruct")
        host = self.base_url.lower()
        if "openrouter" in host:
            self.provider = "openrouter"
        elif "localhost" in host or "127.0.0.1" in host or "ollama" in host:
            self.provider = "ollama"
        elif "openai.com" in host:
            self.provider = "openai"
        else:
            self.provider = "openai-compatible"

    def chat(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        body = {
            "model": self.model,
            "messages": messages,
            "tools": [{"type": "function", "function": t} for t in TOOL_DEFINITIONS],
            "temperature": 0,
        }
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(body).encode(),
            method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
        choice = data["choices"][0]
        msg = choice["message"]
        usage = data.get("usage") or {}
        message: Dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
        if msg.get("tool_calls"):
            message["tool_calls"] = msg["tool_calls"]
        return {
            "message": message,
            "input_tokens": usage.get("prompt_tokens") or _messages_tokens(messages),
            "output_tokens": usage.get("completion_tokens")
            or count_tokens(message["content"] or json.dumps(message.get("tool_calls", []))),
            "finish_reason": choice.get("finish_reason"),
            "response_model": data.get("model", self.model),
            "response_id": data.get("id"),
        }


def prune_history(messages: List[Dict[str, Any]], keep_recent_tool: int = 2) -> Tuple[List[Dict[str, Any]], int]:
    """Conversation-window pruning: drop superseded failed tool outputs.

    Failed fetch results older than the most recent ``keep_recent_tool`` tool
    messages are replaced by a one-line stub, so stale errors stop being
    re-sent (and re-billed) on every later model call.
    """
    tool_idx = [i for i, m in enumerate(messages) if m["role"] == "tool"]
    stale = set(tool_idx[:-keep_recent_tool]) if len(tool_idx) > keep_recent_tool else set()
    pruned = 0
    out = []
    for i, m in enumerate(messages):
        if i in stale and m["role"] == "tool" and '"error"' in (m.get("content") or ""):
            stub = "[earlier tool error omitted]"
            pruned += max(0, count_tokens(m["content"]) - count_tokens(stub))
            m = dict(m, content=stub)
        out.append(m)
    return out, pruned


def run_agent(
    variant: str = "buggy",
    mode: str = "replay-local",
    question: str = DEFAULT_QUESTION,
    conversation_id: Optional[str] = None,
    latency_scale: float = 1.0,
) -> Dict[str, Any]:
    conversation_id = conversation_id or f"conv_tracelens_{variant}_{uuid.uuid4().hex[:8]}"
    model = ReplayModel(latency_scale) if mode == "replay-local" else LiveModel()
    tools = make_tools(variant, latency_scale if mode == "replay-local" else 1.0)
    fixed = variant == "fixed"

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    replay: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    stats = {
        "model_calls": 0,
        "tool_calls": 0,
        "broken_tool_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "upstream_attempts": 0,
        "backoff_s": 0.0,
        "pruned_tokens": 0,
        "peak_prompt_tokens": 0,
    }
    final_answer = ""
    started = time.time()

    with sentry_sdk.new_scope() as scope:
        scope.set_attribute("gen_ai.conversation.id", conversation_id)
        scope.set_tag("tracelens.variant", variant)
        scope.set_tag("tracelens.mode", mode)
        with sentry_sdk.start_span(
            name=f"invoke_agent {AGENT_NAME}",
            attributes={
                "sentry.op": "gen_ai.invoke_agent",
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": AGENT_NAME,
                "gen_ai.provider.name": model.provider,
                "gen_ai.system": model.provider,
                "gen_ai.request.model": model.model,
                "gen_ai.conversation.id": conversation_id,
                "gen_ai.input.messages": _to_sentry_messages(messages),
                "gen_ai.tool.definitions": json.dumps(TOOL_DEFINITIONS),
                "tracelens.variant": variant,
            },
        ) as agent_span:
            for _step in range(MAX_STEPS):
                prompt_messages = messages
                if fixed:
                    prompt_messages, pruned = prune_history(messages)
                    stats["pruned_tokens"] += pruned
                with sentry_sdk.start_span(
                    name=f"chat {model.model}",
                    attributes={
                        "sentry.op": "gen_ai.chat",
                        "gen_ai.operation.name": "chat",
                        "gen_ai.provider.name": model.provider,
                        "gen_ai.system": model.provider,
                        "gen_ai.request.model": model.model,
                        "gen_ai.agent.name": AGENT_NAME,
                        "gen_ai.conversation.id": conversation_id,
                        "gen_ai.input.messages": _to_sentry_messages(prompt_messages),
                        "tracelens.variant": variant,
                    },
                ) as chat_span:
                    try:
                        result = model.chat(prompt_messages)
                    except (urllib.error.URLError, urllib.error.HTTPError) as exc:
                        chat_span.status = "error"
                        chat_span.set_attribute("error.type", type(exc).__name__)
                        raise
                    chat_span.set_attribute("gen_ai.usage.input_tokens", result["input_tokens"])
                    chat_span.set_attribute("gen_ai.usage.output_tokens", result["output_tokens"])
                    chat_span.set_attribute(
                        "gen_ai.usage.total_tokens", result["input_tokens"] + result["output_tokens"]
                    )
                    chat_span.set_attribute("gen_ai.response.model", result["response_model"])
                    if result.get("response_id"):
                        chat_span.set_attribute("gen_ai.response.id", result["response_id"])
                    chat_span.set_attribute(
                        "gen_ai.response.finish_reasons", json.dumps([result["finish_reason"]])
                    )
                    reply = result["message"]
                    out_parts: List[Dict[str, Any]] = []
                    if reply.get("content"):
                        out_parts.append({"type": "text", "content": reply["content"]})
                    for tc in reply.get("tool_calls") or []:
                        out_parts.append(
                            {
                                "type": "tool_call",
                                "id": tc["id"],
                                "name": tc["function"]["name"],
                                "arguments": tc["function"]["arguments"],
                            }
                        )
                    chat_span.set_attribute(
                        "gen_ai.output.messages", json.dumps([{"role": "assistant", "parts": out_parts}])
                    )
                stats["model_calls"] += 1
                stats["input_tokens"] += result["input_tokens"]
                stats["output_tokens"] += result["output_tokens"]
                stats["peak_prompt_tokens"] = max(stats["peak_prompt_tokens"], result["input_tokens"])
                messages.append(reply)
                replay.append(reply)

                tool_calls = reply.get("tool_calls") or []
                if not tool_calls:
                    final_answer = reply.get("content") or ""
                    break

                for tc in tool_calls:
                    name = tc["function"]["name"]
                    try:
                        args = json.loads(tc["function"].get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    with sentry_sdk.start_span(
                        name=f"execute_tool {name}",
                        attributes={
                            "sentry.op": "gen_ai.execute_tool",
                            "gen_ai.operation.name": "execute_tool",
                            "gen_ai.tool.name": name,
                            "gen_ai.agent.name": AGENT_NAME,
                            "gen_ai.conversation.id": conversation_id,
                            "gen_ai.tool.call.arguments": json.dumps(args),
                            "tracelens.variant": variant,
                        },
                    ) as tool_span:
                        fn = getattr(tools, name, None)
                        if fn is None:
                            outcome_content = json.dumps({"error": "unknown_tool", "name": name})
                            ok, status, attempts, backoff, raw_tokens = False, 0, 1, 0.0, 0
                        else:
                            outcome = fn(**args)
                            outcome_content = outcome.content
                            ok, status = outcome.ok, outcome.http_status
                            attempts, backoff, raw_tokens = outcome.attempts, outcome.backoff_s, outcome.raw_tokens
                        tool_span.set_attribute("gen_ai.tool.call.result", outcome_content[:4000])
                        tool_span.set_attribute("http.response.status_code", status)
                        tool_span.set_attribute("tracelens.tool.upstream_attempts", attempts)
                        tool_span.set_attribute("tracelens.tool.result_tokens", count_tokens(outcome_content))
                        tool_span.set_attribute("tracelens.tool.raw_response_tokens", raw_tokens)
                        if fn is not None and getattr(outcome, "fallback_used", False):
                            tool_span.set_attribute("tracelens.tool.fallback_used", True)
                            tool_span.set_attribute("tracelens.tool.fallback_source", "xbrl-companyfacts-mirror")
                        if backoff:
                            tool_span.set_attribute("tracelens.tool.backoff_s", round(backoff, 3))
                        if not ok:
                            # The buggy layer never raised, so the failure was invisible
                            # to the caller; tracing still records the upstream status.
                            tool_span.status = "error"
                            tool_span.set_attribute("error.type", f"http_{status}" if status else "tool_error")
                            tool_span.set_attribute("sentry.status.message", f"upstream returned HTTP {status}")
                            stats["broken_tool_calls"] += 1
                    stats["tool_calls"] += 1
                    stats["upstream_attempts"] += attempts
                    stats["backoff_s"] += backoff
                    tool_msg = {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": name,
                        "content": outcome_content,
                    }
                    messages.append(tool_msg)
                    replay.append(tool_msg)

            agent_span.set_attribute(
                "gen_ai.output.messages",
                json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": final_answer}]}]),
            )
            agent_span.set_attribute("gen_ai.usage.input_tokens", stats["input_tokens"])
            agent_span.set_attribute("gen_ai.usage.output_tokens", stats["output_tokens"])
            agent_span.set_attribute("tracelens.broken_tool_calls", stats["broken_tool_calls"])
            trace_id = agent_span.trace_id

    elapsed = time.time() - started
    price_in = float(os.environ.get("PRICE_INPUT_PER_M", DEFAULT_PRICE_IN))
    price_out = float(os.environ.get("PRICE_OUTPUT_PER_M", DEFAULT_PRICE_OUT))
    cost = stats["input_tokens"] / 1e6 * price_in + stats["output_tokens"] / 1e6 * price_out
    return {
        "variant": variant,
        "mode": mode,
        "agent": AGENT_NAME,
        "model": model.model,
        "provider": model.provider,
        "conversation_id": conversation_id,
        "trace_id": trace_id,
        "question": question,
        "final_answer": final_answer,
        "wall_time_s": round(elapsed, 3),
        "stats": stats,
        "estimated_cost_usd": round(cost, 6),
        "price_basis": {"input_per_m_usd": price_in, "output_per_m_usd": price_out},
        "conversation": replay,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="TraceLens Research Agent with Sentry Agent Tracing")
    parser.add_argument("--mode", choices=["replay-local", "live"], default="replay-local")
    parser.add_argument("--variant", choices=["buggy", "fixed"], default="buggy")
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument("--conversation-id", default=None)
    parser.add_argument("--out", default=None, help="write the captured spans and run summary to this JSON file")
    parser.add_argument("--latency-scale", type=float, default=1.0, help="replay-local only: scale modelled delays")
    args = parser.parse_args()

    transport = init_sentry(environment=f"{args.mode}-{args.variant}")
    run = run_agent(args.variant, args.mode, args.question, args.conversation_id, args.latency_scale)
    sentry_sdk.flush(timeout=10)
    spans = export_spans(transport)
    run["spans"] = spans
    run["sentry"] = {
        "sdk": f"sentry-sdk {sentry_sdk.VERSION}",
        "dsn_configured": bool(transport.dsn),
        "envelopes_forwarded": transport.forwarded,
        "forward_errors": transport.forward_errors,
    }
    s = run["stats"]
    print(
        f"[{args.mode}/{args.variant}] trace={run['trace_id']} spans={len(spans)} "
        f"model_calls={s['model_calls']} tool_calls={s['tool_calls']} broken_tool_calls={s['broken_tool_calls']} "
        f"input_tokens={s['input_tokens']} output_tokens={s['output_tokens']} "
        f"wall={run['wall_time_s']}s cost=${run['estimated_cost_usd']:.5f}"
    )
    print("answer:", run["final_answer"])
    if transport.dsn:
        print(f"sentry: forwarded {transport.forwarded} envelopes, errors={transport.forward_errors}")
    else:
        print("sentry: SENTRY_DSN not set, spans captured locally only")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(run, fh, indent=2)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
