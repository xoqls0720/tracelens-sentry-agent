
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "agent"))

import sentry_sdk  # noqa: E402
from research_agent import run_agent  # noqa: E402
from tracing import export_spans, init_sentry  # noqa: E402

SCALE = 0.1


@pytest.fixture(scope="module")
def runs():
    transport = init_sentry(environment="test")
    buggy = run_agent("buggy", "replay-local", conversation_id="conv_test_buggy", latency_scale=SCALE)
    sentry_sdk.flush()
    buggy["spans"] = export_spans(transport)
    transport.envelopes.clear()
    fixed = run_agent("fixed", "replay-local", conversation_id="conv_test_fixed", latency_scale=SCALE)
    sentry_sdk.flush()
    fixed["spans"] = export_spans(transport)
    sentry_sdk.flush()
    return buggy, fixed


def ops(run):
    return [s["op"] for s in run["spans"]]


def test_sdk_emits_agent_chat_and_tool_spans(runs):
    for run in runs:
        o = ops(run)
        assert "gen_ai.invoke_agent" in o
        assert "gen_ai.chat" in o
        assert "gen_ai.execute_tool" in o
        roots = [s for s in run["spans"] if s["op"] == "gen_ai.invoke_agent"]
        assert len(roots) == 1 and roots[0]["is_segment"]
        for s in run["spans"]:
            if s is not roots[0]:
                assert s["parent_span_id"] == roots[0]["span_id"]


def test_chat_spans_carry_model_and_token_usage(runs):
    for run in runs:
        chats = [s for s in run["spans"] if s["op"] == "gen_ai.chat"]
        assert len(chats) == run["stats"]["model_calls"]
        for c in chats:
            a = c["attributes"]
            assert a["gen_ai.request.model"] == "llama-3.3-70b-instruct"
            assert a["gen_ai.operation.name"] == "chat"
            assert a["gen_ai.usage.input_tokens"] > 0
            assert a["gen_ai.usage.output_tokens"] > 0
            assert a["gen_ai.system"]


def test_tool_spans_carry_tool_name_and_conversation_id(runs):
    buggy, fixed = runs
    for run, cid in ((buggy, "conv_test_buggy"), (fixed, "conv_test_fixed")):
        for s in run["spans"]:
            assert s["attributes"]["gen_ai.conversation.id"] == cid
        tools = [s for s in run["spans"] if s["op"] == "gen_ai.execute_tool"]
        assert tools
        for t in tools:
            assert t["attributes"]["gen_ai.tool.name"] in {"search_filings", "fetch_sec_filing"}
            assert t["name"] == "execute_tool " + t["attributes"]["gen_ai.tool.name"]


def test_buggy_run_shows_six_broken_tool_calls(runs):
    buggy, _ = runs
    broken = [
        s for s in buggy["spans"]
        if s["op"] == "gen_ai.execute_tool" and s["status"] == "error"
    ]
    assert len(broken) == 6
    assert all(s["attributes"]["http.response.status_code"] == 429 for s in broken)
    assert buggy["stats"]["broken_tool_calls"] == 6
    # prompt grows by roughly one 4.8k-token error dump per retry
    inputs = [s["attributes"]["gen_ai.usage.input_tokens"] for s in buggy["spans"] if s["op"] == "gen_ai.chat"]
    jumps = [b - a for a, b in zip(inputs, inputs[1:])]
    assert max(jumps) > 4500


def test_fix_removes_broken_calls_and_cuts_tokens_and_latency(runs):
    buggy, fixed = runs
    assert fixed["stats"]["broken_tool_calls"] == 0
    assert not [s for s in fixed["spans"] if s["op"] == "gen_ai.execute_tool" and s["status"] == "error"]
    assert fixed["stats"]["input_tokens"] < buggy["stats"]["input_tokens"] * 0.30
    assert fixed["wall_time_s"] < buggy["wall_time_s"] * 0.40
    assert fixed["estimated_cost_usd"] < buggy["estimated_cost_usd"]
    assert fixed["final_answer"] == buggy["final_answer"]
    fetch = [s for s in fixed["spans"] if s["attributes"].get("gen_ai.tool.name") == "fetch_sec_filing"]
    assert len(fetch) == 1 and fetch[0]["attributes"].get("tracelens.tool.fallback_used") is True


def test_exported_traces_have_no_host_details(runs):
    for run in runs:
        blob = json.dumps(run["spans"])
        assert "server.address" not in blob
        assert "process.command_args" not in blob
