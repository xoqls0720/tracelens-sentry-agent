
import json, os, subprocess, sys, platform
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TR = os.path.join(ROOT, "traces")

def run(variant, out, cid):
    cmd = [sys.executable, os.path.join(ROOT, "agent", "research_agent.py"),
           "--mode", os.environ.get("TRACELENS_MODE", "replay-local"),
           "--variant", variant, "--out", os.path.relpath(out, os.getcwd()), "--conversation-id", cid]
    p = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, SENTRY_AGENT_HINTS="0"))
    sys.stdout.write(p.stdout)
    if p.returncode:
        sys.stderr.write(p.stderr)
        raise SystemExit(p.returncode)

def pct(before, after):
    return round((before - after) / before * 100, 1) if before else 0.0

def main():
    os.makedirs(TR, exist_ok=True)
    before_p = os.path.join(TR, "before_buggy_spans.json")
    after_p = os.path.join(TR, "after_fixed_spans.json")
    run("buggy", before_p, "conv_tracelens_before_buggy")
    run("fixed", after_p, "conv_tracelens_after_fixed")
    b = json.load(open(before_p)); a = json.load(open(after_p))
    bs, as_ = b["stats"], a["stats"]
    summary = {
        "mode": b["mode"],
        "model": b["model"],
        "sentry_sdk": b["sentry"]["sdk"],
        "before": {
            "trace_id": b["trace_id"], "conversation_id": b["conversation_id"],
            "wall_time_s": b["wall_time_s"], "input_tokens": bs["input_tokens"],
            "output_tokens": bs["output_tokens"], "peak_prompt_tokens": bs["peak_prompt_tokens"],
            "model_calls": bs["model_calls"], "tool_calls": bs["tool_calls"],
            "broken_tool_calls": bs["broken_tool_calls"], "cost_usd": b["estimated_cost_usd"],
            "spans": len(b["spans"]),
        },
        "after": {
            "trace_id": a["trace_id"], "conversation_id": a["conversation_id"],
            "wall_time_s": a["wall_time_s"], "input_tokens": as_["input_tokens"],
            "output_tokens": as_["output_tokens"], "peak_prompt_tokens": as_["peak_prompt_tokens"],
            "model_calls": as_["model_calls"], "tool_calls": as_["tool_calls"],
            "broken_tool_calls": as_["broken_tool_calls"], "cost_usd": a["estimated_cost_usd"],
            "spans": len(a["spans"]),
        },
        "improvement": {
            "latency_reduction_pct": pct(b["wall_time_s"], a["wall_time_s"]),
            "input_token_reduction_pct": pct(bs["input_tokens"], as_["input_tokens"]),
            "peak_prompt_reduction_pct": pct(bs["peak_prompt_tokens"], as_["peak_prompt_tokens"]),
            "cost_reduction_pct": pct(b["estimated_cost_usd"], a["estimated_cost_usd"]),
            "input_token_ratio_before_over_after": round(bs["input_tokens"] / max(1, as_["input_tokens"]), 1),
            "broken_tool_calls_before": bs["broken_tool_calls"],
            "broken_tool_calls_after": as_["broken_tool_calls"],
        },
        "price_basis": b["price_basis"],
        "answers_match": b["final_answer"] == a["final_answer"],
        "python": platform.python_version(),
    }
    with open(os.path.join(TR, "benchmark_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    demo_tr = os.path.join(ROOT, "demo", "traces")
    os.makedirs(demo_tr, exist_ok=True)
    for name in ("before_buggy_spans.json", "after_fixed_spans.json", "benchmark_summary.json"):
        with open(os.path.join(TR, name)) as src, open(os.path.join(demo_tr, name), "w") as dst:
            dst.write(src.read())
    i = summary["improvement"]
    print()
    print("Before/after benchmark (" + summary["mode"] + ", " + summary["model"] + ")")
    print(f"  latency:           {b['wall_time_s']:.2f}s -> {a['wall_time_s']:.2f}s  (-{i['latency_reduction_pct']}%)")
    print(f"  input tokens:      {bs['input_tokens']} -> {as_['input_tokens']}  (-{i['input_token_reduction_pct']}%, {i['input_token_ratio_before_over_after']}x)")
    print(f"  peak prompt:       {bs['peak_prompt_tokens']} -> {as_['peak_prompt_tokens']}  (-{i['peak_prompt_reduction_pct']}%)")
    print(f"  broken tool calls: {bs['broken_tool_calls']} -> {as_['broken_tool_calls']}")
    print(f"  est. cost:         $" + f"{b['estimated_cost_usd']:.5f} -> $" + f"{a['estimated_cost_usd']:.5f}  (-{i['cost_reduction_pct']}%)")
    print(f"  same final answer: {summary['answers_match']}")
    print("  wrote traces/benchmark_summary.json and demo/traces/*")

if __name__ == "__main__":
    main()
