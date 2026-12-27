
const state = { run: "before", view: "waterfall", data: {}, summary: null, selected: null };

const $ = (id) => document.getElementById(id);
const fmtMs = (ms) => (ms >= 1000 ? (ms / 1000).toFixed(2) + " s" : Math.round(ms) + " ms");
const fmtInt = (n) => Number(n).toLocaleString("en-US");
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

async function load() {
  const [before, after, summary] = await Promise.all([
    fetch("traces/before_buggy_spans.json").then((r) => r.json()),
    fetch("traces/after_fixed_spans.json").then((r) => r.json()),
    fetch("traces/benchmark_summary.json").then((r) => r.json()),
  ]);
  state.data.before = before;
  state.data.after = after;
  state.summary = summary;
  renderProof();
  renderCards();
  render();
}

function renderProof() {
  const s = state.summary;
  const spans = state.data.before.spans.length + state.data.after.spans.length;
  $("proof").innerHTML = [
    ["SDK", s.sentry_sdk],
    ["Captured spans", spans],
    ["Model", s.model + " (" + s.mode + ")"],
    ["Broken tool calls", s.improvement.broken_tool_calls_before + " -> " + s.improvement.broken_tool_calls_after],
    ["Same final answer", s.answers_match ? "yes" : "no"],
  ].map(([k, v]) => '<span class="pill">' + esc(k) + ': <b>' + esc(v) + "</b></span>").join("");
}

function renderCards() {
  const s = state.summary, b = s.before, a = s.after, i = s.improvement;
  const cards = [
    ["Latency", b.wall_time_s.toFixed(2) + " s", a.wall_time_s.toFixed(2) + " s", i.latency_reduction_pct],
    ["Input tokens", fmtInt(b.input_tokens), fmtInt(a.input_tokens), i.input_token_reduction_pct],
    ["Broken tool calls", b.broken_tool_calls, a.broken_tool_calls, null],
    ["Estimated cost", "$" + b.cost_usd.toFixed(5), "$" + a.cost_usd.toFixed(5), i.cost_reduction_pct],
  ];
  $("cards").innerHTML = cards.map(([label, bv, av, d]) =>
    '<div class="card"><div class="label">' + label + '</div><div class="vals"><span class="before">' + bv +
    '</span><span>-&gt;</span><span class="after">' + av + '</span></div><div class="delta">' +
    (d === null ? "errors recorded on <b>execute_tool</b> spans" : "<b>-" + d + "%</b> after the fix") +
    "</div></div>").join("");
}

function kind(span) {
  if (span.status === "error") return "error";
  if (span.op === "gen_ai.invoke_agent") return "agent";
  if (span.op === "gen_ai.chat") return "chat";
  return "tool";
}

function waterfallFor(runKey, t0, total) {
  const run = state.data[runKey];
  const spans = run.spans;
  let html = '<div class="wf-run">' + (runKey === "before" ? "Before · buggy run" : "After · fixed run") +
    " · trace " + esc(run.trace_id.slice(0, 12)) + "</div>";
  html += '<div class="axis"><span></span><span class="ticks"><span>0</span><span>' + fmtMs(total / 2) + "</span><span>" + fmtMs(total) + "</span></span><span></span></div>";
  for (const s of spans) {
    const start = (s.start_timestamp - t0) * 1000;
    const left = (start / total) * 100;
    const width = Math.max(0.4, (s.duration_ms / total) * 100);
    const a = s.attributes;
    const extra = s.op === "gen_ai.chat" ? " · " + fmtInt(a["gen_ai.usage.input_tokens"]) + " in" :
      s.op === "gen_ai.execute_tool" && a["http.response.status_code"] ? " · HTTP " + a["http.response.status_code"] : "";
    html += '<div class="row' + (state.selected === s.span_id ? " sel" : "") + '" data-span="' + s.span_id + '" data-run="' + runKey + '">' +
      '<div class="name' + (s.is_segment ? "" : " child") + '">' + esc(s.name) + '<span class="op">' + esc(s.op || "") + esc(extra) + "</span></div>" +
      '<div class="track"><div class="bar ' + kind(s) + '" style="left:' + left.toFixed(2) + "%;width:" + width.toFixed(2) + '%"></div></div>' +
      '<div class="dur">' + fmtMs(s.duration_ms) + "</div></div>";
  }
  return html;
}

function renderWaterfall() {
  const keys = state.run === "compare" ? ["before", "after"] : [state.run];
  let html = "";
  for (const k of keys) {
    const spans = state.data[k].spans;
    const t0 = Math.min(...spans.map((s) => s.start_timestamp));
    const total = (Math.max(...spans.map((s) => s.end_timestamp)) - t0) * 1000;
    html += waterfallFor(k, t0, total);
  }
  $("waterfall").innerHTML = html;
  $("wf-title").textContent = state.run === "compare" ? "Waterfall · before and after" :
    "Waterfall · " + (state.run === "before" ? "before (buggy run)" : "after (fixed run)");
  document.querySelectorAll(".row").forEach((row) => row.addEventListener("click", () => {
    state.selected = row.dataset.span;
    inspect(row.dataset.run, row.dataset.span);
    document.querySelectorAll(".row").forEach((r) => r.classList.toggle("sel", r.dataset.span === state.selected));
  }));
  if (!state.selected) {
    const first = state.data[keys[0]].spans.find((s) => s.status === "error") || state.data[keys[0]].spans[0];
    state.selected = first.span_id;
    inspect(keys[0], first.span_id);
    document.querySelectorAll(".row").forEach((r) => r.classList.toggle("sel", r.dataset.span === state.selected));
  }
}

function inspect(runKey, spanId) {
  const s = state.data[runKey].spans.find((x) => x.span_id === spanId);
  if (!s) return;
  const a = s.attributes;
  const keys = Object.keys(a).filter((k) => !k.startsWith("sentry.sdk") && k !== "process.runtime.name" && k !== "process.runtime.version").sort();
  let html = "<h2>Span inspector</h2><p><b>" + esc(s.name) + '</b> <span class="badge ' + (s.status === "error" ? "error" : "ok") + '">' + esc(s.status) + "</span></p><dl>";
  html += "<dt>op</dt><dd>" + esc(s.op) + "</dd><dt>duration</dt><dd>" + fmtMs(s.duration_ms) + "</dd><dt>span_id</dt><dd>" + esc(s.span_id) + "</dd>";
  for (const k of keys) {
    if (k === "sentry.op") continue;
    let v = a[k];
    const long = typeof v === "string" && v.length > 90;
    if (long && (v.startsWith("[") || v.startsWith("{"))) {
      try { v = JSON.stringify(JSON.parse(v), null, 1); } catch (e) { /* keep raw */ }
    }
    html += "<dt>" + esc(k) + "</dt><dd>" + (long ? "<pre>" + esc(String(v).slice(0, 3000)) + (String(v).length > 3000 ? "\n... truncated in viewer" : "") + "</pre>" : esc(v)) + "</dd>";
  }
  $("inspector").innerHTML = html + "</dl>";
}

function renderConversation() {
  const key = state.run === "compare" ? "before" : state.run;
  const run = state.data[key];
  $("conv-title").textContent = "Conversation replay · " + (key === "before" ? "before (buggy run)" : "after (fixed run)");
  $("conv-id").textContent = "gen_ai.conversation.id = " + run.conversation_id;
  $("conversation").innerHTML = run.conversation.map((m) => {
    let body = m.content || "";
    let bad = false;
    let meta = "";
    if (m.tool_calls) {
      body = m.tool_calls.map((tc) => "tool_call -> " + tc.function.name + "(" + tc.function.arguments + ")").join("\n");
    }
    if (m.role === "tool") {
      bad = /429 Too Many Requests/.test(body) || /"error"/.test(body);
      meta = (m.name || "tool") + " · " + fmtInt(body.length) + " chars" + (bad ? " · error payload" : "");
    }
    return '<div class="msg ' + m.role + (bad ? " bad" : "") + '"><div class="who">' + esc(m.role) + (m.name ? " · " + esc(m.name) : "") +
      "</div><pre>" + esc(body.length > 2500 ? body.slice(0, 2500) + "\n... (" + fmtInt(body.length) + " chars total)" : body) + "</pre>" +
      (meta ? '<div class="meta">' + esc(meta) + "</div>" : "") + "</div>";
  }).join("");
}

function renderTokens() {
  const groups = ["before", "after"].map((k) => {
    const chats = state.data[k].spans.filter((s) => s.op === "gen_ai.chat");
    return { k, vals: chats.map((c) => c.attributes["gen_ai.usage.input_tokens"]) };
  });
  const max = Math.max(...groups.flatMap((g) => g.vals));
  $("tokenchart").innerHTML = groups.map((g) =>
    '<div class="tc-group"><h3>' + (g.k === "before" ? "Before · buggy run" : "After · fixed run") + "</h3>" +
    g.vals.map((v, idx) => '<div class="tc-row"><span>chat ' + (idx + 1) + '</span><div><div class="tc-bar" style="width:' +
      Math.max(0.5, (v / max) * 100).toFixed(2) + "%;background:" + (g.k === "before" ? "var(--red)" : "var(--green)") + '"></div></div><span>' +
      fmtInt(v) + "</span></div>").join("") + "</div>").join("");
}

function render() {
  document.querySelectorAll(".view").forEach((v) => v.classList.add("hidden"));
  $("view-" + state.view).classList.remove("hidden");
  if (state.view === "waterfall") renderWaterfall();
  if (state.view === "conversation") renderConversation();
  if (state.view === "tokens") renderTokens();
}

function setRun(run) {
  state.run = run;
  state.selected = null;
  [["before", "btn-before"], ["after", "btn-after"], ["compare", "btn-compare"]].forEach(([k, id]) => {
    $(id).classList.toggle("active", k === run);
    $(id).setAttribute("aria-selected", k === run ? "true" : "false");
  });
  render();
}

$("btn-before").addEventListener("click", () => setRun("before"));
$("btn-after").addEventListener("click", () => setRun("after"));
$("btn-compare").addEventListener("click", () => setRun("compare"));
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
  state.view = t.dataset.view;
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
  render();
}));

load().catch((e) => { document.body.insertAdjacentHTML("beforeend", "<p>Failed to load traces: " + esc(e) + "</p>"); });
