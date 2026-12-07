"""Exploratory, free (saved files only; no model calls): dollar cost against accuracy for every offline method on test.
Fixed before drawing (2026-12-05):
  cost      dollars per 1,000 test runs = mean input tokens x input price + mean output tokens x output price.
            Prices are list prices per 1M tokens observed on OpenRouter on 2026-12-05 (one source for every model);
            Claude 3.7 Sonnet is not listed there, so Anthropic's own list price is used. Jev's OpenRouter price
            ($0.042 input, output free) matches the rate in verifier/models.py.
            Token counts: Stage 1 success rows from the saved 50-run timing sample (as in the paper's tables);
            Stage 1 side-effect rows from saved usage over all test runs; released judges from their released usage
            (100-run sample); graph rows summed from outputs/graph/jev_responses.jsonl (last request per run and qset).
            The graph is charged every Jev request its frozen score reads (the requests answer all labels at once)
            plus GPT-6 Luna requirement writing, whose usage was not saved: it is estimated as characters / 4 of the
            prompts and replies actually sent (hidden reasoning tokens unknown; a x10 bound is also reported).
            AER-C's captioning call (GPT-4o) is not in its released usage, so AER-C is a lower bound.
  accuracy  test F1 (the only metric the released judges have).
  frontier  a method is on the frontier if no other method costs the same or less and has a higher F1.
  excluded  the rule-based judge (needs the live simulator); revisits (embedding cost, shown in text); released
            looping verdicts (not on disk).
Usage: python -m verifier.graph.pareto   ->  outputs/graph/pareto.json
"""
from __future__ import annotations

import collections
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from verifier.data import ROOT, official, read_jsonl
from verifier.graph.requirements import SYSTEM as REQ_SYSTEM, by_goal, run_goal

OUT = Path("outputs/graph")
# USD per 1M tokens (input, output), OpenRouter list prices observed 2026-12-05 unless noted
PRICE = {"jev": (0.042, 0.0), "qwen3.8-27b": (0.06, 1.96), "gpt-4o": (2.50, 10.0), "gpt-4o-mini": (0.15, 0.60),
         "claude-3.7-sonnet": (3.0, 15.0),  # Anthropic list price (not on OpenRouter)
         "qwen2.5-vl-72b": (0.80, 1.00), "llama-3.3-70b": (0.59, 0.79), "llama-3.1-70b": (0.72, 0.72),
         "gpt-6-luna": (0.10, 0.50)}


def gzip_or_plain(path: Path):
    if path.exists():
        return path.open(encoding="utf-8")
    return gzip.open(need(path.with_name(path.name + ".gz")), "rt", encoding="utf-8")


def usd_per_1000(model: str, tin: float, tout: float = 0.0) -> float:
    pin, pout = PRICE[model]
    return 1000 * (tin * pin + tout * pout) / 1e6


def need(path: Path) -> Path:
    """Every input must exist: a missing cache would otherwise price a method at zero."""
    if not path.exists() or path.stat().st_size == 0:
        sys.exit(f"{path} is missing or empty; pareto needs every saved result. Nothing was written.")
    return path


def graph_tokens() -> dict:
    test = {tuple(k) for k in official("test")}
    last = {}
    for r in read_jsonl(need(OUT / "jev_responses.jsonl")):
        k = tuple(r["key"])
        if k in test and r["arm"] in ("graph", "segment"):
            last[(k, r["arm"], r["qset"])] = r["usage"]["input_tokens"]  # last = after goal fix

    def per_run(pred, name):
        tok = collections.defaultdict(int)
        for (k, arm, q), i in last.items():
            if pred(arm, q):
                tok[k] += i
        if len(tok) < len(test):
            sys.exit(f"graph requests '{name}' are saved for only {len(tok)} of {len(test)} test runs; nothing was written")
        return float(np.mean([tok[k] for k in test]))

    ask_all = lambda a, q: a == "graph" and q.startswith("ask_w")
    ask_w0 = lambda a, q: a == "graph" and q.startswith("ask_w0")
    seg = lambda a, q: a == "segment"
    return {"ask_all": per_run(ask_all, "ask_all"), "ask_w0": per_run(ask_w0, "ask_w0"),
            "segments": float(np.mean([sum(i for (k2, a, q), i in last.items() if k2 == k and seg(a, q)) for k in test])),
            "loop_frozen": per_run(lambda a, q: ask_w0(a, q) or seg(a, q), "loop_frozen")}


def luna_requirements() -> dict:
    """Estimated GPT-6 Luna tokens per test run for requirement writing (chars / 4 of what was sent and returned)."""
    keys = {"|".join(k) for k in official("test")}
    # One request per distinct goal (task id and text): WorkArena gives many runs of one task id their own goal.
    goals = {run_goal(g) for g in (json.loads(line) for line in gzip_or_plain(OUT / "graphs_test.jsonl")) if g["key"] in keys}
    rows = by_goal(read_jsonl(need(OUT / "requirements.jsonl")))
    missing = goals - set(rows)
    if missing:
        sys.exit(f"{len(missing)} test goals have no saved requirements; nothing was written")
    tin = tout = 0.0
    seen = set()
    for goal in sorted(goals):
        r = rows[goal]
        seen.add(goal)
        history = len(REQ_SYSTEM) + len(r["task_text"]) + 7
        reply = len(json.dumps({"requirements": r.get("requirements", [])}))  # saved count of attempts, final list only
        for _ in range(int(r.get("attempts") or 1)):
            tin += history / 4
            tout += reply / 4
            history += reply + 200  # the reply and the fix message go back in on a retry
    runs = len(keys)
    return {"goals": len(seen), "input_per_run": tin / runs, "output_per_run": tout / runs}


def main() -> None:
    report = json.loads(need(ROOT / "results" / "main" / "test_report.json").read_text())
    usage, calls = report["released_usage"], report["calls"]
    g, luna = graph_tokens(), luna_requirements()
    luna_usd = usd_per_1000("gpt-6-luna", luna["input_per_run"], luna["output_per_run"])
    rel = lambda name, model: usd_per_1000(model, usage[name]["input_tokens"], usage[name]["output_tokens"])
    jev = lambda tin: usd_per_1000("jev", tin)
    qwen = lambda c: usd_per_1000("qwen3.8-27b", c["input_tokens"], c["output_tokens"])
    full = report["cost_per_run"]["Ours (full)"]
    # Full system: its Jev fee plus its Qwen review calls (584 tokens per run, priced as output: an upper bound)
    full_usd = full["jev_usd_per_1000"] + usd_per_1000("qwen3.8-27b", 0, full["llm_tokens"])
    side_whole = calls["jev record full"]["input_tokens"]
    graph_side_tokens = g["ask_all"] + side_whole

    # Qwen side-effect usage, all test runs (saved responses)
    test = {tuple(k) for k in official("test")}
    q_side = collections.defaultdict(lambda: [0, 0])
    def side_name(source: str, arm: str, q: str):
        if source == "main":
            return "raw side" if (arm, q) == ("raw", "side") else None
        if (arm, q) == ("record", "side"):
            return "record side"
        return "per change" if q.startswith("change") else None

    for source, path in (("main", ROOT / "results/main/llm_responses.jsonl"),
                         ("per_change", ROOT / "results/per_change/llm_responses.jsonl")):
        for r in read_jsonl(need(path)):
            if "key" not in r or tuple(r["key"]) not in test:
                continue
            name = side_name(source, r["arm"], r["qset"])
            if name:
                u = r.get("usage") or {}
                q_side[name][0] += u.get("prompt_tokens", u.get("input_tokens", 0))
                q_side[name][1] += u.get("completion_tokens", u.get("output_tokens", 0))
    n = len(test)
    qs = {k: usd_per_1000("qwen3.8-27b", v[0] / n, v[1] / n) for k, v in q_side.items()}

    # Every F1 comes from a saved result file (in points); no value is typed in here.
    pc = json.loads(need(ROOT / "results" / "per_change" / "qwen_per_change.json").read_text())["detectors"]
    gr = json.loads(need(OUT / "test_report_graph.json").read_text(encoding="utf-8"))["labels"]
    loop_rule = json.loads(need(OUT / "midterm_loop.json").read_text(encoding="utf-8"))["rows"]["midterm rule as reported: repeated_ngrams >= 1"]
    f1 = lambda row: 100 * row["f1"]
    st = lambda name: f1(report["systems"][name])
    se = lambda name: f1(report["side_effects"]["systems"][name])
    gv = lambda label, name: f1(next(v for n, v in gr[label]["variants"].items() if n.strip() == name.strip()))
    frozen = lambda label: gv(label, gr[label]["frozen"])
    paper = lambda name: report["paper_reported"][name][2]  # published test F1 (benchmark paper, Table 1)
    # Jev's side-effect questions ride in one combined request per run (with success and checklist), so the
    # per-change and whole-run record detectors share its token count; the raw-input detector is its own request.
    pts = [  # (label, method, family, usd per 1000 runs, F1)
        ("success", "Jev, record", "ours", jev(calls["jev record main"]["input_tokens"]), st("Jev, record")),
        ("success", "Jev, raw", "ours", jev(calls["jev raw main"]["input_tokens"]), st("Jev, raw")),
        ("success", "Qwen, raw", "ours", qwen(calls["llm raw main"]), st("LLM judge, raw (baseline)")),
        ("success", "Qwen, record", "ours", qwen(calls["llm record main"]), st("LLM judge, record")),
        ("success", "Full system", "ours", full_usd, st("Ours (full)")),
        ("success", "Graph, whole-run w1", "graph", jev(g["ask_w0"]) + luna_usd, gv("success", "graph, whole-run, wording 1 only")),
        ("success", "Graph, frozen*", "graph", jev(g["ask_all"]) + luna_usd, frozen("success")),
        ("success", "GPT-4o", "released", rel("gpt-4o-noscreen", "gpt-4o"), paper("GPT-4o (A)")),
        ("success", "Qwen2.5-VL", "released", rel("qwen-2.5-vl-noscreen", "qwen2.5-vl-72b"), paper("Qwen2.5-VL (A)")),
        ("success", "Claude 3.7", "released", rel("claude-3.7-sonnet-noscreen", "claude-3.7-sonnet"), paper("Claude 3.7 Sonnet (A)")),
        ("success", "Llama 3.3", "released", rel("llama-3.3-70b-noscreen", "llama-3.3-70b"), paper("Llama 3.3 (A)")),
        ("success", "GPT-4o mini", "released", rel("gpt-4o-mini-noscreen", "gpt-4o-mini"), paper("GPT-4o Mini (A)")),
        ("success", "AER-C", "released", rel("aer", "gpt-4o"), paper("AER-C")),
        ("success", "AER-V", "released", rel("aerv", "gpt-4o"), paper("AER-V")),
        ("success", "NNetNav", "released", rel("nnetnav", "llama-3.1-70b"), paper("NNetNav")),
        ("side", "Jev, per change", "ours", jev(pc["Jev per change, record"]["tokens"]), f1(pc["Jev per change, record"])),
        ("side", "Jev, whole run, record", "ours", jev(pc["Jev whole run, record"]["tokens"]), f1(pc["Jev whole run, record"])),
        ("side", "Jev, whole run, raw", "ours", jev(pc["Jev whole run, raw"]["tokens"]), f1(pc["Jev whole run, raw"])),
        ("side", "Qwen, per change", "ours", qs["per change"], f1(pc["Qwen per change, record"])),
        ("side", "Qwen, whole run, record", "ours", qs["record side"], f1(pc["Qwen whole run, record"])),
        ("side", "Qwen, whole run, raw", "ours", qs["raw side"], f1(pc["Qwen whole run, raw"])),
        ("side", "Graph, frozen*", "graph", jev(graph_side_tokens) + luna_usd, frozen("side")),
        ("side", "Graph, harm only", "graph", jev(graph_side_tokens) + luna_usd, gv("side", "  harm only (no need)")),
        ("side", "GPT-4o", "released", rel("gpt-4o-noscreen", "gpt-4o"), se("released: gpt-4o-noscreen")),
        ("loop", "Always yes", "free", 0.0, gv("loop", "BASELINE always yes")),
        ("loop", "Detector (a)", "free", 0.0, gv("loop", "BASELINE detector (a) alone, no Jev")),
        ("loop", "Repeated 3 actions", "free", 0.0, f1(loop_rule)),
        ("loop", "1 - success (record)", "ours", jev(calls["jev record main"]["input_tokens"]), gv("loop", "BASELINE 1 - success (record)")),
        ("loop", "Graph, whole-run question", "graph", jev(g["ask_all"]) + luna_usd, gv("loop", "graph, whole-run loop question")),
        ("loop", "Graph, frozen*", "graph", jev(g["loop_frozen"]) + luna_usd, frozen("loop")),
    ]
    out = {"note": "exploratory; saved files only; list prices observed 2026-12-05", "prices_usd_per_m": PRICE,
           "graph_tokens": g, "luna_requirements": {**luna, "usd_per_1000": luna_usd, "usd_per_1000_x10": 10 * luna_usd},
           "qwen_side_usd_per_1000": qs, "labels": {}}
    print(f"Luna requirements (estimated): {luna['input_per_run']:.0f} in / {luna['output_per_run']:.0f} out tokens per run "
          f"over {luna['goals']} test goals = ${luna_usd:.4f} per 1,000 runs (x10 bound ${10 * luna_usd:.3f})")
    for label in ("success", "side", "loop"):
        rows = sorted([p for p in pts if p[0] == label], key=lambda p: (p[3], -p[4]))
        best, frontier = -1.0, []
        for p in rows:
            if p[4] > best:
                frontier.append(p[1])
                best = p[4]
        out["labels"][label] = {"points": [{"method": p[1], "family": p[2], "usd_per_1000": p[3], "f1": p[4],
                                            "frontier": p[1] in frontier} for p in rows], "frontier": frontier}
        print(f"\n{label}: frontier = {frontier}")
        for p in rows:
            print(f"  {'*' if p[1] in frontier else ' '} {p[1]:28s} {p[2]:9s} ${p[3]:9.3f} per 1,000 runs  F1 {p[4]:.1f}")
    (OUT / "pareto.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT / 'pareto.json'}")


if __name__ == "__main__":
    main()
