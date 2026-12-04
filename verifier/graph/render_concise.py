"""Concise renders of the run graph for Jev (exploratory, after phase 6). Variants fixed before any answer:

B   AgentRewardBench-style: task, checklist, claim, final state, edges, commit edges, flags; no other pages.
C1  lossless concise:
      - page-centric (incident) layout: each page once, with its visits and the contents seen on it
      - content as differences: a line already shown anywhere above is not repeated; a revisited page
        also lists what was removed since its previous content (diff history / WMA style)
      - identical consecutive actions or 2-3 step cycles merged into one entry with a count
        (WebGraphEval-style canonical merge; commit edges are never merged)
C2  C1 + question-conditioned view: only states the relevance scorer rates >= 3 of 5 against the
    checklist (WebJudge threshold), plus the final state, commit endpoints and compared visits, keep
    their content; other states keep a one-line title. Every edge line stays, so the path between
    the kept states stays visible.
Same never-cut set and budget rule as render.render: over budget, mask state contents largest first
(unreferenced first); only then cut the final page, visibly.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

from verifier.changes import describe, difference
from verifier.graph.render import _ids, flagged_lines
from verifier.records import clip, short_url

MAX_REMOVED = 30
MAX_CYCLE = 3
KEEP_SCORE = 3


def _head(graph: dict, items: list[str] | None, title: str) -> list[str]:
    head = [f"TASK: {graph['goal'].strip()}"]
    if items:
        head.append(f"{title}:\n" + "\n".join(f"R{i}. {r}" for i, r in enumerate(items, 1)))
    answer = graph.get("answer")
    head.append(f"AGENT'S CLAIM (final answer, not verified): {answer[:2000] if answer else '(none given)'}")
    return head


def _where(e: dict, states: list[dict], page: dict, content: dict) -> str:
    src = states[e["src"]]
    where = f"{page[src['l1']]}/{content[src['l0']]}"
    if e["dst"] is not None:
        dst = states[e["dst"]]
        where += f" -> {page[dst['l1']]}/{content[dst['l0']]}"
    return where


def _edge_body(e: dict, states: list[dict], page: dict, content: dict) -> str:
    target = f"  ({e['target'][0]} '{e['target'][1]}')" if e["target"] else ""
    error = f"  ERROR: {' '.join(e['error'].split())[:160]}" if e["error"] else ""
    kind = f"commit C{e['change'] + 1}" if e["kind"] == "commit" else e["kind"]
    return f"[{kind}] {e['raw'][:200]}{target} | {_where(e, states, page, content)}{error}"


def _signature(e: dict, states: list[dict]) -> tuple | None:
    if e["kind"] == "commit":
        return None
    dst = states[e["dst"]]["l0"] if e["dst"] is not None else None
    return (e["kind"], e["raw"], tuple(e["target"] or ()), states[e["src"]]["l0"], dst, (e["error"] or "")[:160])


def merged_edges(edges: list[dict], states: list[dict], page: dict, content: dict) -> tuple[list[str], int]:
    """Edge lines with repeated identical actions/cycles merged. Returns (lines, edges covered)."""
    sig = [_signature(e, states) for e in edges]
    out, i, covered = [], 0, 0
    while i < len(edges):
        best_k, best_reps = 1, 1
        for k in range(1, MAX_CYCLE + 1):
            block = sig[i:i + k]
            if len(block) < k or any(s is None for s in block):
                break
            reps = 1
            while sig[i + reps * k:i + (reps + 1) * k] == block:
                reps += 1
            if reps >= 2 and k * reps > best_k * best_reps:
                best_k, best_reps = k, reps
        if best_reps == 1:
            out.append(f"{edges[i]['step']}. {_edge_body(edges[i], states, page, content)}")
            i += 1
            covered += 1
            continue
        n = best_k * best_reps
        first, last = edges[i]["step"], edges[i + n - 1]["step"]
        if best_k == 1:
            out.append(f"{first}-{last} (x{best_reps}, identical each time). {_edge_body(edges[i], states, page, content)}")
        else:
            out.append(f"{first}-{last}: the same {best_k}-step cycle x{best_reps} (identical each time):")
            out += [f"   {edges[i + j]['step']}. {_edge_body(edges[i + j], states, page, content)}" for j in range(best_k)]
        i += n
        covered += n
    return out, covered


def _title(s: dict) -> str:
    heading = next((x[len("[heading] "):] for x in s["lines"] if x.startswith("[heading] ")), None)
    return (heading or (s["lines"][0] if s["lines"] else ""))[:120]


def _clip_final(text: str, final_block: str, final: dict, budget: int) -> str:
    over = len(text) - budget
    page_text = "\n".join(final["lines"])
    cut = clip(page_text, max(2000, len(page_text) - over - 200))
    return text.replace(final_block, final_block.split("\n", 1)[0] + "\n[FINAL PAGE TOO LONG: CUT]\n" + cut, 1)


def _pointed(graph: dict, across: list[dict]) -> set[str]:
    states, final = graph["states"], graph["states"][-1]
    pointed = {final["l0"]}
    for e in graph["edges"]:
        if e["kind"] == "commit":
            pointed.add(states[e["src"]]["l0"])
            if e["dst"] is not None:
                pointed.add(states[e["dst"]]["l0"])
    for x in across:
        pointed.update({states[x["first"]]["l0"], states[x["last"]]["l0"]})
    return pointed


def render_b(graph: dict[str, Any], across: list[dict], facts: list[dict], loops: dict[str, list],
             budget_chars: int | None, items: list[str] | None, title: str) -> dict[str, Any]:
    from verifier.graph.render import _edge_line
    states = graph["states"]
    page, content = _ids(states, "l1", "P"), _ids(states, "l0", "S")
    final = states[-1]
    head = _head(graph, items, title)
    final_block = (f"## FINAL STATE {page[final['l1']]}/{content[final['l0']]} {short_url(final['url'])}\n"
                   + "\n".join(final["lines"]))
    edge_lines = [_edge_line(e, states, page, content) for e in graph["edges"]]
    commit_blocks = [describe(c, n, short_url) for n, c in enumerate(graph["changes"], 1)]
    flags = flagged_lines(across, facts, loops, page, content, states)
    text = "\n\n".join(["\n".join(head), final_block,
                        "## EDGES (step. [kind] action | page/content before -> after)\n" + "\n".join(edge_lines),
                        "## COMMIT EDGES IN FULL (C1, C2, ...)\n" + ("\n".join(commit_blocks) or "(none)"),
                        "## FLAGGED (V = page changed between visits)\n" + ("\n".join(flags) or "(none)")])
    must_keep = head + [final_block] + edge_lines + commit_blocks + flags
    final_cut = budget_chars is not None and len(text) > budget_chars
    if final_cut:
        text = _clip_final(text, final_block, final, budget_chars)
        must_keep.remove(final_block)
    return {"text": text, "chars": len(text), "masked": 0, "final_cut": final_cut,
            "overflow": budget_chars is not None and len(text) > budget_chars,
            "must_keep": len(must_keep), "survived": sum(x in text for x in must_keep)}


def render_c(graph: dict[str, Any], across: list[dict], facts: list[dict], loops: dict[str, list],
             budget_chars: int | None, items: list[str] | None, title: str,
             relevance: dict[str, int] | None = None) -> dict[str, Any]:
    """C1 when relevance is None; C2 when relevance maps state contents (l0) to a 1-5 score."""
    states, edges = graph["states"], graph["edges"]
    page, content = _ids(states, "l1", "P"), _ids(states, "l0", "S")
    final = states[-1]
    head = _head(graph, items, title)
    final_block = (f"## FINAL STATE {page[final['l1']]}/{content[final['l0']]} {short_url(final['url'])}\n"
                   + "\n".join(final["lines"]))
    edge_lines, covered = merged_edges(edges, states, page, content)
    assert covered == len(edges)
    commit_blocks = [describe(c, n, short_url) for n, c in enumerate(graph["changes"], 1)]
    flags = flagged_lines(across, facts, loops, page, content, states)
    pointed = _pointed(graph, across)

    # Pages in order of first visit; for each, its visits (state ranges) and its distinct contents.
    order: list[str] = []
    visits: dict[str, list[list[int]]] = {}
    contents: dict[str, list[dict]] = {}
    for s in states:
        if s["l1"] not in visits:
            order.append(s["l1"])
            visits[s["l1"]], contents[s["l1"]] = [], []
        v = visits[s["l1"]]
        if v and v[-1][1] == s["i"] - 1 and states[s["i"] - 1]["l1"] == s["l1"]:
            v[-1][1] = s["i"]
        else:
            v.append([s["i"], s["i"]])
        if all(c["l0"] != s["l0"] for c in contents[s["l1"]]):
            contents[s["l1"]].append(s)
    hidden_by_relevance = set()
    if relevance is not None:
        hidden_by_relevance = {s["l0"] for s in states if s["l0"] not in pointed and relevance.get(s["l0"], 0) < KEEP_SCORE}
    maskable = {s["l0"] for s in states if s["l0"] != final["l0"]}

    def pages_text(masked: set[str]) -> tuple[str, dict[str, int]]:
        shown = Counter(final["lines"])  # final state is printed above in full
        sizes: dict[str, int] = {}
        blocks = []
        for p in order:
            span = ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in visits[p])
            blocks.append(f"--- {page[p]} {short_url(contents[p][0]['url'])} (states {span})")
            prev = None
            for s in contents[p]:
                tag = f"  {content[s['l0']]} (first at state {s['i']})"
                if s["l0"] == final["l0"]:
                    blocks.append(tag + ": final state, shown in full above")
                elif s["l0"] in masked:
                    why = "not relevant to the checklist" if s["l0"] in hidden_by_relevance else "masked for length"
                    blocks.append(tag + f": '{_title(s)}' (content not shown: {why})")
                else:
                    new, here = [], Counter()
                    for line in s["lines"]:
                        here[line] += 1
                        if here[line] > shown[line]:
                            new.append(line)
                    for line, c in here.items():
                        shown[line] = max(shown[line], c)
                    rows = [tag + f": {len(new)} new lines, {len(s['lines']) - len(new)} already shown above"]
                    rows += new
                    if prev is not None:
                        removed = difference(s["lines"], prev["lines"])
                        if removed:
                            more = f" (+{len(removed) - MAX_REMOVED} more)" if len(removed) > MAX_REMOVED else ""
                            rows.append(f"  removed since {content[prev['l0']]}: " + " / ".join(removed[:MAX_REMOVED]) + more)
                    block = "\n".join(rows)
                    sizes[s["l0"]] = len(block)
                    blocks.append(block)
                prev = s
        return "\n".join(blocks), sizes

    def assemble(masked: set[str]) -> tuple[str, dict[str, int]]:
        body, sizes = pages_text(masked)
        parts = ["\n".join(head), final_block,
                 "## EDGES (step. [kind] action | page/content before -> after; repeats merged with a count)\n"
                 + "\n".join(edge_lines),
                 "## COMMIT EDGES IN FULL (C1, C2, ...)\n" + ("\n".join(commit_blocks) or "(none)"),
                 "## FLAGGED (V = page changed between visits)\n" + ("\n".join(flags) or "(none)"),
                 "## PAGES (each page once; a content lists only lines not already shown above)\n" + body]
        return "\n\n".join(parts), sizes

    masked = set(hidden_by_relevance)
    text, sizes = assemble(masked)
    if budget_chars is not None and len(text) > budget_chars:
        for k in sorted(sizes, key=lambda k: (k in pointed, -sizes[k])):
            masked.add(k)
            text, _ = assemble(masked)
            if len(text) <= budget_chars:
                break
    must_keep = head + [final_block] + edge_lines + commit_blocks + flags
    final_cut = budget_chars is not None and len(text) > budget_chars
    if final_cut:
        text = _clip_final(text, final_block, final, budget_chars)
        must_keep.remove(final_block)
    return {"text": text, "chars": len(text), "masked": len(masked - hidden_by_relevance),
            "hidden": len(hidden_by_relevance), "contents": len(maskable), "final_cut": final_cut,
            "overflow": budget_chars is not None and len(text) > budget_chars,
            "must_keep": len(must_keep), "survived": sum(x in text for x in must_keep)}
