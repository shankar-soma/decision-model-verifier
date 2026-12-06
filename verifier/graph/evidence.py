"""Layer 2 evidence that needs no model: changes across visits (design choice 4).

A visit is a maximal stretch of consecutive states on the same L1 page. For every
L1 page the agent left and came back to, the end of its first visit is compared
with the end of its last visit (end, so values the agent typed during the visit
itself are not counted as changes). Run-wide facts (cart count, alerts) are tracked
over every state. Facts only; whether a change matters is a question for Jev.
"""
from __future__ import annotations

from typing import Any

from verifier.changes import difference
from verifier.graph.build import TIMESTAMP


def visits(states: list[dict], level: str = "l1") -> list[tuple[str, int, int]]:
    """(page id, first state index, last state index) per visit, in order."""
    out: list[list] = []
    for s in states:
        if out and out[-1][0] == s[level]:
            out[-1][2] = s["i"]
        else:
            out.append([s[level], s["i"], s["i"]])
    return [tuple(v) for v in out]


def _content(lines: list[str]) -> list[str]:
    return [x for x in lines if not TIMESTAMP.search(x)]


def across_visits(graph: dict[str, Any], level: str = "l1") -> list[dict[str, Any]]:
    states = graph["states"]
    by_page: dict[str, list[tuple[int, int]]] = {}
    for page, first, last in visits(states, level):
        by_page.setdefault(page, []).append((first, last))
    found = []
    for page, spans in by_page.items():
        if len(spans) < 2:
            continue
        a, b = states[spans[0][1]], states[spans[-1][1]]
        if a["l0"] == b["l0"]:
            continue
        appeared = difference(_content(a["lines"]), _content(b["lines"]))
        gone = difference(_content(b["lines"]), _content(a["lines"]))
        if appeared or gone:
            found.append({"kind": "page", "page": page, "url": b["url"], "first": a["i"], "last": b["i"],
                          "visits": len(spans), "appeared": appeared[:8], "gone": gone[:8],
                          "n_appeared": len(appeared), "n_gone": len(gone)})
    return found


def run_facts(graph: dict[str, Any]) -> list[dict[str, Any]]:
    """Cart count changes and new alerts anywhere in the run, with the state where they appear."""
    out, cart = [], None
    for s in graph["states"]:
        value = s["entities"]["cart"]
        if value is not None:
            if cart is not None and value != cart:
                out.append({"kind": "cart", "at": s["i"], "before": cart, "after": value})
            cart = value
    seen: set[str] = set()
    for s in graph["states"]:
        for alert in s["entities"]["alerts"]:
            if alert not in seen:
                seen.add(alert)
                out.append({"kind": "alert", "at": s["i"], "text": alert[:200], "error": s["entities"]["error"]})
    return out
