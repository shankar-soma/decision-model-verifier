"""Loop candidate detectors (design choice 8, stage 1). They aim to catch everything;
Jev later confirms or rejects each candidate segment, so false alarms are acceptable.

(a) no-progress repeat (DeLoop): the same action from the same content state again,
    ending in content already seen.
(b) cycle with no new states: returning to a page (at a chosen level) when every
    state in between had already been seen before.
(c) near-duplicate actions (TRACER), lexical half: similar but not identical actions
    of the same type within a short window that end on the same page. The semantic
    half (OpenAI embeddings) is added in phase 4.
A segment is (first step, last step), inclusive.
"""
from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any

from verifier.trajectory import RESPONSE_ACTIONS

WINDOW = 5
LEXICAL_MIN = 0.8


def _signature(edge: dict) -> str:
    return edge["raw"]


def _merge(segments: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for a, b in sorted(segments):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(s) for s in out]


def _acting(graph: dict) -> list[dict]:
    return [e for e in graph["edges"] if e["dst"] is not None and e["type"] not in RESPONSE_ACTIONS]


def no_progress_repeats(graph: dict[str, Any]) -> list[tuple[int, int]]:
    states, seen_l0, first_at, found = graph["states"], set(), {}, []
    for e in _acting(graph):
        seen_l0.add(states[e["src"]]["l0"])
        key = (states[e["src"]]["l0"], _signature(e))
        if key in first_at and states[e["dst"]]["l0"] in seen_l0:
            found.append((first_at[key], e["step"]))
        first_at.setdefault(key, e["step"])
    return _merge(found)


def stale_cycles(graph: dict[str, Any], level: str = "l1") -> list[tuple[int, int]]:
    ids = [s[level] for s in graph["states"]]
    first: dict[str, int] = {}
    last: dict[str, int] = {}
    found = []
    for t, page in enumerate(ids):
        if page in last and t - last[page] >= 2:
            j = last[page]
            if all(first[ids[k]] < k for k in range(j + 1, t)):
                found.append((j, t - 1))  # state j..t is steps j..t-1
        first.setdefault(page, t)
        last[page] = t
    return _merge(found)


def near_duplicates(graph: dict[str, Any], window: int = WINDOW, threshold: float = LEXICAL_MIN) -> list[tuple[int, int]]:
    edges, states, found = _acting(graph), graph["states"], []
    for i, a in enumerate(edges):
        for b in edges[i + 1:i + 1 + window]:
            if a["type"] != b["type"] or a["raw"] == b["raw"]:
                continue
            if states[a["dst"]]["l1"] != states[b["dst"]]["l1"]:
                continue
            if SequenceMatcher(None, a["raw"], b["raw"]).ratio() >= threshold:
                found.append((a["step"], b["step"]))
    return _merge(found)


def candidates(graph: dict[str, Any], cycle_level: str = "l1") -> dict[str, list[tuple[int, int]]]:
    out = {"a": no_progress_repeats(graph), "b": stale_cycles(graph, cycle_level), "c": near_duplicates(graph)}
    out["any"] = _merge(out["a"] + out["b"] + out["c"])
    return out


# (c) full version, phase 4: semantic (embedding cosine) x lexical similarity, threshold fixed
# before any result at 0.64 = 0.8 x 0.8, matching the lexical-only threshold.
COMBINED_MIN = 0.64


def action_text(edge: dict) -> str:
    target = f" on {edge['target'][0]} '{edge['target'][1]}'" if edge["target"] else ""
    return f"{edge['raw']}{target}"


def near_duplicates_semantic(graph: dict[str, Any], vectors: dict[str, Any], window: int = WINDOW,
                             threshold: float = COMBINED_MIN) -> list[tuple[int, int]]:
    edges, states, found = _acting(graph), graph["states"], []
    for i, a in enumerate(edges):
        for b in edges[i + 1:i + 1 + window]:
            if a["type"] != b["type"] or a["raw"] == b["raw"]:
                continue
            if states[a["dst"]]["l1"] != states[b["dst"]]["l1"]:
                continue
            semantic = float(vectors[action_text(a)] @ vectors[action_text(b)])
            lexical = SequenceMatcher(None, a["raw"], b["raw"]).ratio()
            if semantic * lexical >= threshold:
                found.append((a["step"], b["step"]))
    return _merge(found)


def all_action_texts(graph: dict[str, Any]) -> list[str]:
    return [action_text(e) for e in _acting(graph)]


def segment_text(graph: dict[str, Any], first: int, last: int) -> str:
    """Only the flagged steps: task, each action, and what changed on the page after it."""
    from verifier.changes import difference
    states = graph["states"]
    lines = [f"TASK: {graph['goal'].strip()}", f"\n## STEPS {first}-{last} OF {len(graph['edges'])}"]
    for e in graph["edges"]:
        if not first <= e["step"] <= last:
            continue
        target = f" ({e['target'][0]} '{e['target'][1]}')" if e["target"] else ""
        lines.append(f"{e['step']}. {e['raw'][:200]}{target}" + (f"  ERROR: {e['error'][:160]}" if e["error"] else ""))
        if e["dst"] is not None:
            before, after = states[e["src"]], states[e["dst"]]
            if before["l0"] == after["l0"]:
                lines.append("   page after: unchanged")
            else:
                new = difference(before["lines"], after["lines"])[:12]
                gone = difference(after["lines"], before["lines"])[:6]
                moved = " (new page)" if before["l1"] != after["l1"] else ""
                lines.append(f"   page after{moved}: appeared: {' / '.join(x[:120] for x in new) or '-'}; "
                             f"gone: {' / '.join(x[:80] for x in gone) or '-'}")
    return "\n".join(lines)
