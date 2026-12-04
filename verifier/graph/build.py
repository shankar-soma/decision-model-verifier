"""Layer 1: turn one recorded run into a graph of page states and actions.

Every page the agent saw is a state with three identities:
  L0  same content       URL + visible text, ignoring timestamp-like lines
  L1  same page again    URL + skeleton (headings and names of controls, outside lists), exact match
  L2  same kind of page  URL template (numbers and IDs replaced)
Every action is an edge from the page before it to the page after it, tagged
commit / input / navigation / response. Commit uses the report's own rule
(`changes.build_changes`), so commit edges are exactly the report's changes.
Built only by code: the same file always gives the same graph.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any
from urllib.parse import parse_qsl, unquote, urlsplit

from verifier.records import final_answer
from verifier.changes import ERROR_MESSAGE, build_changes, cart_count, entered, messages, page_lines
from verifier.trajectory import AX_NODE, RESPONSE_ACTIONS, STATIC_TEXT, parse_trajectory, tree_of

# Lines that change on every load without the page changing.
TIMESTAMP = re.compile(
    r"\b\d+\s*(?:sec(?:ond)?|min(?:ute)?|hour|hr|day|week|month|year)s?\s+ago\b"
    r"|\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:[ap]\.?m\.?)?\b"
    r"|\bjust now\b|\byesterday\b|\btoday\b", re.I)
SKELETON_ROLES = {"heading", "button", "link", "textbox", "searchbox", "combobox", "listbox",
                  "checkbox", "radio", "switch", "tab", "menuitem", "spinbutton", "slider"}
# Contents of lists and tables are data, not page structure.
LIST_ROLES = {"list", "listitem", "row", "rowgroup", "gridcell", "cell", "table", "grid", "treegrid",
              "article", "feed", "listbox", "menu", "tree"}
NUMBER = re.compile(r"\d+")
ID_SEGMENT = re.compile(r"^(?:\d+|[0-9a-f]{16,}|[0-9a-f-]{32,36}|.*\d.*\d.*\d.*)$", re.I)


def _digest(parts: list[str]) -> str:
    return hashlib.sha1("\n".join(parts).encode("utf-8")).hexdigest()[:16]


def plain_url(url: str) -> str:
    """URL without its #fragment."""
    return (url or "").split("#", 1)[0]


def url_template(url: str) -> str:
    """host + path with ID-like segments replaced; query keys kept, values dropped.
    ServiceNow wraps the real page as .../params/target/<encoded page> (seen in the dev runs)
    or nav_to.do?uri=<page>; the inner page is unwrapped and templated."""
    parts = urlsplit(plain_url(url))
    query = parse_qsl(parts.query, keep_blank_values=True)
    if "/params/target/" in parts.path:
        outer, inner = parts.path.split("/params/target/", 1)
        return f"{parts.netloc}{outer}/params/target/" + _inner_template(unquote(inner))
    if parts.path.endswith("nav_to.do"):
        inner = dict(query).get("uri")
        if inner:
            return f"{parts.netloc}/nav_to.do?uri=" + _inner_template(unquote(inner))
    segments = ["{id}" if ID_SEGMENT.match(s) else s for s in parts.path.split("/")]
    keys = sorted({k for k, _ in query})
    return parts.netloc + "/".join(segments) + ("?" + "&".join(keys) if keys else "")


def _inner_template(page: str) -> str:
    """Template of a wrapped page given as 'path?query' with no host."""
    return url_template("https://x/" + page.lstrip("/")).split("/", 1)[1]


def skeleton(tree: str) -> list[str]:
    """Headings and named controls outside lists/tables, numbers masked, in page order, each once."""
    out, seen, stack = [], set(), []
    for line in tree.splitlines():
        depth = len(line) - len(line.lstrip("\t "))
        while stack and stack[-1][0] >= depth:
            stack.pop()
        node = AX_NODE.match(line)
        role = node.group("role") if node else ("StaticText" if STATIC_TEXT.match(line) else None)
        if role is None:
            continue
        inside_list = any(r in LIST_ROLES for _, r in stack)
        stack.append((depth, role))
        if role in SKELETON_ROLES and not inside_list:
            name = NUMBER.sub("#", " ".join(node.group("name").split()))
            item = f"{role}:{name}"
            if name and item not in seen:
                seen.add(item)
                out.append(item)
    return out


def entities(tree: str, lines: list[str]) -> dict[str, Any]:
    """What a state holds that a side effect could change: field values, checked items, cart, alerts."""
    alerts = sorted(messages(tree).elements())
    return {
        "values": [x for x in lines if "] = " in x][:40],
        "checked": [x for x in lines if x.endswith("] checked")][:40],
        "cart": cart_count(tree),
        "alerts": alerts[:10],
        "error": any(ERROR_MESSAGE.search(a) for a in alerts),
    }


def state(position: int, raw: dict[str, Any]) -> dict[str, Any]:
    tree, url = tree_of(raw), str(raw.get("url") or "")
    lines = page_lines(tree)
    visible = [x for x in lines if not TIMESTAMP.search(x)]
    frame = [plain_url(url)] + skeleton(tree)
    return {
        "i": position,
        "url": url,
        "l0": _digest(frame + ["--"] + visible),  # includes the L1 frame, so same L0 always means same L1
        "l1": _digest(frame),
        "l2": url_template(url),
        "n_lines": len(lines),
        "lines": lines,  # visible text, headings, controls and values (changes.page_lines)
        "entities": entities(tree, lines),
    }


def edge_kind(action: dict, step_id: int, commit_steps: set[int]) -> str:
    if action["type"] in RESPONSE_ACTIONS:
        return "response"
    if step_id in commit_steps:
        return "commit"
    if entered(action):
        return "input"
    return "navigation"


def build_graph(data: dict[str, Any]) -> dict[str, Any]:
    raw_steps = data["steps"]
    normalized = parse_trajectory(data)
    changes = build_changes(raw_steps, normalized)
    commit_of = {s: n for n, c in enumerate(changes) for s in c["steps"]}
    states = [state(i, raw) for i, raw in enumerate(raw_steps)]
    edges = []
    for step in normalized["steps"]:
        action = step["action"]
        edges.append({
            "step": step["step_id"],
            "src": step["observation_before"],
            "dst": step["observation_after"],
            "kind": edge_kind(action, step["step_id"], set(commit_of)),
            "type": action["type"],
            "target": [action["target_role"], action["target_name"]] if action["target_role"] else None,
            "raw": (action["raw"] or "")[:300],
            "entered": entered(action),
            "error": step["error"],
            "change": commit_of.get(step["step_id"]),
        })
    graph = {"goal": normalized["goal"], "answer": final_answer(normalized), "states": states, "edges": edges,
             "changes": changes}
    graph["hash"] = _digest([json.dumps(graph, sort_keys=True, ensure_ascii=False)])
    return graph


def summary(graph: dict[str, Any]) -> dict[str, int]:
    states, edges = graph["states"], graph["edges"]
    kinds = [e["kind"] for e in edges]
    return {
        "steps": len(edges),
        "states": len(states),
        "l0": len({s["l0"] for s in states}),
        "l1": len({s["l1"] for s in states}),
        "l2": len({s["l2"] for s in states}),
        "commit": kinds.count("commit"),
        "input": kinds.count("input"),
        "navigation": kinds.count("navigation"),
        "response": kinds.count("response"),
        "changes": len(graph["changes"]),
    }
