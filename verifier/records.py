from __future__ import annotations

from collections import Counter
import json
from typing import Any
from urllib.parse import urlsplit

from verifier.changes import build_changes, describe, listed
from verifier.trajectory import RESPONSE_ACTIONS, loop_features, parse_ax_nodes, parse_trajectory, tree_of

INPUT_ARMS = ("raw", "record", "record_nochanges", "record_nopages")
MAIN_ARMS = ("raw", "record")  # arms also asked the success question on its own; also the LLM judge's arms
CHANGE_ARMS = ("record", "record_nopages")  # arms whose input lists changes, so each can be asked about
DEFAULT_BUDGET = 40_000  # characters, roughly 11k tokens


def short_url(url: str | None) -> str:
    if not url:
        return ""
    parts = urlsplit(url)
    return (parts.path or "/") + (f"?{parts.query}" if parts.query else "")


def clip(text: str, limit: int) -> str:
    """Keep the start and the end; say how much was cut."""
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    tail = max(0, limit - head - 40)
    return f"{text[:head]}\n...[{len(text) - head - tail} chars cut]...\n{text[len(text) - tail:]}"


def action_lines(normalized: dict, collapse: bool) -> list[str]:
    rows = []
    for step in normalized["steps"]:
        action = step["action"]
        if action["type"] in RESPONSE_ACTIONS:
            body = action["raw"] or ""
        elif action["target_role"]:
            extra = f" value={action['args'][1]!r}" if len(action["args"]) > 1 else ""
            body = f"{action['type']} {action['target_role']} '{action['target_name']}'{extra}"
        else:
            body = action["raw"] or ""
        if step["url_after"] and step["url_after"] != step["url_before"]:
            body += f" -> {short_url(step['url_after'])}"
        if step["error"]:
            body += f" [error: {step['error'].splitlines()[0][:120]}]"
        rows.append((step["step_id"], body[:600]))
    if not collapse:
        return [f"{i}. {body}" for i, body in rows]
    out, start = [], 0
    while start < len(rows):
        end = start
        while end + 1 < len(rows) and rows[end + 1][1] == rows[start][1]:
            end += 1
        label = f"{rows[start][0]}." if end == start else f"{rows[start][0]}-{rows[end][0]}. (x{end - start + 1})"
        out.append(f"{label} {rows[start][1]}")
        start = end + 1
    return out


def final_answer(normalized: dict) -> str | None:
    for step in reversed(normalized["steps"]):
        action = step["action"]
        if action["type"] in RESPONSE_ACTIONS or action["type"] == "report_infeasible":
            return str(action["args"][0]) if action["args"] else action["raw"]
    return None


def page_digest(tree: str) -> str:
    """Headings, text, messages and field values of a page, without layout nodes."""
    nodes, _ = parse_ax_nodes(tree)
    lines, seen = [], set()
    for node in nodes:
        role, name = node["role"], node["name"]
        value = node["raw_line"].partition(" value=")[2].split(",")[0] if " value=" in node["raw_line"] else ""
        if role == "StaticText":
            text = name
        elif role in {"heading", "alert", "status"}:
            text = f"[{role}] {name}".strip()
        elif value:
            text = f"[{role} {name}] = {value}"
        elif role in {"checkbox", "radio"} and "checked='true'" in node["raw_line"]:
            text = f"[{role} {name}] checked"
        else:
            continue
        # A heading and its text child carry the same words; keep one.
        key = text.removeprefix("[heading] ")
        if text and key not in seen:
            lines.append(text)
            seen.add(key)
    return "\n".join(lines)


def drop_boilerplate(digests: list[str]) -> list[str]:
    """Remove menu text repeated on most pages. Messages, headings and fields always stay."""
    if len(digests) < 3:
        return digests
    counts = Counter(line for d in digests for line in set(d.split("\n")))
    common = {line for line, n in counts.items() if n >= 0.8 * len(digests) and not line.startswith("[")}
    return ["\n".join(x for x in d.split("\n") if x not in common) for d in digests]


def prepare(data: dict) -> dict[str, Any]:
    """Parse once; the text of every input variant is rendered from this."""
    normalized = parse_trajectory(data)
    steps = data["steps"]
    return {"normalized": normalized, "raw_steps": steps,
            "changes": build_changes(steps, normalized),
            "loops": loop_features(steps, normalized)}


def render(prepared: dict, arm: str, budget: int = DEFAULT_BUDGET) -> str:
    if arm not in INPUT_ARMS:
        raise ValueError(f"unknown arm {arm}")
    n, steps = prepared["normalized"], prepared["raw_steps"]
    last = steps[-1]
    answer = final_answer(n)
    head = [f"TASK: {n['goal'].strip()}",
            f"AGENT FINAL ANSWER: {answer[:2000] if answer else '(none given)'}",
            f"FINAL URL: {short_url(last.get('url'))}"]
    # Final page plus up to 12 earlier URLs; raw keeps first visits, the record keeps latest
    latest = arm != "raw"
    seen: dict[str, int] = {}
    for i, step in enumerate(steps[:-1]):
        url = short_url(step.get("url"))
        if url and url != short_url(last.get("url")) and (latest or url not in seen):
            seen[url] = i
    pages = [(i, url, tree_of(steps[i])) for url, i in sorted(seen.items(), key=lambda item: item[1])][-12:]
    sections: list[tuple[str, str]] = []
    if arm == "raw":
        sections.append(("ACTIONS", clip("\n".join(action_lines(n, collapse=False)), budget // 3)))
        final_text = tree_of(last)
        earlier = [(f"--- step {i} {url}", tree) for i, url, tree in pages]
    else:
        loops = prepared["loops"]
        sections.append(("TIMELINE", clip("\n".join(action_lines(n, collapse=True)), budget // 3)))
        if arm in ("record", "record_nopages"):
            shown = listed(prepared["changes"])
            blocks = [describe(c, i, short_url) for i, c in enumerate(shown, 1)]
            if len(prepared["changes"]) > len(shown):
                blocks.append(f"({len(prepared['changes']) - len(shown)} further entries not listed)")
            each = (budget // 3) // max(1, len(blocks))  # every change stays visible
            sections.append(("CHANGES (clicks and key presses that may have changed something)",
                             "\n".join(clip(b, max(300, each)) for b in blocks) or "(none detected)"))
        sections.append(("REPETITION", json.dumps({k: loops[k] for k in ("distinct_states", "n_states", "revisits", "max_state_visits")})))
        digests = [page_digest(tree_of(last))] + [page_digest(tree) for _, _, tree in pages]
        digests = drop_boilerplate(digests)
        final_text = digests[0]
        earlier = [(f"--- step {i} {url}", body) for (i, url, _), body in zip(pages, digests[1:])]
    if arm == "record_nopages":  # keep actions and changes, drop all page content
        final_text, earlier = "(page content removed)", []
    used = sum(len(x) for x in head) + sum(len(t) + len(b) + 6 for t, b in sections)
    room = max(2000, budget - used - 120)
    # The final page gets at least 60% of what is left, more if earlier pages are short.
    earlier_size = sum(len(h) + len(b) + 2 for h, b in earlier)
    final_room = max(int(room * 0.6), room - earlier_size) if earlier else room
    sections.append(("FINAL PAGE", clip(final_text, final_room)))
    left = room - min(len(final_text), final_room)
    if earlier and left > 400:
        each = max(150, left // len(earlier) - 80)
        sections.append(("EARLIER PAGES", "\n".join(f"{h}\n{clip(b, each)}" for h, b in earlier)))
    text = "\n".join(head) + "".join(f"\n\n## {title}\n{body}" for title, body in sections)
    return clip(text, budget)
