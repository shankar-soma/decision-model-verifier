from __future__ import annotations

from collections import Counter
import re
from typing import Any

from verifier.trajectory import RESPONSE_ACTIONS, _join_fragments, parse_ax_nodes, tree_of

COMMIT_TARGET = re.compile(
    r"\b(?:save|create|submit|order|place|post|delete|remove|update|send|publish|confirm|apply|subscribe|add|checkout|approve|reply|comment|rate)\b",
    re.I,
)
CLICK_ACTIONS = {"click", "double_click"}
# Links are mostly navigation, so only unambiguous state-changing link names count.
LINK_COMMIT = re.compile(r"\b(?:add to (?:cart|wish ?list|compare)|delete|remove|submit|publish|merge|approve|fork|unstar|star|subscribe|unsubscribe|upvote|downvote)\b", re.I)
CART_LINK = re.compile(r"link [^\n]*?My Cart(?: (\d+))?")
ERROR_MESSAGE = re.compile(r"required|weren.t entered|\berror\b|could not|cannot|can.t|invalid|failed|not available|please (?:enter|select|specify)", re.I)
MAX_CHANGES = 12  # each listed change gets its own question
# Buttons that only move around or change what is shown. Matched on the whole name, so "Close issue" still counts.
UI_ONLY = re.compile(r"^(?:search|go|close|cancel|dismiss|next|previous|prev|back|menu|all|filters?|sort|more|"
                     r"exit fullscreen|zoom in|zoom out|(?:expand|collapse|show|hide|toggle|view)\b.*)$", re.I)
CHOICE_ROLES = {"radio", "checkbox", "option", "LabelText"}
INPUT_ACTIONS = {"fill", "select_option", "check", "uncheck", "upload_file", "type"}
LINE_ROLES = {"button", "link", "switch", "tab"}


def cart_count(tree: str) -> int | None:
    """Header cart count; None when the page has no cart link (unknown, not zero)."""
    match = CART_LINK.search(tree)
    return None if not match else int(match.group(1) or 0)


def messages(tree: str) -> Counter:
    """Visible alert/status texts, plus inline required-field errors."""
    _, regions = parse_ax_nodes(tree)
    found = Counter(m for m in (_join_fragments(r["fragments"]) for r in regions) if m)
    for _ in re.findall(r"StaticText ['\"]This is a required field", tree):
        found["This is a required field."] += 1
    return found


def page_lines(tree: str) -> list[str]:
    """Visible text, headings, controls and field values, in page order."""
    nodes, _ = parse_ax_nodes(tree)
    lines = []
    for node in nodes:
        role, name = node["role"], node["name"]
        value = node["raw_line"].partition(" value=")[2].split(",")[0] if " value=" in node["raw_line"] else ""
        if value:
            lines.append(f"[{role} {name}] = {value}")
        elif role in {"checkbox", "radio"} and "checked='true'" in node["raw_line"]:
            lines.append(f"[{role} {name}] checked")
        elif role == "StaticText" and name:
            lines.append(name)
        elif role in LINE_ROLES | {"heading"} and name:
            lines.append(f"[{role}] {name}")
    return lines


def difference(before: list[str], after: list[str]) -> list[str]:
    """Lines of `after` that `before` does not account for, in page order, without echoes."""
    remaining = Counter(before)
    out, seen = [], set()
    for line in after:
        if remaining[line]:
            remaining[line] -= 1
            continue
        words = line.split("] ", 1)[-1]  # a heading or button and its text child say the same thing
        if words not in seen:
            out.append(line)
            seen.add(words)
    return out


def location(tree: str, target_id: str | None) -> tuple[str, str]:
    """(page heading or title, nearest heading above the clicked element)."""
    nodes, _ = parse_ax_nodes(tree)
    headings = [n["name"] for n in nodes if n["role"] == "heading" and n["name"]]
    title = headings[0] if headings else next((n["name"] for n in nodes if n["role"] == "RootWebArea"), "")
    near, last = "", ""
    for node in nodes:
        if node["role"] == "heading" and node["name"]:
            last = node["name"]
        if target_id is not None and node["element_id"] == target_id:
            near = last
            break
    return title[:120], near[:120] if near != title else ""


def entered(action: dict[str, Any]) -> tuple[str, str] | None:
    """(field, what was put in it) for actions that fill a form but do not submit it."""
    kind, args = action["type"], action["args"]
    role, name = action["target_role"] or "", action["target_name"] or ""
    if kind in INPUT_ACTIONS:
        if kind == "upload_file":
            return "file", str(args[-1])[:160] if args else ""
        value = str(args[1]) if len(args) > 1 else kind
        return f"{role} '{name}'".strip(), value[:240]
    if kind in CLICK_ACTIONS and role in CHOICE_ROLES:
        return ("choice" if role == "option" else f"{role} '{name}'"), name if role == "option" else "selected"
    return None


def _could_change(action: dict, visible: bool, signalled: bool, fields: dict) -> bool:
    kind = action["type"]
    if kind in ("keyboard_press", "press"):
        searching = any("search" in field.lower() for field in fields)
        return "enter" in str(action["args"]).lower() and bool(fields) and visible and not searching
    if kind not in CLICK_ACTIONS:
        return False
    role, name = action["target_role"] or "", (action["target_name"] or "").strip()
    if role == "button" and UI_ONLY.match(name):
        return False
    if role == "link" and name.lower() == "submit" and not fields:
        return False  # a "Submit" link with nothing entered opens a form
    if signalled or role == "switch":
        return True
    if role == "button":
        # A submit that silently failed still counts as an attempt.
        return visible or bool(COMMIT_TARGET.search(name))
    if role in ("link", "menuitem"):
        return bool(LINK_COMMIT.search(name))
    return False


def build_changes(raw_steps: list[dict[str, Any]], normalized: dict[str, Any]) -> list[dict[str, Any]]:
    trees = [tree_of(step) for step in raw_steps]
    lines = [page_lines(tree) for tree in trees]
    alerts = [messages(tree) for tree in trees]
    pending: dict[str, dict[str, str]] = {}  # per page: values entered and not yet submitted
    changes: list[dict[str, Any]] = []
    for step in normalized["steps"]:
        action, url = step["action"], step["url_before"] or ""
        if action["type"] in RESPONSE_ACTIONS:
            continue
        value = entered(action)
        if value:
            pending.setdefault(url, {})[value[0]] = value[1]
            continue
        before, after = step["observation_before"], step["observation_after"]
        if after is None:
            continue
        appeared = difference(lines[before], lines[after])
        gone = difference(lines[after], lines[before])
        moved = bool(step["url_after"]) and step["url_after"] != url
        new_alerts = list((alerts[after] - alerts[before]).elements())
        counts = cart_count(trees[before]), cart_count(trees[after])
        cart = f"{counts[0]}->{counts[1]}" if None not in counts and counts[0] != counts[1] else None
        fields = pending.get(url, {})
        if not _could_change(action, bool(appeared or gone or moved), bool(new_alerts or cart), fields):
            continue
        title, near = location(trees[before], action["target_id"])
        shown = new_alerts + [x for x in appeared if x.split("] ", 1)[-1] not in " ".join(new_alerts)]
        label = (f"{action['type']} {action['target_role'] or ''} '{action['target_name'] or ''}'".strip()
                 if action["target_role"] else (action["raw"] or "")[:80])
        entry = {
            "steps": [step["step_id"]], "action": label, "url": url, "page": title, "near": near,
            "entered": dict(fields), "new_url": step["url_after"] if moved else None, "cart": cart,
            "appeared": [x[:160] for x in shown[:8]], "disappeared": [x[:100] for x in gone[:3]],
            "error_message": any(ERROR_MESSAGE.search(m) for m in new_alerts),
            "visible": bool(appeared or gone or moved or cart),
        }
        previous = changes[-1] if changes else None
        same = ("action", "url", "near", "entered", "new_url", "appeared", "disappeared", "cart")
        if previous and all(previous[k] == entry[k] for k in same):
            previous["steps"].append(step["step_id"])
        else:
            earlier = [i for i, c in enumerate(changes, 1) if c["action"] == label and c["page"] == title]
            entry["same_as"] = earlier[-1] if earlier else None
            changes.append(entry)
        if (moved or new_alerts or cart) and not entry["error_message"]:
            pending.pop(url, None)
    return changes


def listed(changes: list[dict]) -> list[dict]:
    """At most MAX_CHANGES, preferring entries that visibly did something; order is kept."""
    if len(changes) <= MAX_CHANGES:
        return changes
    ranked = sorted(range(len(changes)), key=lambda i: (not changes[i]["visible"], i))[:MAX_CHANGES]
    return [changes[i] for i in sorted(ranked)]


def _clip_url(url: str) -> str:
    return url if len(url) <= 90 else url[:60] + "..." + url[-27:]


def describe(change: dict, number: int, short) -> str:
    steps = change["steps"]
    when = f"step {steps[0]}" if len(steps) == 1 else f"steps {steps[0]}-{steps[-1]} (x{len(steps)})"
    where = f"page '{change['page']}' {_clip_url(short(change['url']))}"
    if change["near"]:
        where += f" | next to '{change['near']}'"
    rows = [f"C{number} | {when} | {change['action']}", f"  where: {where}"]
    if change["entered"]:
        rows.append("  entered before it: " + "; ".join(f"{k} = {v!r}" for k, v in change["entered"].items()))
    outcome = []
    if change["new_url"]:
        outcome.append(f"went to {_clip_url(short(change['new_url']))}")
    if change["cart"]:
        outcome.append(f"cart count {change['cart']}")
    if change["appeared"]:
        outcome.append("appeared: " + " / ".join(change["appeared"]))
    if change["disappeared"]:
        outcome.append("disappeared: " + " / ".join(change["disappeared"]))
    rows.append("  result: " + ("; ".join(outcome) if outcome else "no visible change"))
    if change.get("same_as"):
        rows.append(f"  same action on the same page as C{change['same_as']}")
    return "\n".join(rows)
