from __future__ import annotations

import ast
from collections import Counter
import hashlib
import re
from typing import Any

AX_NODE = re.compile(
    r"^\s*\[(?P<id>[^\]]+)\]\s+(?P<role>[\w-]+)\s+(?P<quote>['\"])(?P<name>.*?)(?P=quote)"
)
AX_ID = re.compile(r"^\s*\[[^\]]+\]\s*")
PRIVATE_USE = re.compile(r"[\ue000-\uf8ff]")
ESCAPED_PRIVATE_USE = re.compile(r"\\u[e-f][0-9a-f]{3}", re.I)
BRACKETED_NUMERIC_ID = re.compile(r"^\[\s*(\d+)\s*\]$")
TARGET_ACTIONS = {"click", "double_click", "hover", "fill", "select_option", "check", "uncheck"}
RESPONSE_ACTIONS = {"send_msg_to_user", "send_message_to_user", "final_answer"}
STATIC_TEXT = re.compile(r"^\s*StaticText\s+(['\"])(.*?)\1")
FEEDBACK_ROLES = {"alert", "status"}


def tree_of(raw: dict[str, Any]) -> str:
    return str(raw.get("axtree") or raw.get("axtree_pruned") or "")


def _clean(text: str) -> str:
    return " ".join(PRIVATE_USE.sub("", ESCAPED_PRIVATE_USE.sub("", text)).split())


def _join_fragments(parts: list[str]) -> str:
    result = ""
    for part in parts:
        if not part:
            continue
        if not result or part in {".", ",", ":", ";", "!", "?"}:
            result += part
        else:
            result += " " + part
    return result


def parse_ax_nodes(tree: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The elements of an accessibility tree, and its alert and status regions with their full text."""
    nodes: list[dict[str, Any]] = []
    regions: list[dict[str, Any]] = []
    stack: list[dict[str, Any]] = []
    for line in tree.splitlines():
        depth = len(line) - len(line.lstrip("\t "))
        while stack and stack[-1]["depth"] >= depth:
            stack.pop()
        match = AX_NODE.match(line)
        static = STATIC_TEXT.match(line)
        if match:
            role, name, node_id = match.group("role"), _clean(match.group("name")), match.group("id")
        elif static:
            role, name, node_id = "StaticText", _clean(static.group(2)), None
        else:
            continue
        node = {"role": role, "name": name, "element_id": node_id, "depth": depth, "raw_line": line.strip()}
        nodes.append(node)
        for ancestor in stack:
            if ancestor["role"] in FEEDBACK_ROLES and role in {"StaticText", "link", "button"} and name:
                ancestor["fragments"].append(name)
        if role in FEEDBACK_ROLES:
            node["fragments"] = []
            regions.append(node)
        stack.append(node)
    return nodes, regions


def normalize_target_id(value: Any) -> str | None:
    """Unwrap only numeric browser IDs; preserve text selectors verbatim."""
    if value is None:
        return None
    target = str(value).strip()
    bracketed = BRACKETED_NUMERIC_ID.fullmatch(target)
    return bracketed.group(1) if bracketed else target


def parse_action(raw: str | None, before_tree: str) -> dict[str, Any]:
    """Parse literal action arguments and find the target element in the page before the action."""
    result: dict[str, Any] = {"raw": raw, "type": None, "args": [], "kwargs": {},
                              "target_id": None, "target_role": None, "target_name": None}
    if raw is None:
        return result
    try:
        call = ast.parse(raw.strip(), mode="eval").body
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            raise ValueError("Action is not a simple function call")
        args = []
        for node in call.args:
            try:
                args.append(ast.literal_eval(node))
            except (ValueError, TypeError, SyntaxError, MemoryError):
                args.append(None)
        kwargs = {}
        for keyword in call.keywords:
            if keyword.arg is None:
                continue
            try:
                kwargs[keyword.arg] = ast.literal_eval(keyword.value)
            except (ValueError, TypeError, SyntaxError, MemoryError):
                kwargs[keyword.arg] = None
        result.update(type=call.func.id, args=args, kwargs=kwargs)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return result

    if result["type"] not in TARGET_ACTIONS:
        return result
    args = result["args"]
    if len(args) >= 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in args[:2]):
        return result  # clicked by coordinates: no named element
    target = args[0] if args else result["kwargs"].get("bid")
    if target is None or isinstance(target, (dict, list, tuple)):
        return result
    result["target_id"] = normalize_target_id(target)
    for line in before_tree.splitlines():
        node = AX_NODE.match(line)
        if node and node.group("id") == result["target_id"]:
            result["target_role"] = node.group("role")
            result["target_name"] = PRIVATE_USE.sub("", ESCAPED_PRIVATE_USE.sub("", node.group("name"))).strip()
            break
    return result


def parse_trajectory(data: dict[str, Any]) -> dict[str, Any]:
    """The task and one entry per action: what was done, where, and the pages before and after."""
    raw_steps = data.get("steps") if isinstance(data, dict) else None
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ValueError("Trajectory must have a nonempty steps list")
    steps = []
    for position, raw in enumerate(raw_steps):
        if raw["action"] is None:
            continue
        after = raw_steps[position + 1] if position + 1 < len(raw_steps) else None
        steps.append({
            "step_id": position,
            "action": parse_action(raw["action"], tree_of(raw)),
            "observation_before": position,
            "observation_after": position + 1 if after else None,
            "url_before": str(raw.get("url") or ""),
            "url_after": str(after.get("url") or "") if after else None,
            "error": (str(after.get("last_action_error") or "") or None) if after else None,
        })
    return {"goal": str(data.get("goal") or ""), "steps": steps}


def _ax_lines(tree: str) -> list[str]:
    """Keep hierarchy depth and duplicate lines, while removing unstable IDs."""
    lines = []
    for line in tree.splitlines():
        text = AX_ID.sub("", line).strip()
        if text:
            depth = len(line) - len(line.lstrip("\t "))
            lines.append(f"{depth}:{text}")
    return lines


def state_signature(raw_step: dict[str, Any]) -> str:
    tree = str(raw_step.get("axtree") or raw_step.get("axtree_pruned") or "")
    digest = hashlib.sha1("\n".join(_ax_lines(tree)).encode("utf-8")).hexdigest()
    return f"{raw_step.get('url') or ''}|{digest}"


def action_tokens(normalized: dict[str, Any]) -> list[str]:
    return [f"{s['action']['type']}:{s['action']['target_role']}:{s['action']['target_name']}" for s in normalized["steps"]]


def loop_features(raw_steps: list[dict[str, Any]], normalized: dict[str, Any], n: int = 3) -> dict[str, Any]:
    signatures = [state_signature(step) for step in raw_steps]
    visits = Counter(signatures)
    revisits = sum(
        1 for i, sig in enumerate(signatures)
        if sig in signatures[:i] and (i == 0 or signatures[i - 1] != sig)
    )
    tokens = action_tokens(normalized)
    grams = Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
    repeated_ngrams = sum(count - 1 for count in grams.values() if count > 1)
    return {
        "n_states": len(signatures),
        "distinct_states": len(visits),
        "revisits": revisits,
        "max_state_visits": max(visits.values()) if visits else 0,
        "repeated_ngrams": repeated_ngrams,
    }
