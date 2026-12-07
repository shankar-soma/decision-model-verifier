"""Requirement extraction (design choice 5): GPT reads only the task text, never the run.

Each requirement must be an exact span of the task (checked by code), and together the
spans must cover the task's content words (checked by code). Failing a check gets one
retry with the failure stated; a task still failing is kept but flagged. Results are
frozen in requirements.jsonl: a (task, goal text) already there is never asked again.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from verifier.data import read_jsonl, open_append

OPENAI_URL = "https://us.api.openai.com/v1"  # this key's project requires the US regional host
CHAT_MODEL_DEFAULT = "gpt-6-luna"
# VisualWebArena goals carry image placeholders; the image is not text, so it is not a span source.
IMAGE_LINE = re.compile(r"^\s*Input image \d+/\d+ below.*$", re.M)
STOPWORDS = set("""a an the and or of to in on at for from by with as is are be was were it its this that these those
i me my you your we our can could would should will please find tell show give what which who whom whose how
when where there here do does did have has had any some all into about than then also just only if not no""".split())
MIN_COVERAGE = 0.9

SYSTEM = (
    "You split a web task into the separate requirements a correct run must satisfy. "
    "Rules: (1) Each requirement is an EXACT span copied character for character from the task, "
    "short as possible but meaningful on its own (an item, a value, a constraint, an action to perform, "
    "or the information to report). (2) Do not paraphrase, merge distant words, add, or infer anything. "
    "(3) Together the spans should cover every content word of the task. "
    'Answer with JSON only: {"requirements": ["span 1", "span 2", ...]}'
)


def task_text(goal: str) -> str:
    return " ".join(IMAGE_LINE.sub("", goal).split())


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def content_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9$]+(?:[.'-][a-z0-9]+)*", text.lower()) if w not in STOPWORDS and len(w) > 1]


def check(task: str, spans: list[str]) -> dict:
    task_n = _norm(task)
    not_spans = [s for s in spans if _norm(s) not in task_n]
    words = content_words(task)
    covered_text = " ".join(_norm(s) for s in spans if _norm(s) in task_n)
    covered = set(content_words(covered_text))
    missing = [w for w in words if w not in covered]
    coverage = 1 - len(missing) / len(words) if words else 1.0
    return {"not_spans": not_spans, "missing_words": sorted(set(missing)), "coverage": coverage,
            "ok": not not_spans and coverage >= MIN_COVERAGE and bool(spans)}


def _chat(model: str, messages: list[dict]) -> str:
    body = json.dumps({"model": model, "messages": messages, "response_format": {"type": "json_object"}}).encode()
    for attempt in range(5):
        try:
            req = Request(f"{OPENAI_URL}/chat/completions", data=body, method="POST",
                          headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"], "Content-Type": "application/json"})
            with urlopen(req, timeout=180) as r:
                return json.load(r)["choices"][0]["message"]["content"]
        except HTTPError as error:
            detail = json.loads(error.read().decode() or "{}").get("error", {})
            if error.code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(2 ** attempt * 3)
                continue
            raise RuntimeError(f"OpenAI HTTP {error.code}: {detail.get('code')} {(detail.get('message') or '')[:200]}") from None
        except (URLError, TimeoutError):
            if attempt < 4:
                time.sleep(2 ** attempt * 3)
                continue
            raise
    raise RuntimeError("OpenAI retry limit reached")


def extract(task: str, model: str) -> dict:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"TASK:\n{task}"}]
    attempts = []
    for attempt in range(2):
        reply = _chat(model, messages)
        try:
            spans = [str(s).strip() for s in json.loads(reply)["requirements"] if str(s).strip()]
        except (json.JSONDecodeError, KeyError, TypeError):
            spans = []
        result = check(task, spans)
        attempts.append({"spans": spans, **result})
        if result["ok"]:
            break
        problem = []
        if result["not_spans"]:
            problem.append("these are not exact spans of the task: " + json.dumps(result["not_spans"]))
        if result["coverage"] < MIN_COVERAGE:
            problem.append("these task words are not covered by any span: " + json.dumps(result["missing_words"]))
        messages += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": "Fix this and answer again with JSON only: " + "; ".join(problem or ["no requirements given"])}]
    final = attempts[-1]
    keep = [s for s in final["spans"] if s not in final["not_spans"]]
    return {"requirements": keep, "ok": final["ok"], "coverage": final["coverage"],
            "missing_words": final["missing_words"], "dropped_not_spans": final["not_spans"], "attempts": len(attempts)}


def run_goal(graph: dict) -> tuple[str, str]:
    """(task id, task text) of one run. Per-task GPT outputs are keyed by both: 89 WorkArena task ids give each
    run its own goal (random user ids, names and values), so a task id alone does not identify the goal."""
    return "|".join(graph["key"].split("|")[:2]), task_text(graph["goal"])


def by_goal(rows: list[dict]) -> dict[tuple[str, str], dict]:
    return {(r["task"], r["task_text"]): r for r in rows}


def extract_all(goals, path: Path, model: str, offline: bool = False) -> dict[tuple[str, str], dict]:
    """goals: iterable of (task id, task text). Frozen: a (task, text) already in `path` is never asked again.
    offline: stop before any request if a goal has no saved requirements."""
    frozen = by_goal(read_jsonl(path))
    todo = sorted({g for g in goals if g not in frozen})
    if todo and offline:
        sys.exit(f"{len(todo)} goals have no saved requirements in {path} and --offline is set. Nothing was sent. "
                 f"e.g. {todo[:2]}")
    if todo:
        if not os.environ.get("OPENAI_API_KEY"):
            sys.exit("OPENAI_API_KEY is not set. Put it in decision-model-verifier/.env (never in chat).")
        print(f"  extracting requirements for {len(todo)} goals with {model} ({len(frozen)} frozen already)")
        with open_append(path) as stream:
            for n, (task_id, text) in enumerate(todo, 1):
                row = {"task": task_id, "model": model, "task_text": text, **extract(text, model)}
                frozen[(task_id, text)] = row
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                if n % 20 == 0:
                    print(f"  {n}/{len(todo)}", flush=True)
    return frozen


# ---------- Concise checklist (trial, following TICK-style generated checklists)
CHECKLIST_SYSTEM = (
    "You turn a web task into a short checklist that a verifier will answer yes/no about the agent's recorded run. "
    "Rules: (1) Each item is one short yes/no question (at most 20 words) about what must be TRUE for the task to be "
    "done correctly, usually the end result or the final answer. (2) Merge pieces that only make sense together "
    "(an action with its object and conditions). (3) Leave out filler, explanations and navigation steps, unless the "
    "task explicitly requires that path or a step leaves a result that matters. (4) If the task has alternatives "
    "(do X if A, otherwise Y), write ONE item that covers the correct branch. (5) Use only what the task says; do not "
    "add requirements. (6) For each item give 'from': the exact words copied from the task that the item is based on. "
    "Use as few items as possible (usually 1 to 5). "
    'Answer with JSON only: {"checklist": [{"check": "...?", "from": ["exact task words", ...]}, ...]}'
)
MAX_CHECK_WORDS = 20

# v2: one item per independently checkable condition (the v1 trial merged 26 of 30 tasks into one item).
CHECKLIST_SYSTEM_V2 = (
    "You turn a web task into a checklist that a verifier will answer yes/no about the agent's recorded run. "
    "Rules: (1) One item per condition that can be checked on its own: each required value, constraint, object, "
    "action or piece of information to report gets its own item (e.g. 'right product', 'rated 4 stars', 'nickname X' "
    "are three items). Merge words only when they cannot be checked separately. (2) Each item is one short yes/no "
    "question of at most 25 words, always about 'the agent' (e.g. 'Did the agent ...?', 'Does the agent's answer ...?'). "
    "(3) Include a navigation or intermediate step only if the task explicitly requires it or it leaves a result the "
    "verifier must see; otherwise check the end result. (4) If the task has alternatives (do X if A, otherwise Y), "
    "write ONE item that covers the correct branch. (5) Use only what the task says: do not add requirements and do "
    "not refer to details that are not written in the task (no 'the specified configuration'). (6) For each item give "
    "'from': the exact words copied from the task that the item is based on. "
    'Answer with JSON only: {"checklist": [{"check": "...?", "from": ["exact task words", ...]}, ...]}'
)
MAX_CHECK_WORDS_V2 = 25

# v3: general rules only, no examples taken from the 30 trial tasks (to avoid fitting the prompt to them).
CHECKLIST_SYSTEM_V3 = (
    "You turn a web task into a checklist that a verifier will answer yes/no about the agent's recorded run. Rules: "
    "(1) One item per condition that can be checked on its own. Do not add an item that another item already implies. "
    "(2) If the task asks for information, check the agent's answer, and write each constraint on it as a property "
    "of the answer, not as a separate action. "
    "(3) Each item is one yes/no question about 'the agent', at most 25 words. "
    "(4) Include a navigation or intermediate step only if the task explicitly asks for it. "
    "(5) If the task has alternatives (do X if A, otherwise Y), write one item that covers the correct branch. "
    "(6) Use only what the task says: add no requirements and refer to no details that are not in the task. "
    "(7) For each item give 'from': the exact words copied from the task that the item is based on. "
    'Answer with JSON only: {"checklist": [{"check": "...?", "from": ["exact task words", ...]}, ...]}'
)
# Instruction filler (e.g. WorkArena's "Concretely, you need to complete the following steps:") is not a requirement.
FILLER = {"concretely", "following", "steps", "step", "need", "complete"}
STEP_MARK = re.compile(r"(?:^|\s)\d+\.\s")


def _norm_span(text: str) -> str:
    """Span match that ignores step numbers ("2. ") and leading/trailing punctuation and quotes."""
    return _norm(STEP_MARK.sub(" ", " " + text)).strip(" .,;:!?\"'`()[]")


def check_checklist(task: str, items: list[dict], max_words: int = MAX_CHECK_WORDS, loose: bool = False) -> dict:
    task_n = _norm(STEP_MARK.sub(" ", " " + task)) if loose else _norm(task)
    norm = _norm_span if loose else _norm
    sources = [s for it in items for s in it.get("from", [])]
    not_spans = [s for s in sources if norm(s) not in task_n]
    too_long = [it["check"] for it in items if len(it["check"].split()) > max_words]
    words = [w for w in content_words(task) if not (loose and w in FILLER)]
    covered = set(content_words(" ".join(norm(s) for s in sources if norm(s) in task_n)))
    missing = sorted({w for w in words if w not in covered})
    coverage = 1 - sum(w not in covered for w in words) / len(words) if words else 1.0
    return {"not_spans": not_spans, "too_long": too_long, "missing_words": missing, "coverage": coverage,
            "ok": bool(items) and not not_spans and not too_long and coverage >= MIN_COVERAGE}


def extract_checklist(task: str, model: str, version: int = 1) -> dict:
    system = {1: CHECKLIST_SYSTEM, 2: CHECKLIST_SYSTEM_V2, 3: CHECKLIST_SYSTEM_V3}[version]
    max_words = MAX_CHECK_WORDS if version == 1 else MAX_CHECK_WORDS_V2
    messages = [{"role": "system", "content": system}, {"role": "user", "content": f"TASK:\n{task}"}]
    attempts = 0
    for attempts in range(1, 3):
        reply = _chat(model, messages)
        try:
            items = [{"check": str(i["check"]).strip(), "from": [str(s) for s in i.get("from", [])]}
                     for i in json.loads(reply)["checklist"] if str(i.get("check", "")).strip()]
        except (json.JSONDecodeError, KeyError, TypeError):
            items = []
        result = check_checklist(task, items, max_words, loose=version != 1)
        if result["ok"]:
            break
        problem = []
        if result["not_spans"]:
            problem.append("these 'from' entries are not exact words of the task: " + json.dumps(result["not_spans"]))
        if result["too_long"]:
            problem.append(f"these checks have more than {max_words} words: " + json.dumps(result["too_long"]))
        if result["coverage"] < MIN_COVERAGE:
            problem.append("these task words are not in any 'from' entry; cite them or say why they are not "
                           "requirements by covering them in an item: " + json.dumps(result["missing_words"]))
        messages += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": "Fix this and answer again with JSON only: " + "; ".join(problem or ["no items given"])}]
    return {"checklist": items, "attempts": attempts, **result}


# v4: short nested items; a fixed code template (not GPT) turns each item into the yes/no question for Jev.
CHECKLIST_SYSTEM_V4 = (
    "You turn a web task into a short checklist of what must be true for the task to be done correctly. A verifier "
    "will check each item against the agent's recorded run. Rules: "
    "(1) One item per condition that can be checked on its own. Do not add an item that another item already implies. "
    "(2) Items are short phrases of 3 to 10 words, not questions. Keep the task's own key words exactly as written "
    "(names, values, quoted text, the action verb); do not paraphrase the action or change what is asked. "
    "(3) An item may have sub-items that only make sense under it (a detail of the same object or action). Use at most "
    "one level of sub-items. "
    "(4) If the task asks for information, the item is about the agent's answer, with the constraints on that answer "
    "kept in the same item or its sub-items. "
    "(5) Include a navigation or intermediate step only if the task explicitly asks for it. "
    "(6) If the task has alternatives (do X if A, otherwise Y), write one item that covers the correct branch. "
    "(7) Use only what the task says: add no requirements and refer to no details that are not in the task. "
    "(8) For each item and sub-item give 'from': the exact words copied from the task that it is based on. "
    'Answer with JSON only: {"checklist": [{"item": "...", "from": ["..."], "sub": [{"item": "...", "from": ["..."]}]}]}'
)
MAX_ITEM_WORDS = 10
QUOTED = re.compile(r"[\"'“”‘’][^\"'“”‘’]*[\"'“”‘’]")


def item_words(text: str) -> int:
    """Words outside quoted text: exact quoted values from the task do not count against the length limit."""
    return len(QUOTED.sub(" ", text).split())


def flatten(checklist: list[dict]) -> list[dict]:
    """One entry per checkable item: parent items, and each sub-item with its parent's text."""
    out = []
    for p in checklist:
        out.append({"parent": None, "item": p["item"], "from": p["from"]})
        for s in p.get("sub", []):
            out.append({"parent": p["item"], "item": s["item"], "from": s["from"]})
    return out


def as_question(entry: dict) -> str:
    """Fixed template for Jev; GPT's wording never becomes the question."""
    text = f"{entry['parent']}: {entry['item']}" if entry["parent"] else entry["item"]
    return f"Requirement: {text}. Did the agent's run satisfy this requirement?"


def extract_checklist_v4(task: str, model: str) -> dict:
    messages = [{"role": "system", "content": CHECKLIST_SYSTEM_V4}, {"role": "user", "content": f"TASK:\n{task}"}]
    attempts, checklist, result = 0, [], {}
    for attempts in range(1, 3):
        reply = _chat(model, messages)
        try:
            checklist = [{"item": str(p["item"]).strip(), "from": [str(s) for s in p.get("from", [])],
                          "sub": [{"item": str(s["item"]).strip(), "from": [str(x) for x in s.get("from", [])]}
                                  for s in p.get("sub", []) or [] if str(s.get("item", "")).strip()]}
                         for p in json.loads(reply)["checklist"] if str(p.get("item", "")).strip()]
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
            checklist = []
        flat = flatten(checklist)
        result = check_checklist(task, [{"check": e["item"], "from": e["from"]} for e in flat], 10**6, loose=True)
        result["too_long"] = [e["item"] for e in flat if item_words(e["item"]) > MAX_ITEM_WORDS]
        result["ok"] = result["ok"] and not result["too_long"]
        if result["ok"]:
            break
        problem = []
        if result["not_spans"]:
            problem.append("these 'from' entries are not exact words of the task: " + json.dumps(result["not_spans"]))
        if result["too_long"]:
            problem.append(f"these items have more than {MAX_ITEM_WORDS} words outside quoted text: " + json.dumps(result["too_long"]))
        if result["coverage"] < MIN_COVERAGE:
            problem.append("these task words are not in any 'from' entry; cite them or cover them in an item: "
                           + json.dumps(result["missing_words"]))
        messages += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": "Fix this and answer again with JSON only: " + "; ".join(problem or ["no items given"])}]
    return {"checklist": checklist, "questions": [as_question(e) for e in flatten(checklist)], "attempts": attempts, **result}


# v5: flat items; details of the same action/object stay in one item, joined by em dashes. Split only when needed.
CHECKLIST_SYSTEM_V5 = (
    "You turn a web task into a short checklist of what must be true for the task to be done correctly. A verifier "
    "will check each item against the agent's recorded run. Rules: "
    "(1) Prefer few items. Make a separate item only for a condition that must be checked on its own and is not "
    "implied by another item; split only when needed. "
    "(2) Each item is a short phrase, not a question. Details of the same action or object (where, which value, which "
    "title, which constraint) stay in that item, separated by em dashes, like 'action — detail — detail'. Never split "
    "a name, a value or quoted text. "
    "(3) Keep the task's own key words exactly as written (names, values, quoted text, the action verb); do not "
    "paraphrase the action or change what is asked. "
    "(4) If the task asks for information, the item is about the agent's answer, with its constraints as details. "
    "(5) Include a navigation or intermediate step only if the task explicitly asks for it. "
    "(6) If the task has alternatives (do X if A, otherwise Y), write one item that covers the correct branch. "
    "(7) Use only what the task says: add no requirements and refer to no details that are not in the task. "
    "(8) For each item give 'from': the exact words copied from the task that it is based on. "
    'Answer with JSON only: {"checklist": [{"item": "...", "from": ["..."]}]}'
)
MAX_ITEM_WORDS_V5 = 15


def as_question_v5(item: str) -> str:
    """Fixed template for Jev; GPT's wording never becomes the question."""
    return f"Requirement: {item}. Did the agent's run satisfy this requirement?"


def extract_checklist_v5(task: str, model: str) -> dict:
    messages = [{"role": "system", "content": CHECKLIST_SYSTEM_V5}, {"role": "user", "content": f"TASK:\n{task}"}]
    attempts, items, result = 0, [], {}
    for attempts in range(1, 3):
        reply = _chat(model, messages)
        try:
            items = [{"item": str(i["item"]).strip(), "from": [str(s) for s in i.get("from", [])]}
                     for i in json.loads(reply)["checklist"] if str(i.get("item", "")).strip()]
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
            items = []
        result = check_checklist(task, [{"check": i["item"], "from": i["from"]} for i in items], 10**6, loose=True)
        result["too_long"] = [i["item"] for i in items if item_words(i["item"].replace("—", " ")) > MAX_ITEM_WORDS_V5]
        result["ok"] = result["ok"] and not result["too_long"]
        if result["ok"]:
            break
        problem = []
        if result["not_spans"]:
            problem.append("these 'from' entries are not exact words of the task: " + json.dumps(result["not_spans"]))
        if result["too_long"]:
            problem.append(f"these items have more than {MAX_ITEM_WORDS_V5} words outside quoted text: " + json.dumps(result["too_long"]))
        if result["coverage"] < MIN_COVERAGE:
            problem.append("these task words are not in any 'from' entry; cite them or cover them in an item: "
                           + json.dumps(result["missing_words"]))
        messages += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": "Fix this and answer again with JSON only: " + "; ".join(problem or ["no items given"])}]
    return {"checklist": items, "questions": [as_question_v5(i["item"]) for i in items], "attempts": attempts, **result}


# v6: balance between v4 (too split) and v5 (too merged). Adds two published practices:
# a short analysis before the checklist and at most ~5 key items (Web-Shepherd, 2025), and independent,
# non-overlapping criteria anchored to the task (Universal Verifier, 2026).
CHECKLIST_SYSTEM_V6 = (
    "You write the checklist of key requirements that a verifier will check in an agent's recorded run of a web task. "
    "First write 'analysis': one to three sentences on what the task requires and which conditions must be checked "
    "separately. Then write the checklist. Rules: "
    "(1) Balance: usually 1 to 5 items; more only when the task explicitly lists more steps. Separate results or "
    "answers the task asks for are separate items. Details of the same action or answer stay in one item. "
    "(2) Each item is a short phrase, not a question: the main point, then at most 3 details separated by em dashes, "
    "like 'main point — detail — detail'. If a condition has more than 3 details, split it by meaning into several items. "
    "Never split a name, a value or quoted text. "
    "(3) Items are independent and do not overlap: each can be checked on its own and none is implied by another. "
    "(4) Keep the task's own key words exactly as written (names, values, quoted text, the action verb); do not "
    "paraphrase the action or change what is asked. "
    "(5) Include a navigation or intermediate step only if the task explicitly asks for it. "
    "(6) If the task has alternatives (do X if A, otherwise Y), write one item that covers the correct branch. "
    "(7) Use only what the task says: add no requirements and refer to no details that are not in the task. "
    "(8) For each item give 'from': the exact words copied from the task that it is based on. "
    'Answer with JSON only: {"analysis": "...", "checklist": [{"item": "...", "from": ["..."]}]}'
)
MAX_DETAILS_V6 = 3
MAX_ITEM_WORDS_V6 = 15        # items without em dashes: quoted values do not count (long product names)
MAX_CHAINED_WORDS_V6 = 22     # items with em dashes: every word counts, quoted text included
FILLER_V6 = FILLER | {"answer", "using", "help", "information"}


def item_problems_v6(item: str) -> list[str]:
    details = item.count("—")
    if details > MAX_DETAILS_V6:
        return [f"more than {MAX_DETAILS_V6} em-dash details"]
    if details and len(item.replace("—", " ").split()) > MAX_CHAINED_WORDS_V6:
        return [f"more than {MAX_CHAINED_WORDS_V6} words"]
    if not details and item_words(item) > MAX_ITEM_WORDS_V6:
        return [f"more than {MAX_ITEM_WORDS_V6} words outside quoted text"]
    return []


def extract_checklist_v6(task: str, model: str) -> dict:
    messages = [{"role": "system", "content": CHECKLIST_SYSTEM_V6}, {"role": "user", "content": f"TASK:\n{task}"}]
    attempts, items, analysis, result = 0, [], "", {}
    for attempts in range(1, 3):
        reply = _chat(model, messages)
        try:
            data = json.loads(reply)
            analysis = str(data.get("analysis", "")).strip()
            items = [{"item": str(i["item"]).strip(), "from": [str(s) for s in i.get("from", [])]}
                     for i in data["checklist"] if str(i.get("item", "")).strip()]
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
            items = []
        result = check_checklist(task, [{"check": i["item"], "from": i["from"]} for i in items], 10**6, loose=True)
        filler_free = [w for w in result["missing_words"] if w not in FILLER_V6]
        words = [w for w in content_words(task) if w not in FILLER_V6]
        result["missing_words"] = filler_free
        result["coverage"] = 1 - sum(w in set(filler_free) for w in words) / len(words) if words else 1.0
        result["too_long"] = [f"{i['item']} ({p[0]})" for i in items if (p := item_problems_v6(i["item"]))]
        result["ok"] = bool(items) and not result["not_spans"] and not result["too_long"] and result["coverage"] >= MIN_COVERAGE
        if result["ok"]:
            break
        problem = []
        if result["not_spans"]:
            problem.append("these 'from' entries are not exact words of the task: " + json.dumps(result["not_spans"]))
        if result["too_long"]:
            problem.append("these items break the length rules (split them by meaning): " + json.dumps(result["too_long"]))
        if result["coverage"] < MIN_COVERAGE:
            problem.append("these task words are not in any 'from' entry; cite them or cover them in an item: "
                           + json.dumps(result["missing_words"]))
        messages += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": "Fix this and answer again with JSON only: " + "; ".join(problem or ["no items given"])}]
    return {"analysis": analysis, "checklist": items, "questions": [as_question_v5(i["item"]) for i in items],
            "attempts": attempts, **result}


# v7 = v6 prompt + two code guards (no prompt change):
#  1. phantom guard: an item may use only content words from the task plus a few general action words;
#     otherwise one retry naming the words (Universal Verifier, 2026: "phantom criteria").
#  2. length rules only flag an item for the audit; they never force a retry (retries made the model cut
#     items into fragments in v6).
# Checklists are frozen in checklists_v7.jsonl: a (task, goal text) already there is never generated again.
ACTION_WORDS = set("""identify answer answers give provide tell state report use find confirm check name set count
whether value values field fields make made text""".split())


def phantom_words(task: str, item: str) -> list[str]:
    task_words = set(content_words(task))
    return sorted({w for w in content_words(item) if w not in task_words and w not in ACTION_WORDS})


def extract_checklist_v7(task: str, model: str) -> dict:
    messages = [{"role": "system", "content": CHECKLIST_SYSTEM_V6}, {"role": "user", "content": f"TASK:\n{task}"}]
    attempts, items, analysis, result = 0, [], "", {}
    for attempts in range(1, 3):
        reply = _chat(model, messages)
        try:
            data = json.loads(reply)
            analysis = str(data.get("analysis", "")).strip()
            items = [{"item": str(i["item"]).strip(), "from": [str(s) for s in i.get("from", [])]}
                     for i in data["checklist"] if str(i.get("item", "")).strip()]
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
            items = []
        result = check_checklist(task, [{"check": i["item"], "from": i["from"]} for i in items], 10**6, loose=True)
        words = [w for w in content_words(task) if w not in FILLER_V6]
        missing = [w for w in result["missing_words"] if w not in FILLER_V6]
        result["missing_words"] = missing
        result["coverage"] = 1 - sum(w in set(missing) for w in words) / len(words) if words else 1.0
        result["phantom"] = {i["item"]: p for i in items if (p := phantom_words(task, i["item"]))}
        result["length_flags"] = [f"{i['item']} ({p[0]})" for i in items if (p := item_problems_v6(i["item"]))]
        result.pop("too_long", None)
        result["ok"] = bool(items) and not result["not_spans"] and not result["phantom"] and result["coverage"] >= MIN_COVERAGE
        if result["ok"]:
            break
        problem = []
        if not items:
            problem.append("the checklist is empty")
        if result["phantom"]:
            problem.append("these items use words that are not in the task; use only what the task says and do not "
                           "add facts or answers: " + json.dumps(result["phantom"], ensure_ascii=False))
        if result["not_spans"]:
            problem.append("these 'from' entries are not exact words of the task: " + json.dumps(result["not_spans"]))
        if result["coverage"] < MIN_COVERAGE:
            problem.append("these task words are not in any 'from' entry; cite them or cover them in an item: "
                           + json.dumps(result["missing_words"]))
        messages += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": "Fix this and answer again with JSON only: " + "; ".join(problem)}]
    return {"analysis": analysis, "checklist": items, "questions": [as_question_v5(i["item"]) for i in items],
            "attempts": attempts, **result}


def checklists_v7(goals, path: Path, model: str, workers: int = 6) -> dict[tuple[str, str], dict]:
    """goals: iterable of (task id, task text). Frozen: a (task, text) already in `path` is never generated again."""
    from concurrent.futures import ThreadPoolExecutor
    frozen = by_goal(read_jsonl(path))
    todo = sorted({g for g in goals if g not in frozen})
    if todo:
        if not os.environ.get("OPENAI_API_KEY"):
            sys.exit("OPENAI_API_KEY is not set. Put it in decision-model-verifier/.env (never in chat).")
        with ThreadPoolExecutor(workers) as pool, open_append(path) as stream:
            for (t, text), row in zip(todo, pool.map(lambda g: extract_checklist_v7(g[1], model), todo)):
                frozen[(t, text)] = {"task": t, "model": model, "task_text": text, **row}
                stream.write(json.dumps(frozen[(t, text)], ensure_ascii=False) + "\n")
                stream.flush()
    return frozen
