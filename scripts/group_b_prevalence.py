"""How many runs do the record and graph text bugs touch? (reliability audit M7-M10; free, no model calls)

The code is left as it is, because changing how the record is built changes the text every saved answer was given.
This measures each bug instead:
  M7  page identity uses the path without the host, so pages on different sites with the same path are merged and a
      page with the final page's path is dropped from the earlier pages.
  M8  a field value is cut at its first comma ("'Boston, MA'" becomes "'Boston"), so a change to the part after the
      comma is invisible.
  M9  when a run has more than 12 changes, the listed ones are renumbered but "same action as C<n>" keeps the old number.
  M10 a requirement span can drop a negation or a number from the task ("do not delete X" -> "delete X").
The counts for test M7 and M8 come from the graphs and are estimates; the dev rows of the "Dev, exact" lines are exact.

Dev is measured exactly: the dev trajectories are local, so the record is rebuilt with M8's value parsing fixed and
compared with the text Stage 1 sent. Test trajectories are not kept, so test is measured from the saved graphs, which
keep every page's lines and the full change list built by the same code.

Usage: python scripts/group_b_prevalence.py --cleaned <cleaned trajectories folder>
Writes results/group_b_prevalence.json and .txt.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verifier import changes as C  # noqa: E402
from verifier import records as R  # noqa: E402
from verifier.data import find_files, official, read_jsonl  # noqa: E402
from verifier.trajectory import parse_ax_nodes  # noqa: E402

LABELS = {"success": "trajectory_success", "side": "trajectory_side_effect", "loop": "trajectory_looping"}
NEGATION = re.compile(r"\b(not|never|no|without|except|avoid|don't|do not|doesn't|didn't|nothing|none)\b", re.I)



def field_value(raw_line: str) -> str:
    """The value attribute with its quotes, read up to the matching closing quote (the fix for M8)."""
    rest = raw_line.partition(" value=")[2]
    if not rest:
        return ""
    if rest[0] in "'\"":
        quote, i = rest[0], 1
        while i < len(rest):
            if rest[i] == "\\":
                i += 2
                continue
            if rest[i] == quote:
                return rest[:i + 1]
            i += 1
        return rest
    return rest.split(",")[0]


def fixed_page_lines(tree: str) -> list[str]:
    nodes, _ = parse_ax_nodes(tree)
    lines = []
    for node in nodes:
        role, name = node["role"], node["name"]
        value = field_value(node["raw_line"]) if " value=" in node["raw_line"] else ""
        if value:
            lines.append(f"[{role} {name}] = {value}")
        elif role in {"checkbox", "radio"} and "checked='true'" in node["raw_line"]:
            lines.append(f"[{role} {name}] checked")
        elif role == "StaticText" and name:
            lines.append(name)
        elif role in C.LINE_ROLES | {"heading"} and name:
            lines.append(f"[{role}] {name}")
    return lines


def fixed_page_digest(tree: str) -> str:
    nodes, _ = parse_ax_nodes(tree)
    lines, seen = [], set()
    for node in nodes:
        role, name = node["role"], node["name"]
        value = field_value(node["raw_line"]) if " value=" in node["raw_line"] else ""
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
        key = text.removeprefix("[heading] ")
        if text and key not in seen:
            lines.append(text)
            seen.add(key)
    return "\n".join(lines)


def truncated(line: str) -> bool:
    """A value line whose quoted value was cut at a comma: it opens a quote and never closes it."""
    _, sep, value = line.partition("] = ")
    return bool(sep) and value[:1] in "'\"" and (len(value) < 2 or value[-1] != value[0])


def m7(urls: list[str]) -> tuple[bool, bool]:
    """(two sites share a path, an earlier page shares the final page's path but not its site)"""
    by_path: dict[str, set] = {}
    for u in urls:
        if u:
            by_path.setdefault(R.short_url(u), set()).add(urlsplit(u).netloc)
    final = urls[-1] if urls else ""
    shared = any(len(hosts) > 1 for hosts in by_path.values())
    hidden = bool(final) and any(R.short_url(u) == R.short_url(final) and urlsplit(u).netloc != urlsplit(final).netloc
                                 for u in urls[:-1] if u)
    return shared, hidden


def m9(changes: list[dict]) -> int:
    """Listed entries whose "same action as C<n>" points at the wrong displayed entry (or at one not listed)."""
    shown = C.listed(changes)
    if len(shown) == len(changes):
        return 0
    displayed = {id(c): i for i, c in enumerate(shown, 1)}
    wrong = 0
    for i, c in enumerate(shown, 1):
        if c.get("same_as"):
            target = changes[c["same_as"] - 1]
            if displayed.get(id(target)) != c["same_as"]:
                wrong += 1
    return wrong


def m10(goal: str, requirements: list[str]) -> list[str]:
    """The audit's case: a span that starts right after a negation it leaves out ("do not delete X" -> "delete X"),
    or one that sits right next to a one-character number it leaves out ("1 blocks" -> "blocks")."""
    task = goal.split("Input image")[0]
    low = task.lower()
    spans, covered = [], [False] * len(low)
    for r in requirements:
        r = r.strip()
        at = low.find(r.lower())
        if at >= 0 and r:
            spans.append((at, at + len(r), r))
            covered[at:at + len(r)] = [True] * len(r)
    bad = []
    for start, end, r in spans:
        before = low[max(0, start - 20):start]
        neg = list(NEGATION.finditer(before))
        if neg and len(before[neg[-1].end():].split()) <= 1 and not covered[start - len(before) + neg[-1].start()]:
            bad.append(f"{neg[-1].group()!r} dropped: {task[start - len(before) + neg[-1].start():end].strip()!r} -> {r!r}")
        for m in (re.search(r"(?<![\w#.$])(\d)[ \t]+$", before), re.match(r"[ \t]+(\d)(?![\w.,])", low[end:end + 4])):
            if m:
                pos = (start - len(before) if m.re.pattern.startswith("(?<!") else end) + m.start(1)
                if not covered[pos]:
                    bad.append(f"number {m.group(1)!r} dropped next to {r!r}")
    return bad


def record_pages(steps: list[dict], page_key) -> list[int]:
    """The steps whose pages the record shows as earlier pages (records.render, record arm), under a page key."""
    last, seen = page_key(steps[-1].get("url")), {}
    for i, step in enumerate(steps[:-1]):
        url = page_key(step.get("url"))
        if url and url != last:
            seen[url] = i
    return sorted(seen.values())[-12:]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cleaned", type=Path, required=True, help="the downloaded AgentRewardBench cleaned/ folder")
    args = parser.parse_args()
    labels = {name: {**official("dev", col), **official("test", col)} for name, col in LABELS.items()}

    hits: dict[str, dict[str, set]] = {b: {"dev": set(), "test": set()} for b in
                                       ("M7 shared path", "M7 earlier page dropped", "M8 value cut", "M9 wrong reference",
                                        "M10 span drops a negation or number")}
    counts = {"M9 wrong references": 0, "M10 words left out": 0, "M10 examples": []}
    for split in ("dev", "test"):
        answers = json.loads((ROOT / "outputs" / "graph" / f"answers_{split}.json").read_text(encoding="utf-8"))
        for line in (ROOT / "outputs" / "graph" / f"graphs_{split}.jsonl").open(encoding="utf-8"):
            g = json.loads(line)
            key = tuple(g["key"].split("|"))
            urls = [s["url"] for s in sorted(g["states"], key=lambda s: s["i"])]  # one state per step
            shared, hidden = m7(urls)
            if shared:
                hits["M7 shared path"][split].add(key)
            if hidden:
                hits["M7 earlier page dropped"][split].add(key)
            if any(truncated(l) for s in g["states"] for l in s["lines"]):
                hits["M8 value cut"][split].add(key)
            wrong = m9(g["changes"])
            if wrong:
                hits["M9 wrong reference"][split].add(key)
                counts["M9 wrong references"] += wrong
            bad = m10(g["goal"], answers.get(g["key"], {}).get("requirements", []))
            if bad:
                hits["M10 span drops a negation or number"][split].add(key)
                counts["M10 words left out"] += len(bad)
                if len(counts["M10 examples"]) < 40 and all(e["requirement"] != bad[0] for e in counts["M10 examples"]):
                    counts["M10 examples"].append({"goal": g["goal"][:160], "requirement": bad[0]})

    # Dev, exact: rebuild the record with M8 fixed and compare with the text Stage 1 sent.
    saved = {tuple(r["key"]): r["text"] for r in read_jsonl(ROOT / "outputs" / "controls" / "record_texts_dev.jsonl")}
    files = find_files(args.cleaned)
    old_lines, old_digest = C.page_lines, R.page_digest
    changed_text, changed_changes, changed_evidence, m7_exact = set(), set(), set(), set()
    with_host = lambda u: (urlsplit(u).netloc + R.short_url(u)) if u else ""
    for key in official("dev"):
        data = json.loads(files[key].read_text(encoding="utf-8"))
        before = R.prepare(data)
        C.page_lines, R.page_digest = fixed_page_lines, fixed_page_digest
        try:
            after = R.prepare(data)
            text = R.render(after, "record")
        finally:
            C.page_lines, R.page_digest = old_lines, old_digest
        if text != saved[key]:
            changed_text.add(key)
        which = lambda cs: [(c["steps"], c["action"], c["visible"]) for c in cs]
        if which(before["changes"]) != which(after["changes"]):
            changed_changes.add(key)  # a change appears, disappears or turns visible/invisible
        elif [(c["appeared"], c["disappeared"]) for c in before["changes"]] != [(c["appeared"], c["disappeared"]) for c in after["changes"]]:
            changed_evidence.add(key)  # same changes, different quoted page text
        steps = data["steps"]
        if record_pages(steps, R.short_url) != record_pages(steps, with_host):
            m7_exact.add(key)

    out, lines = {"runs": {"dev": len(official("dev")), "test": len(official("test"))}, "bugs": {}, **counts}, []
    for bug, by_split in hits.items():
        row = {s: len(v) for s, v in by_split.items()}
        every = by_split["dev"] | by_split["test"]
        row["positives_among_affected"] = {lab: sum(labels[lab].get(k, 0) for k in every) for lab in LABELS}
        out["bugs"][bug] = row
        lines.append(f"{bug:44s} dev {row['dev']:4d}/{out['runs']['dev']}  test {row['test']:4d}/{out['runs']['test']}  "
                     f"positives among them: success {row['positives_among_affected']['success']}, "
                     f"side {row['positives_among_affected']['side']}, loop {row['positives_among_affected']['loop']}")
    out["dev_exact"] = {"M7_earlier_pages_change": len(m7_exact),
                        "M8_record_text_changes": len(changed_text), "M8_change_list_changes": len(changed_changes),
                        "M8_quoted_change_evidence_changes": len(changed_evidence),
                        "M8_side_positives_among_text_changes": sum(labels["side"].get(k, 0) for k in changed_text)}
    lines.append(f"Dev, exact (from the trajectories): with host-aware page keys the record's earlier pages change in "
                 f"{len(m7_exact)} of {len(official('dev'))} runs")
    lines.append(f"Dev, exact: with M8 fixed the record text changes in {len(changed_text)} runs "
                 f"({out['dev_exact']['M8_side_positives_among_text_changes']} side-effect positives); the list of changes "
                 f"changes in {len(changed_changes)}, the page text quoted under a change in {len(changed_evidence)}")
    lines.append(f"M9: {counts['M9 wrong references']} wrong references in total")
    lines.append(f"M10: {counts['M10 words left out']} spans drop an adjacent negation or number "
                 f"(the check flags the audit's 'Do not delete the draft' -> 'delete the draft')")
    for e in counts["M10 examples"]:
        lines.append(f"   goal: {e['goal']!r}\n      requirement: {e['requirement']!r}")
    print("\n".join(lines))
    (ROOT / "results" / "group_b_prevalence.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (ROOT / "results" / "group_b_prevalence.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
