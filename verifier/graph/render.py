"""Layer 3: render a graph as text for Jev (design choice 9), first version.

Fixed order:
  TASK                       (requirements are added in phase 4)
  AGENT'S CLAIM              final answer, labelled as a claim
  FINAL STATE                full
  EDGES                      every action, one line; commit edges also in full
  FLAGGED                    changes across visits, run facts, loop candidates
  STATES                     other distinct contents (L0), the only part that can be masked
Over budget, mask state contents largest first: (1) states nothing points to, then
(2) states pointed to by commit edges or compared visits (their change is already
written out in COMMIT EDGES / FLAGGED). Never cut: task, claim, final state, every
edge line, every commit block, every flag. If those alone overflow, the run is marked
overflow (never cut silently). `survival` checks every must-keep item is in the text.
"""
from __future__ import annotations

from typing import Any

from verifier.changes import describe
from verifier.records import clip, short_url


def _ids(states: list[dict], level: str, prefix: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for s in states:
        out.setdefault(s[level], f"{prefix}{len(out) + 1}")
    return out


def _edge_line(e: dict, states: list[dict], page: dict, content: dict) -> str:
    src = states[e["src"]]
    where = f"{page[src['l1']]}/{content[src['l0']]}"
    if e["dst"] is not None:
        dst = states[e["dst"]]
        where += f" -> {page[dst['l1']]}/{content[dst['l0']]}"
    target = f"  ({e['target'][0]} '{e['target'][1]}')" if e["target"] else ""
    error = f"  ERROR: {e['error'][:160]}" if e["error"] else ""
    kind = f"commit C{e['change'] + 1}" if e["kind"] == "commit" else e["kind"]
    return f"{e['step']}. [{kind}] {e['raw'][:200]}{target} | {where}{error}"


def flagged_lines(across: list[dict], facts: list[dict], loops: dict[str, list], page: dict, content: dict,
                  states: list[dict]) -> list[str]:
    out = []
    for m, x in enumerate(across, 1):
        a, b = states[x["first"]], states[x["last"]]
        out.append(f"V{m}: page {page[x['page']]} {short_url(x['url'])} changed between visits "
                   f"({x['visits']} visits; {content[a['l0']]} at state {x['first']} vs {content[b['l0']]} at state {x['last']}): "
                   f"appeared: {' / '.join(x['appeared']) or '-'}; gone: {' / '.join(x['gone']) or '-'}")
    for f in facts:
        if f["kind"] == "cart":
            out.append(f"cart count {f['before']} -> {f['after']} at state {f['at']}")
        else:
            out.append(f"message at state {f['at']}: {f['text']}")
    for name in ("a", "b", "c"):
        for first, last in loops.get(name, []):
            out.append(f"possible repetition ({name}): steps {first}-{last}")
    return out


def render(graph: dict[str, Any], across: list[dict], facts: list[dict], loops: dict[str, list],
           budget_chars: int | None = None, requirements: list[str] | None = None,
           req_title: str = "REQUIREMENTS (exact parts of the task)") -> dict[str, Any]:
    states, edges = graph["states"], graph["edges"]
    page, content = _ids(states, "l1", "P"), _ids(states, "l0", "S")  # C is for commit edges
    final = states[-1]
    answer = graph.get("answer")
    head = [f"TASK: {graph['goal'].strip()}"]
    if requirements:
        head.append(f"{req_title}:\n" +"\n".join(f"R{i}. {r}" for i, r in enumerate(requirements, 1)))
    head.append(f"AGENT'S CLAIM (final answer, not verified): {answer[:2000] if answer else '(none given)'}")
    final_block = (f"## FINAL STATE {page[final['l1']]}/{content[final['l0']]} {short_url(final['url'])}\n"
                   + "\n".join(final["lines"]))
    edge_lines = [_edge_line(e, states, page, content) for e in edges]
    commit_blocks = [describe(c, n, short_url) for n, c in enumerate(graph["changes"], 1)]
    flags = flagged_lines(across, facts, loops, page, content, states)
    # States something points to: commit edge ends, compared visits.
    pointed = {final["l0"]}
    for e in edges:
        if e["kind"] == "commit":
            pointed.add(states[e["src"]]["l0"])
            if e["dst"] is not None:
                pointed.add(states[e["dst"]]["l0"])
    for x in across:
        pointed.update({states[x["first"]]["l0"], states[x["last"]]["l0"]})
    blocks: dict[str, str] = {}
    for s in states:
        if s["l0"] == final["l0"] or s["l0"] in blocks:
            continue
        blocks[s["l0"]] = (f"--- {content[s['l0']]} (page {page[s['l1']]} {short_url(s['url'])}, first at state {s['i']})\n"
                           + "\n".join(s["lines"]))

    def assemble(masked: set[str]) -> str:
        shown = [blocks[k] if k not in masked else blocks[k].split("\n", 1)[0] + "\n(content masked)" for k in blocks]
        parts = ["\n".join(head), final_block,
                 "## EDGES (step. [kind] action | page/content before -> after)\n" + "\n".join(edge_lines),
                 "## COMMIT EDGES IN FULL (C1, C2, ...)\n" + ("\n".join(commit_blocks) or "(none)"),
                 "## FLAGGED (V = page changed between visits)\n" + ("\n".join(flags) or "(none)"),
                 "## STATES\n" + ("\n".join(shown) or "(no other states)")]
        return "\n\n".join(parts)

    full = assemble(set())
    text, masked = full, set()
    if budget_chars is not None and len(full) > budget_chars:
        order = sorted(blocks, key=lambda k: (k in pointed, -len(blocks[k])))
        for k in order:
            masked.add(k)
            text = assemble(masked)
            if len(text) <= budget_chars:
                break
    must_keep = head + [final_block] + edge_lines + commit_blocks + flags
    final_cut = False
    if budget_chars is not None and len(text) > budget_chars:
        # Last resort, only when everything else is already masked: cut the final page itself,
        # visibly (records.clip keeps its start and end and says how much was cut). The run is
        # marked final_cut so scoring lists it for human review.
        over = len(text) - budget_chars
        page_text = "\n".join(final["lines"])
        cut = clip(page_text, max(2000, len(page_text) - over - 200))
        text = text.replace(final_block, final_block.split("\n", 1)[0] + "\n[FINAL PAGE TOO LONG: CUT]\n" + cut, 1)
        must_keep.remove(final_block)
        final_cut = True
    survived = sum(item in text for item in must_keep)
    return {"text": text, "full_chars": len(full), "chars": len(text), "masked": len(masked),
            "maskable": sum(k not in pointed for k in blocks), "overflow": budget_chars is not None and len(text) > budget_chars,
            "final_cut": final_cut, "must_keep": len(must_keep), "survived": survived}
