"""Turn a render_v2 text into a JSON state with the same content (format-only change)."""
import re

STEP = re.compile(r"^(\d+)\. (?:★ (W\d+) )?\[([A-Z]+)\] (.*)$")
PAGE = re.compile(r"^\[([A-Z]+)\] (.*)$")
DETAIL_KEYS = {"form values on the page when submitted": "form_values_when_submitted",
               "where the typed values came from": "where_typed_values_came_from",
               "page now shows": "page_now_shows", "result": "result"}
HEADS = [("TASK", "TASK: "), ("REQUIREMENTS", "\nREQUIREMENTS ("),
         ("AGENT_FINAL_MESSAGE", "\nAGENT'S FINAL MESSAGE"), ("WRITES", "\nWRITES")]


def to_json(text: str) -> dict:
    head, rest = text.split("\n## PAGES", 1)
    pages_part, rest = rest.split("\n## TIMELINE\n", 1)
    timeline_part, final_part = rest.split("\n## FINAL PAGE ", 1)
    pos = sorted((head.find(h), n, h) for n, h in HEADS if head.find(h) >= 0)
    parts = {n: head[a + len(h):(pos[k + 1][0] if k + 1 < len(pos) else len(head))].strip("\n")
             for k, (a, n, h) in enumerate(pos)}
    out = {"TASK": parts["TASK"].strip()}
    if "REQUIREMENTS" in parts:
        chunks = re.split(r"(?m)^(R\d+)\. ", parts["REQUIREMENTS"])
        out["REQUIREMENTS"] = {chunks[i]: chunks[i + 1].strip() for i in range(1, len(chunks) - 1, 2)}
    if "AGENT_FINAL_MESSAGE" in parts:
        out["AGENT_FINAL_MESSAGE"] = {"note": "a claim, not verified",
                                      "text": parts["AGENT_FINAL_MESSAGE"].split(": ", 1)[1].strip()}
    if "WRITES" in parts:
        ws = {m.group(1): {"step": int(m.group(2)), "action": m.group(3), "page": m.group(4)}
              for m in re.finditer(r"^(W\d+) = step (\d+): (.*) on page \[([A-Z]+)\]$", parts["WRITES"], re.M)}
        out["WRITES"] = ({"note": "actions that can change the site; details at their step in the TIMELINE", **ws}
                         if ws else {"note": parts["WRITES"].strip()})
    from verifier.graph.render_v2 import letter
    pages, cur = {}, None
    for line in pages_part.split("\n")[1:]:
        m = PAGE.match(line)
        if m and m.group(1) == letter(len(pages)):  # page ids are assigned in order A, B, ...
            cur = m.group(1)
            pages[cur] = {"title_and_url": m.group(2), "content": []}
        elif cur is not None and line:
            pages[cur]["content"].append(line)
    out["PAGES"] = {"note": "each shown once, at its first visit; later visits list only what changed", **pages}
    steps = []
    for line in timeline_part.rstrip("\n").split("\n"):
        m = STEP.match(line)
        if m:
            s = {"step": int(m.group(1)), "page": m.group(3), "action": m.group(4)}
            if m.group(2):
                s["write"] = m.group(2)
            steps.append(s)
        elif line.startswith("   -> "):
            steps[-1]["navigation"] = line[6:]
        elif line.strip() and steps:
            k, _, v = line.strip().partition(": ")
            k = DETAIL_KEYS.get(k, k)
            steps[-1][k] = (steps[-1][k] + "\n" + v) if k in steps[-1] else v
    out["TIMELINE"] = steps
    fh, *flines = final_part.split("\n")
    m = re.match(r"\[([A-Z]+)\] (.*), in full$", fh)
    out["FINAL_PAGE"] = {"page": m.group(1), "url": m.group(2), "note": "in full",
                         "content": [l for l in flines if l]}
    return out
