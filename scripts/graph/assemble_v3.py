"""main_v2.tex = preamble (midterm title) + main body (v2_main.tex, example graph swapped in for the system figure)
+ condensed appendix (v3_appendix.tex; floats copied verbatim from main.tex by label) + Settings..Prompts..Code."""
import collections
import re
import sys

src, body_p, app_p, out = sys.argv[1:5]
S = open(src, encoding="utf-8").read()
L = S.split("\n")
B = open(body_p, encoding="utf-8").read().rstrip("\n")
A = open(app_p, encoding="utf-8").read()


def r(a, b):
    return "\n".join(L[a - 1:b])


def float_block(label):
    for m in re.finditer(r"\\begin\{((?:table|figure)\*?)\}.*?\\end\{\1\}", S, flags=re.S):
        if "\\label{" + label + "}" in m.group(0):
            return m.group(0)
    raise KeyError(label)


def onecol(t):
    return t.replace("width=\\columnwidth]", "width=0.6\\textwidth]").replace(
        "\\resizebox{\\columnwidth}{!}", "\\resizebox{0.7\\textwidth}{!}")


# preamble with the midterm title
pre = r(1, 52).replace(
    "\\icmltitle{Decision Models as Verifiers for Web Agents:\\\\\nShort Records, Run Graphs, and Checklists for Success, Side Effects, and Looping}",
    "\\icmltitle{EVAT: Evidence-Based Verification of Browser-Agent Trajectories}").replace(
    "\\icmltitlerunning{Decision Models as Verifiers for Web Agents}",
    "\\icmltitlerunning{EVAT: Evidence-Based Verification of Browser-Agent Trajectories}")
assert "EVAT: Evidence-Based" in pre and "Short Records, Run Graphs, and Checklists" not in pre

# main body: example graph in, system figure out
sysfig = float_block("fig:system")
assert B.count(sysfig) == 1
B = B.replace(sysfig, float_block("fig:example"))
old = "The verifier never sees the human labels, the environment reward, the termination flags, or the agent's reasoning. Figure~\\ref{fig:system} shows the whole system."
assert B.count(old) == 1
B = B.replace(old, "The verifier never sees the human labels, the environment reward, the termination flags, or the agent's reasoning. Figure~\\ref{fig:system} in the appendix shows the whole system, and Figure~\\ref{fig:example} shows one run as the graph verifier sees it.")
old = "we fixed this, re-froze on development data, and report the re-scored run (Appendix~\\ref{sec:goalfix})."
assert B.count(old) == 1
B = B.replace(old, old + "\n\n\\paragraph{A worked example.} Figure~\\ref{fig:example} shows a real development run (WebArena task 583, the Qwen2.5-VL agent) that asks for a new forum with a given name, description, and sidebar. The agent fills three fields, clicks ``Create forum'' (C1) with no effect on the page content, fills a Title field the task does not mention, and clicks again (C2), which creates the forum; code marks C2 as a repeat of C1 on the same page, so the two form one event. The annotators marked a success with a side effect and no loop. The frozen verifier agrees on success (lowest of four requirements 0.88, above its cut of 0.23) and on looping (0.43, below 0.885), but misses the side effect: both commits look needed and harmless to Jev (harm 0.11 and 0.24), and the run's side effect score of 0.65, mostly from the whole-run question, stays below the cut of 0.85.")

# appendix
def fill(m):
    kind, arg = m.group(1), m.group(2)
    if kind == "FLOAT":
        return onecol(float_block(arg))
    a, b = map(int, arg.split("-"))
    return onecol(r(a, b))


A = re.sub(r"%%(FLOAT|RAW):([^%]+)%%", fill, A)
tail = "\n".join(L[L.index("\\section{Settings}"):])
tail = tail.replace("\\end{document}", r(1141, 1164) + "\n\n\\end{document}")
tail = tail.replace("Tables~\\ref{tab:graphtest}--\\ref{tab:domainbest}", "the graph tables in the appendix")

doc = "\n\n".join([pre, B, r(1166, 1180), r(1182, 1183), "\\newpage\n\\appendix\n\\onecolumn", A.rstrip("\n"), tail]) + "\n"
open(out, "w", encoding="utf-8", newline="").write(doc)

labels = collections.Counter(re.findall(r"\\label\{([^}]+)\}", doc))
refs = set(re.findall(r"\\(?:ref|cref|autoref)\{([^}]+)\}", doc))
print("duplicate labels:", [k for k, v in labels.items() if v > 1])
print("refs without label:", sorted(refs - set(labels)))
print("main.tex labels not in output:", sorted(set(re.findall(r"\\label\{([^}]+)\}", S)) - set(labels)))
