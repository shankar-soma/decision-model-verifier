"""Builds main_v2.tex: new claim-first main body + every moved block of main.tex copied verbatim into the appendix."""
import collections
import re
import sys

src, body, out = sys.argv[1:4]
L = open(src, encoding="utf-8").read().split("\n")
B = open(body, encoding="utf-8").read().rstrip("\n")


def r(a, b):  # 1-indexed inclusive line range of main.tex
    return "\n".join(L[a - 1:b])


assert L[30].startswith(r"\icmltitle{") and L[1188] == r"\section{Settings}" and L[-2] == r"\end{document}" or L[-1] == r"\end{document}"
pre = r(1, 52).replace(
    "\\icmltitle{Decision Models as Verifiers for Web Agents:\\\\\nShort Records, Run Graphs, and Checklists for Success, Side Effects, and Looping}",
    "\\icmltitle{EVAT: Evidence-Based Verification of Browser-Agent Trajectories}").replace(
    "\\icmltitlerunning{Decision Models as Verifiers for Web Agents}",
    "\\icmltitlerunning{EVAT: Evidence-Based Verification of Browser-Agent Trajectories}")
assert "EVAT: Evidence-Based" in pre

app = [
    "\\section{Use of the Test Split and Protocol}\n\\label{app:protocol}",
    r(77, 79), r(230, 244), r(249, 253), r(255, 273), r(275, 278), r(280, 281), r(288, 305),
    "\\section{Stage 1 Details}\n\\label{app:stage1}",
    r(113, 123), r(134, 139), r(141, 148),
    "\\subsection{Paired Tests and Cost}", r(408, 451), r(480, 498), r(500, 592),
    "\\section{Graph Verifier Details}\n\\label{app:graph}",
    r(153, 185), r(630, 685),
    "\\subsection{All Test Variants}\nFigure~\\ref{fig:graphtest} and Table~\\ref{tab:graphtest} give every pre-specified graph variant on test after the goal fix; Table~\\ref{tab:graphmain} in the main text keeps the frozen variants.",
    r(709, 754), r(756, 783),
    "\\section{False Accept Details}\n\\label{app:fasr}",
    r(597, 597), r(601, 601), r(610, 628),
    "\\section{Exploratory Follow-Ups}\n\\label{app:explore}",
    r(187, 223), (r(785, 1001) + "\n" + r(1019, 1074)).replace("\\subsection{Exploratory Follow-Ups}", "\\subsection{Results of the Follow-Ups}", 1),
    "\\section{Discussion and Failure Analysis}\n\\label{app:discussion}",
    r(1078, 1115),
    "\\section{Cost Details}\n\\label{app:cost}",
    r(307, 308), r(337, 337), r(346, 365),
]
appendix = "\n\n".join(app)
appendix = appendix.replace("width=\\columnwidth]", "width=0.6\\textwidth]").replace("\\resizebox{\\columnwidth}{!}", "\\resizebox{0.7\\textwidth}{!}")

tail = "\n".join(L[1188:])  # from \section{Settings} to the end
tail = tail.replace("\\end{document}", r(1141, 1164) + "\n\n\\end{document}")

doc = "\n\n".join([pre, B, r(1166, 1180), r(1182, 1183), "\\newpage\n\\appendix\n\\onecolumn", appendix, tail]) + "\n"
open(out, "w", encoding="utf-8", newline="").write(doc)

labels = collections.Counter(re.findall(r"\\label\{([^}]+)\}", doc))
refs = set(re.findall(r"\\(?:ref|cref|autoref)\{([^}]+)\}", doc))
print("duplicate labels:", [k for k, v in labels.items() if v > 1])
print("refs without label:", sorted(refs - set(labels)))
old = set(re.findall(r"\\label\{([^}]+)\}", "\n".join(L)))
print("labels of main.tex missing in v2:", sorted(old - set(labels)))
