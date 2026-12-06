import os
import re
import sys

os.chdir(sys.argv[1])
t = open("main.tex", encoding="utf-8").read()
bib = open("references.bib", encoding="utf-8").read()
keys = set(re.findall(r"@\w+\{([^,]+),", bib))
cites = {k.strip() for g in re.findall(r"\\cite\w*\{([^}]+)\}", t) for k in g.split(",")}
print("missing cites", cites - keys)
labels = set(re.findall(r"\\label\{([^}]+)\}", t))
refs = set(re.findall(r"\\ref\{([^}]+)\}", t))
print("missing labels", refs - labels, "| unused", labels - refs)
for f in re.findall(r"\\(?:includegraphics(?:\[[^\]]*\])?|input)\{([^}]+)\}", t):
    print(f, os.path.exists(f))
for env in ["table", "table*", "figure", "figure*", "tabular", "itemize", "enumerate", "prompt", "verbatim"]:
    b = t.count("\\begin{%s}" % env)
    e = t.count("\\end{%s}" % env)
    if b != e:
        print("UNBALANCED", env, b, e)
body = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", "", t, flags=re.S)
body = re.sub(r"\\[{}%$&#_]", "", body)
print("brace balance", body.count("{") - body.count("}"))
print("dollar even", len(re.findall(r"(?<!\\)\$", t)) % 2 == 0)
for i, line in enumerate(t.split("\n"), 1):
    if re.search(r"[\u2013\u2014\u2212\u00d7\u2265\u2264]", line):
        print("unicode line", i)
    if re.search(r"(?<!\\)%", line) and not line.lstrip().startswith("%") and not line.rstrip().endswith("{%"):
        print("stray % line", i, line[:60])
for m in re.finditer(r"\\begin\{tabular\}\{([^}]*(?:\{[^}]*\}[^}]*)*)\}(.*?)\\end\{tabular\}", t, re.S):
    spec = re.sub(r"p\{[^}]*\}", "l", m.group(1))
    ncol = len(re.findall(r"[lrc]", spec))
    for row in m.group(2).split("\\\\"):
        if "multicolumn" in row or "&" not in row:
            continue
        n = len(re.findall(r"(?<!\\)&", row)) + 1
        if n != ncol:
            print("col mismatch", ncol, n, row.strip()[:60])
