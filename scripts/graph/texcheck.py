import re
import sys

s = open(sys.argv[1], encoding="utf-8").read()
labels = set(re.findall(r"\\label\{([^}]+)\}", s))
refs = set(re.findall(r"\\ref\{([^}]+)\}", s))
print("missing labels:", refs - labels)
cites = set(c.strip() for g in re.findall(r"\\cite[pt]?\{([^}]+)\}", s) for c in g.split(","))
bib = set(re.findall(r"@\w+\{([^,]+),", open(sys.argv[2], encoding="utf-8").read()))
print("missing cites:", cites - bib)
for env in ["table", "table*", "figure", "figure*", "itemize", "tabular", "prompt", "enumerate"]:
    b, e = s.count("\\begin{%s}" % env), s.count("\\end{%s}" % env)
    if b != e:
        print("unbalanced", env, b, e)
body = re.sub(r"\\[{}]", "", s)
print("brace balance", body.count("{") - body.count("}"))
# tabular column counts
for m in re.finditer(r"\\begin\{tabular\}\{([^}]*)\}(.*?)\\end\{tabular\}", s, re.S):
    spec = re.sub(r"p\{[^}]*\}", "p", m.group(1))
    n = len(re.findall(r"[lrcp]", spec))
    for row in m.group(2).split("\\\\"):
        row = re.sub(r"\\(toprule|midrule|bottomrule|cmidrule\([^)]*\)\{[^}]*\}|cmidrule\{[^}]*\})", "", row).strip()
        if not row or row.startswith("%"):
            continue
        cells = 1 + len(re.findall(r"(?<!\\)&", row))
        mc = re.findall(r"\\multicolumn\{(\d+)\}", row)
        cells += sum(int(x) - 1 for x in mc)
        if cells != n:
            print(f"cols {cells} != {n}:", row[:90].replace("\n", " "))
