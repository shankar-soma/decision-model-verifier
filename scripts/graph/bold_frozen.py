p = "main.tex"
s = open(p, encoding="utf-8").read()
rows = [
    " & Graph, per-requirement min* & 70.1 & 72.2 & 71.1 & .893 & ",
    " & Main: harm $\\times$ (1 $-$ need) + whole-run* & 26.1 & 25.0 & 25.5 & .684 & ",
    " & Main, wording 1 only* & 81.2 & 96.6 & 88.2 & .927 & ",
]
for r in rows:
    i = s.index(r)
    j = s.index("\\\\", i)
    cells = s[i:j].split(" & ")
    new = " & ".join([cells[0]] + ["\\textbf{" + c.strip() + "}" for c in cells[1:]]) + " "
    s = s[:i] + new + s[j:]
    print(new)
open(p, "w", encoding="utf-8").write(s)
