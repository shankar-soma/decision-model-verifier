p = "system.tex"
s = open(p, encoding="utf-8").read()
s = s.replace("  out/.style=", "  scorebox/.style=").replace("\\node[out,", "\\node[scorebox,")
s = s.replace("  q/.style=", "  qbox/.style=").replace("\\node[q,", "\\node[qbox,")
s = s.replace("  comb/.style=", "  rulebox/.style=").replace("\\node[comb,", "\\node[rulebox,").replace("\\node[comb]", "\\node[rulebox]")
i = s.index("\\foreach")
j = s.index("\n", s.index("\n", i) + 1)
pairs = [("q1a", "c1a"), ("q1b", "c1b"), ("q2a", "c2a"), ("q2b", "c2b"), ("q2c", "c2c"), ("q2d", "c2d")]
s = s[:i] + "\n".join(f"\\draw[flow] ({a}.east) -- ({b}.west);" for a, b in pairs) + s[j:]
open(p, "w", encoding="utf-8").write(s)
print("ok")
