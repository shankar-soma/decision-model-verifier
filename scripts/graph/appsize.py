import re
import sys

s = open(sys.argv[1], encoding="utf-8").read()
a = s[s.index(r"\appendix"):]
parts = re.split(r"(?=\\(?:section|subsection)\{)", a)
tot_w = tot_f = 0
for p in parts:
    head = re.match(r"\\(section|subsection)\{([^}]*)\}", p)
    name = (("  " if head and head.group(1) == "subsection" else "") + head.group(2)) if head else "(start)"
    floats = re.findall(r"\\begin\{((?:table|figure)\*?)\}", p)
    rows = len(re.findall(r"\\\\\s*$", p, flags=re.M))
    text = re.sub(r"\\begin\{((?:table|figure)\*?)\}.*?\\end\{\1\}", "", p, flags=re.S)
    w = len(re.findall(r"[A-Za-z0-9][\w.,'-]*", re.sub(r"\\[a-zA-Z]+\*?", " ", text)))
    tot_w += w; tot_f += len(floats)
    print(f"{name[:55]:55s} words {w:5d}  floats {len(floats):2d}  rows {rows:3d}")
print("total words", tot_w, "floats", tot_f)
