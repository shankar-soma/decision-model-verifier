import re
import sys

p = sys.argv[1]
s = open(p, encoding="utf-8").read()
n0 = len(re.findall(r"(?<!truncated )raw input", s))
s = re.sub(r"(?<!truncated )raw input", "truncated raw input", s)
s = s.replace("Jev & raw & ", "Jev & truncated raw & ").replace("Qwen3.8-27B & raw & ", "Qwen3.8-27B & truncated raw & ")
s = s.replace("\\emph{truncated raw input} has the task", "\\emph{truncated raw input} has the task")
open(p, "w", encoding="utf-8").write(s)
print("replaced", n0)
