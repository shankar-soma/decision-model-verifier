import sys

p = sys.argv[1]
s = open(p, encoding="utf-8").read()
old = "\\icmltitle{Decision Models as Cheap Verifiers for Web Agents:\\\\\nA Cost--Accuracy Study of Short Records, Run Graphs, and Free Rules}"
new = "\\icmltitle{EVAT: Evidence-Based Verification of Browser-Agent Trajectories}"
assert s.count(old) == 1
s = s.replace(old, new)
old_run = "\\icmltitlerunning{Decision Models as Verifiers for Web Agents}"
assert s.count(old_run) == 1
s = s.replace(old_run, "\\icmltitlerunning{EVAT: Evidence-Based Verification of Browser-Agent Trajectories}")
open(p, "w", encoding="utf-8", newline="").write(s)
print("ok")
