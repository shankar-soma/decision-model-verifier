import sys
p=sys.argv[1]; s=open(p,encoding="utf-8").read()
R=[
("The released GPT-4o judge is 2.6 points higher, $-2.6$ [$-7.0$, $+1.6$]","The released GPT-4o judge is 2.7 points higher in F1 (paired estimate $-2.6$ [$-7.0$, $+1.6$])"),
("makes it the strongest side effect detector we tested","gives the highest side effect F1 we measured"),
("checklists in the style of the Universal Verifier ranked runs no better than the record;","checklists in the style of the Universal Verifier never beat the record with an interval above zero;"),
("task change contracts made Jev flag correct required changes (AUROC $-0.031$ [$-0.046$, $-0.017$]);","task change contracts made Jev flag correct required changes (AUROC $-0.031$ [$-0.046$, $-0.017$] against the same text without a contract);"),
("looping is the maximum over confirmed segments.","looping is the maximum over confirmed segments, or a whole-run loop answer when no detector fires."),
("and keep each design that does not pay for itself out of the main result.","and report every richer design against the cheapest one that works."),
]
for a,b in R:
    assert s.count(a)==1,a[:50]; s=s.replace(a,b)
open(p,"w",encoding="utf-8",newline="").write(s); print("ok")
