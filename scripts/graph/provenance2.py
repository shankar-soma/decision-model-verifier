import json, sys, re, collections
import numpy as np
from pathlib import Path
from scipy.stats import rankdata
sys.path.insert(0,".")
exec(open("scripts/graph/provenance.py").read().split("rows_all = {}")[0])
from verifier.runner import worst_change
from verifier.data import read_jsonl, ROOT
rep={}
for r in read_jsonl(ROOT/"results/main/jev_responses.jsonl"):
    if r["arm"]=="record" and r["qset"]=="full": rep["|".join(r["key"])]=r["values"]
for split in ("dev","test"):
    G={json.loads(l)["key"]:json.loads(l) for l in (OUT/f"graphs_{split}.jsonl").open(encoding="utf-8")}
    A=json.load(open(OUT/f"answers_{split}.json"))
    d=official(split,"trajectory_side_effect"); keys=list(d); names=["|".join(k) for k in keys]; y=np.array([d[k] for k in keys])
    inv=[];harm=[];harm_inv=[];rec=[]
    for n in names:
        g=G[n]; task=set(words(g["goal"])); seen=set(); typed=[]
        for e in g["edges"]:
            seen|=set(words(" ".join(g["states"][e["src"]]["lines"])))
            if e["type"] in ("fill","type","select_option") and e.get("entered"):
                v=e["entered"][1] if len(e["entered"])>1 else ""
                typed.append((e["step"],source(v,task,seen)))
        ch=g["changes"]; h=[A[n]["wordings"][0][f"harm_{i}"] for i in range(1,len(ch)+1)]
        # per commit: was an invented value typed since the previous commit?
        steps=[c["steps"][0] for c in ch]; prev=-1; hi=[]
        for i,s in enumerate(steps):
            hi.append(any(st=="invented" and prev<st_step<s for st_step,st in typed)); prev=s
        inv.append(float(any(hi))); harm.append(max(h,default=0.0))
        harm_inv.append(max([x+(0.5 if f else 0) for x,f in zip(h,hi)],default=0.0))
        rec.append(worst_change(rep[n]))
    inv,harm,harm_inv,rec=map(np.array,(inv,harm,harm_inv,rec))
    rank=lambda x: rankdata(x)/len(x)
    print(split, {"harm w1": round(_auroc(harm,y),3), "invented before a commit": round(_auroc(inv,y),3),
       "harm w1 + 0.5 if invented value before that commit": round(_auroc(harm_inv,y),3),
       "rank avg(harm, invented)": round(_auroc(rank(harm)+rank(inv),y),3),
       "record per-change": round(_auroc(rec,y),3), "record + 0.5 invented": round(_auroc(rec+0.5*inv,y),3)})
