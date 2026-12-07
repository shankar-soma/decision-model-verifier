"""Rebuild the graph text Jev read for "graph, whole-run, wording 1" and save it for the Qwen judge.

Run from a checkout of the surendra branch (it needs verifier/graph and outputs/graph), with no API key:
  python /path/to/scripts/graph_text.py dev  /path/to/data/graph_text_dev.jsonl.gz
  python /path/to/scripts/graph_text.py test /path/to/data/graph_text_test.jsonl.gz

Same calls, in the same order, as verifier.graph.stage.ask_stage. Before writing, it checks that every text is
byte-identical to the one Jev read, by recomputing the request id saved with Jev's answer.
"""
import gzip
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, ".")
os.environ.pop("OPENAI_API_KEY", None)  # everything must come from saved files; a cache miss stops the script

from verifier.data import read_jsonl
from verifier.graph.embed import Embedder
from verifier.graph.evidence import across_visits, run_facts
from verifier.graph.loops import _merge, all_action_texts, candidates, near_duplicates_semantic
from verifier.graph.questions import chunks, run_questions
from verifier.graph.render import render
from verifier.graph.requirements import by_goal, run_goal
from verifier.graph.stage import GRAPH_BUDGET_CHARS, QUESTIONS_PER_REQUEST, SHRINK
from verifier.models import JEV_MODEL
from verifier.requests import request_id

split, out = sys.argv[1], Path(sys.argv[2])
OUT = Path("outputs/graph")
plain = OUT / f"graphs_{split}.jsonl"
lines = plain.open(encoding="utf-8") if plain.exists() else gzip.open(f"{plain}.gz", "rt", encoding="utf-8")
graphs = [json.loads(line) for line in lines]
reqs = by_goal(read_jsonl(OUT / "requirements.jsonl"))
cache = OUT / "embeddings.jsonl"
if not cache.exists():
    cache.write_bytes(gzip.open(f"{cache}.gz").read())
vectors = Embedder(cache).vectors(sorted({t for g in graphs for t in all_action_texts(g)}))
read_by_jev = {r["id"] for r in read_jsonl(OUT / "jev_responses.jsonl") if r["arm"] == "graph" and r["qset"] == "ask_w0_p0"}

rows = []
for g in graphs:
    across, facts, loops = across_visits(g), run_facts(g), candidates(g)
    loops["c_semantic"] = near_duplicates_semantic(g, vectors)
    loops["any"] = _merge(loops["any"] + loops["c_semantic"])
    requirements = reqs[run_goal(g)]["requirements"]
    text = render(g, across, facts, {k: loops[k] for k in ("a", "b", "c")},
                  int(GRAPH_BUDGET_CHARS * SHRINK.get(g["key"], 1.0)), requirements)["text"]
    key = tuple(g["key"].split("|"))
    questions = chunks(run_questions(0, len(requirements), len(g["changes"]), len(across)), QUESTIONS_PER_REQUEST)[0]
    if request_id(JEV_MODEL, key, "graph", "ask_w0_p0", questions, text) not in read_by_jev:
        sys.exit(f"{g['key']}: rebuilt text differs from what Jev read")
    rows.append({"key": list(key), "text": text})

with gzip.open(out, "wt", encoding="utf-8") as stream:
    stream.writelines(json.dumps(r) + "\n" for r in rows)
print(f"{split}: {len(rows)} graph texts, all identical to what Jev read -> {out}")
