"""Free audit of the graph verifier from saved files only (no network: stops if anything would need a call).
  replay  rebuild the exact phase 4 Jev requests (render + questions) from the saved graphs, goal-keyed
          requirements and cached embeddings; check every request id is in the Jev cache and that
          answers_<split>.json holds exactly those cached answers.
  goals   check each run's requirements came from its own goal text.
  rescore recompute the frozen test variants from answers_test.json and compare with test_report_graph.json.
Run from the repo root: python <this file> {replay|goals|rescore}
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, ".")
import numpy as np

from verifier.data import read_jsonl
from verifier.graph import stage
from verifier.graph.evidence import across_visits, run_facts
from verifier.graph.loops import _merge, action_text, all_action_texts, candidates, near_duplicates_semantic, segment_text
from verifier.graph.questions import LOOP_SEGMENT, WORDINGS, chunks, run_questions
from verifier.graph.render import render
from verifier.graph.requirements import by_goal, run_goal
from verifier.models import JEV_MODEL
from verifier.requests import request_id

OUT = Path("outputs/graph")


def graphs(split):
    return [json.loads(line) for line in (OUT / f"graphs_{split}.jsonl").open(encoding="utf-8")]


def replay(split, reqs, cache, vec_cache):
    answers = json.loads((OUT / f"answers_{split}.json").read_text(encoding="utf-8"))
    missing_req = missing_vec = missing_ids = value_mismatch = render_fail = 0
    seg_mismatch = meta_mismatch = runs = 0
    for g in graphs(split):
        runs += 1
        key = tuple(g["key"].split("|"))
        goal = run_goal(g)
        if goal not in reqs:
            missing_req += 1
            continue
        texts = all_action_texts(g)
        if any(t not in vec_cache for t in texts):
            missing_vec += 1
            continue
        vectors = {t: vec_cache[t] for t in texts}
        across, facts = across_visits(g), run_facts(g)
        loops = candidates(g)
        loops["c_semantic"] = near_duplicates_semantic(g, vectors)
        loops["any"] = _merge(loops["any"] + loops["c_semantic"])
        requirements = reqs[goal]["requirements"]
        r = render(g, across, facts, {k: loops[k] for k in ("a", "b", "c")},
                   int(stage.GRAPH_BUDGET_CHARS * stage.SHRINK.get(g["key"], 1.0)), requirements)
        if r["overflow"] or r["survived"] < r["must_keep"]:
            render_fail += 1
        saved = answers[g["key"]]
        if saved["requirements"] != requirements or saved["commits"] != len(g["changes"]) or saved["visits"] != len(across):
            meta_mismatch += 1
        merged = [dict() for _ in range(WORDINGS)]
        for w in range(WORDINGS):
            for part, qs in enumerate(chunks(run_questions(w, len(requirements), len(g["changes"]), len(across)),
                                             stage.QUESTIONS_PER_REQUEST)):
                ident = request_id(JEV_MODEL, key, "graph", f"ask_w{w}_p{part}", qs, r["text"])
                if ident not in cache:
                    missing_ids += 1
                else:
                    merged[w].update(cache[ident]["values"])
        if merged != saved["wordings"]:
            value_mismatch += 1
        segs = []
        for a, b in loops["any"]:
            qs = {f"loop_w{w}": LOOP_SEGMENT[w] for w in range(WORDINGS)}
            ident = request_id(JEV_MODEL, key, "segment", f"loop_{a}_{b}", qs, segment_text(g, a, b))
            if ident not in cache:
                missing_ids += 1
            else:
                segs.append({"segment": [a, b], "values": [cache[ident]["values"][f"loop_w{w}"] for w in range(WORDINGS)]})
        if segs != saved["loop_segments"]:
            seg_mismatch += 1
    print(f"{split}: {runs} runs | no goal-keyed requirements {missing_req} | missing embeddings {missing_vec} | "
          f"render check failures {render_fail} | request ids not in Jev cache {missing_ids} | "
          f"saved requirements/counts differ {meta_mismatch} | saved answers differ {value_mismatch} | saved loop segments differ {seg_mismatch}")


def goals_check(reqs):
    from verifier.graph.requirements import task_text
    for split in ("dev", "test"):
        answers = json.loads((OUT / f"answers_{split}.json").read_text(encoding="utf-8"))
        by_task = defaultdict(set)
        wrong = 0
        for g in graphs(split):
            goal = run_goal(g)
            by_task[goal[0]].add(goal[1])
            if answers[g["key"]]["requirements"] != reqs.get(goal, {}).get("requirements"):
                wrong += 1
        multi = sum(len(v) > 1 for v in by_task.values())
        print(f"{split}: tasks with more than one goal text {multi}; runs whose saved requirements are not their own goal's {wrong}")


def rescore():
    from verifier.graph.stage import _auroc, _variants
    from verifier.metrics import prf
    import argparse
    ns = argparse.Namespace(out=OUT)
    frozen = json.loads((OUT / "frozen_config.json").read_text(encoding="utf-8"))
    report = json.loads((OUT / "test_report_graph.json").read_text(encoding="utf-8"))
    _, _, _, _, dev_base, _ = _variants(ns, "dev")
    _, _, y, labels, _, _ = _variants(ns, "test", ref=dev_base)
    for label, variants in labels.items():
        has = y[label] >= 0
        name = next(n for n in variants if n.strip() == frozen[label]["variant"])
        s, yy = variants[name][has], y[label][has]
        m = prf(s >= frozen[label]["threshold"], yy)
        saved = report["labels"][label]["variants"][name]
        print(f"{label}: frozen '{name.strip()}' AUROC {_auroc(s, yy):.4f} (saved {saved['auroc']:.4f}), "
              f"F1 {100 * m['f1']:.2f} (saved {100 * saved['f1']:.2f}), cut {frozen[label]['threshold']:.4f}")


if __name__ == "__main__":
    what = sys.argv[1]
    reqs = by_goal(read_jsonl(OUT / "requirements.jsonl"))
    if what == "replay":
        cache = {r["id"]: r for r in read_jsonl(OUT / "jev_responses.jsonl")}
        from verifier.graph.embed import Embedder
        emb = Embedder(OUT / "embeddings.jsonl")
        vec_cache = {}
        for g in graphs("dev") + graphs("test"):
            for t in all_action_texts(g):
                if t not in vec_cache and emb._ident(t) in emb.cache:
                    v = emb.cache[emb._ident(t)]
                    vec_cache[t] = v / (np.linalg.norm(v) or 1.0)
        for split in ("dev", "test"):
            replay(split, reqs, cache, vec_cache)
    elif what == "goals":
        goals_check(reqs)
    else:
        rescore()
