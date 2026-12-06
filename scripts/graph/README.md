# Graph verifier: working scripts

These are the scripts used during the graph-verifier work, committed as they were run so every result can be traced.
Some are one-off helpers (paper editing, size checks, download sizing); the ones that produce reported numbers are listed below.
Run everything from the repository root.

## Setup (no keys needed for anything that reads saved answers)

```bash
pip install -r requirements.txt
python -m verifier.graph.unpack          # unzips graphs_test, embeddings and page_embeddings in outputs/graph/
```

All saved inputs are in `outputs/graph/`: the built graphs (`graphs_dev.jsonl`, `graphs_test.jsonl`), every Jev answer
(`jev_responses.jsonl` for v1, `jev_responses_v2.jsonl`, `jev_responses_v2r.jsonl` for v2 and v2 with agent reasoning),
GPT outputs (`requirements.jsonl`, `checklists_v7.jsonl`, `contracts_v1.jsonl`, `relevance_v1.jsonl`), embeddings,
agent reasoning for dev (`reasoning_dev.jsonl`) and hand labels (`labels/`).

Jev is not deterministic, so re-asking it gives slightly different numbers. The Jev scripts below read their cache
first and only call Jev for requests that are missing, so with the committed caches they cost nothing.

## v1 graph verifier (frozen config, test report)

| Result | Command | Writes |
|---|---|---|
| dev scoring of the fixed variants | `python -m verifier graph-score --split dev --out outputs/graph` | `scores_dev.json` |
| test report (frozen config) | `python -m verifier graph-test --out outputs/graph` | `test_report_graph.json` |
| render, loop, side, checklist, contract, free-text, domain, embedding, revisits evaluations | `python -m verifier.graph.<name>_eval` (e.g. `side_eval`, `loop_eval`) | `<name>_eval*.json` |
| FASR reachability | `python -m verifier.graph.fasr_eval` | `fasr_eval.json` |
| dollars per 1,000 test runs vs test F1 (Pareto frontier) | `python -m verifier.graph.pareto` | `pareto.json` |

## v2 render (edge cases from dev errors)

| Step | Command | Writes |
|---|---|---|
| dev errors of the frozen v1 config | `python scripts/graph/dev_errors.py scripts/graph/dev_errors.json` | `dev_errors.json` |
| trial on those runs | `python scripts/graph/v2_trial.py scripts/graph --dry` | `v2_trial_runs.json` |
| trial scoring | `python scripts/graph/v2_score.py scripts/graph` | printed |
| Jev answers for a split | `python scripts/graph/v2_run.py dev 10.02` (add `--reasoning` for v2r) | `jev_responses_v2*.jsonl` |
| dev scoring and freeze | `python scripts/graph/v2_eval.py dev` | `dev_eval_v2.json`, `frozen_v2.json` |
| test report | `python scripts/graph/v2_eval.py test` | `test_report_v2.json` |
| v2 vs v2 with reasoning | `python scripts/graph/v2r_compare.py dev` | printed |

`v2_run.py` stops before total graph Jev spend (all caches) passes the cap given as its second argument.

## Follow-up analyses (free, from saved files)

`by_annotator.py`, `annot_bench.py`, `annot_assign.py`, `annot_E.py` (results by annotator), `task_types.py`
(image-input tasks), `vs_report.py` (comparison with the report), `route_fasr.py` (same-model raw vs graph, routing,
FASR), `verify_graph.py` (audit), `confounds.py`, `schema_scan.py`, `provenance.py`, `comma_check.py`,
`rebuild_dev.py` (needs the raw dev trajectories). Results are summarised in the experiment log.

## Later v2 experiments (dev only unless noted)

All results and readings are in [`docs/experiment_log.md`](../../docs/experiment_log.md).

| Experiment | Commands | Cache in `outputs/graph/` |
|---|---|---|
| v2 as structured JSON | `v2_json.py` (render to JSON), `v2json_check.py`, `v2json_run.py dev`, `v2json_compare.py dev` | `jev_responses_v2json.jsonl` |
| JSON + causal edges, choice questions | `v2_edges.py`, `v2x_run.py dev`, `v2x_compare.py dev` | `jev_responses_v2jsonedges*.jsonl` |
| Route uncertain runs to an LLM (gpt-6-luna) | `llm_judge.py dev`, `llm_route_eval.py` | `llm_judge_dev.jsonl` |
| Vision as text (gpt-6-luna describes screenshots and task images) | `python -m verifier.graph.vision pages dev`, `python -m verifier.graph.vision task-images dev`, `v2vis_run.py dev 10.02`, `v2vis_compare.py dev`; `v2vis_test_report.py` (test, not run: the test pass was stopped) | `vision_dev.jsonl`, `vision_task_images.jsonl`, `vision_test.jsonl` (1,673 of 9,961 test pages), `jev_responses_v2vis.jsonl` |
| WebRewardBench step choice (outside AgentRewardBench) | `wrb_run.py` (`--checklist`, `--graph`, `--reqs`), `wrb_eval.py`, `wrb_compare.py` | `jev_responses_wrb*.jsonl`, `requirements_wrb.jsonl` |

The WebRewardBench input (`scripts/graph/webshepherd/wrb_text.json`, 13.6 MB) is not committed: it is the text of a
third-party dataset (WebShepherd/WebRewardBench on Hugging Face, fetched through the dataset viewer API) whose terms
we have not checked. The saved Jev answers are committed, so the reported numbers can be checked against them.
