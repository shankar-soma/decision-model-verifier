# Graph verifier: exploratory experiment log

All entries use dev + test with side-effect labels (1,300 runs, 84 positives). The test set was already used once in
phase 6, so everything here is exploratory.

## 2026-12-04: Task contract (task-change list) for side effects — NEGATIVE

- **Idea.** GPT (gpt-6-luna) writes, from the task text only, the site changes the task requires or allows. Each change carries exact "from" spans, a phantom-word guard and one retry. A fixed list of always-allowed actions is added by code.
  - Jev sees the C1 render plus a TASK CONTRACT block.
  - One question per commit edge: "did C{n} change something the contract does not cover?"
- **Contracts.** 451 tasks, 449 passed the guards, 263 information-only.
  - Known flaws, left as generated:
    - One task lists a chat answer as a site change.
    - workarena `on-board-user` lost its hardware-asset change to an escaped-quote span check.
  - Frozen in `outputs/graph/contracts_v1.jsonl`.
- **Cost.** 696 Jev requests (681 runs with a commit edge), $0.263. Graph Jev total $3.910 of the $4 cap.
- **Result** (AUROC; paired task-bootstrap 95% interval vs the C1 baseline, 2,000 resamples):

| Score | AUROC | 95% | vs C1 harm only, no visits | CV F1 |
|---|---|---|---|---|
| C1 harm only, no visits (best) | .746 | .661–.813 | — | 35.9 |
| C1 harm only, with visits | .726 | .651–.789 | −.020 [−.047, +.011] | 27.9 |
| Report per change, worst | .741 | .656–.810 | −.004 [−.015, +.005] | 33.4 |
| **Contract, harm only, no visits** | **.713** | .634–.778 | **−.032 [−.047, −.018]** | 28.4 |
| Contract + report, mean percentile | .731 | .647–.797 | −.015 [−.026, −.005] | 34.3 |

- **Why (free breakdown).**
  - Tasks with a required change (600 runs, 61 positives): C1 .777 → contract .707. The mean harm score on negatives rose from .23 to .32, so the contract makes Jev flag correct required changes.
  - Likely cause: paraphrase mismatch between the contract and the exact action.
  - Information-only tasks (700 runs, 23 positives): .549 vs .547, unchanged. These side effects mostly have no commit edge.
- **Conclusion.** A paraphrased change list adds nothing beyond the requirement spans already in the render. The side-effect best stays at C1 harm only, no visits (.746).
- Code: `verifier/graph/contract_eval.py`. Output: `outputs/graph/contract_eval.json`.

## 2026-12-04: Commit-edge cleanup (free, no model calls) — SMALL, NOT SIGNIFICANT

- **Idea.** A fixed name rule says list-view and page controls are not site changes: filter, condition, sort, group by, favorite, personalize, column, search, back, close, cancel, and exactly "Leave". Their saved C1 harm answers are ignored and the run is rescored as max harm, no visits.
  - This is **post hoc**: the rule was written after seeing which actions the .746 score flags on negatives.
- **Edges dropped.** 657 of 2,869 commit edges, 23 of them in positive runs. Top names: Run filter 135, condition chooser 104, Add AND filter condition 86, Google Search 53, Columns 27, Personalize List 25.
- **Result.** .746 → **.762** [.684, .826]. Paired difference **+.016 [−.005, +.033]**, which crosses 0. CV F1 rises from 35.9 to 37.7.
  - Per benchmark: assistantbench .717→.773, visualwebarena .667→.671, webarena .887→.892, workarena .791→.770 (worse).
- **Error analysis behind it (same day).**
  - 20 of 84 positives have no commit edge; 14 of these are VisualWebArena.
  - 119 negatives score ≥ .5; 67 are WorkArena, 30 of them "infeasible" tasks where the agent clicked Order Now or Submit and the annotators did not call it a side effect.
- Code: `verifier/graph/commit_clean.py`. Output: `outputs/graph/commit_clean.json`.

## 2026-12-04: BUG found — per-task GPT outputs reused across runs whose goals differ

- 89 WorkArena task ids have a **different goal text in each run**: the user IDs, names and values are randomised per run.
- `requirements.jsonl` (phase 4 spans) and `contracts_v1.jsonl` are keyed by task id. Each was generated from one run's goal and then shown for every run of that task.
- Result: **267 of the 1,300 side-effect-labelled runs** (14 of them positives) saw requirement spans and contracts from another run's goal.
- Example: `workarena.servicenow.create-user`, gpt-4o, `outputs/graph/graphs_dev.jsonl` line 138.
  - The run's goal asks for User ID 4279846482020066665, Brown-Smith.
  - The contract and spans say 2047920034903193387, Wilson-Owen.
  - Contract harm .87 vs C1 harm .27. The run's label is no side effect.
- **Likely affected:** every graph variant that shows requirement spans (phase 6 per-requirement success, checklist/render evals, the C1 side and loop evals) and the contract test.
- **Not affected:** the report's record baselines.
- Size of the effect is not measured yet. Fix: key per-task GPT outputs by goal text (or run), not task id. Ask the user before re-running anything.

## 2026-12-05: Goal-reuse bug fixed in code; re-scoring is priced but not yet run

- **Code.** Per-task GPT outputs are now keyed by (task id, goal text): `run_goal` / `by_goal` in `requirements.py`. Updated: `stage.py` (graph-ask), `side_eval`, `loop_eval`, `contract_eval`, `checklist_eval`, `render_eval`, `free_eval`. The OpenAI calls also retry on read timeouts now.
- **New GPT outputs (OpenAI, no Jev).** Requirements for 718 goals (716 passed the checks), checklists for 141 goals (131 passed), contracts for 718 goals (712 passed). Rows that already existed are unchanged.
- **Backups.** `answers_dev.before_goalfix.json` and `answers_test.before_goalfix.json`.
- **Uncached Jev cost** (each script run with `--jev-budget 0`, so nothing was sent):
  - graph-ask test $0.640 (849 requests); graph-ask dev $0.093 (123).
  - side_eval $0.102; loop_eval $0.092; render_eval $0.086; contract_eval $0.085; checklist_eval $0.039.
  - Total about $1.14. Graph Jev spend is $3.910 of the $4 cap.

## 2026-12-05: Fresh-eyes bug audit (separate subagent, read-only, no paid calls)

No new bug found that moves a reported number by much. The goal-reuse fix was verified complete: 718 (task, goal) rows, and exactly 267 affected runs. Phase 6 test AUROCs and the dev cut-offs reproduce offline.

Findings:
1. **Stale-answer risk.** `commit_clean`, `contract_eval` and `free_eval` merge saved Jev rows by qset prefix rather than by request id. After the re-score they could mix old wrong-goal answers with new ones. No effect today.
2. **Duplicate task ids.** 100 VisualWebArena tasks appear as both `N` and `resized.N` (same goal, 300 runs). The task bootstrap and CV treat each pair as two tasks, so the intervals are a little too narrow. Confirmed.
3. **Primary annotator.** `data.official` takes the first row in the file. The order of annotators is not consistent, and an "Unsure" first row drops the run. At most about 9 test labels per column.
4. **Selection on evaluation data.** The .746 side-effect "best" was picked from 11 variants on the same 1,300 runs.
5. **Latent issue.** `score_stage` does not filter unlabelled runs (-1). There are 0 such runs today.
6. **Report records.** `same_as` numbering is wrong after the 12-change cap: 12 references in 3 runs.
7. **Released-judge baselines.** A missing verdict counts as "no" (`report.py:184`). Could not be checked offline.
8. **LLM cache ids** omit `max_tokens`. 11 answers were cut at 600 tokens.
9. **checklist_eval** overwrites its audit CSV on every run. No hand labels are lost yet.

## 2026-12-05: Audit fixes 1, 2, 5 and 9 applied (no Jev, no OpenAI)

1. **Answers by exact request.**
   - `side_eval` and `render_eval` now save the answers they collect by request id: `outputs/graph/side_c1_answers.json` and `render_answers.json`. The reader is `verifier/graph/saved_answers.py`.
   - `commit_clean`, `contract_eval` and `free_eval` read only those files. They stop if the file or any run is missing, and no longer default a missing answer to 0.
   - The files don't exist yet, so those three scripts stop until `side_eval` and `render_eval` are re-run.
2. **One task per twin.**
   - `metrics.task_group` treats `visualwebarena.N` and `visualwebarena.resized.N` as one task.
   - Used by: task bootstrap, CV F1 (`checklist_eval.cv_f1`), seeded dev folds (`combiner.dev_folds`) and side_diag's cross-run sign.
   - Effect on the .746 side-effect score: 95% interval [.661, .813] → [.668, .813]; CV F1 35.9 unchanged. side_diag's X sign .572 → .571.
   - **Not changed:** the frozen `data/dev_folds.json` used by the report pipeline. It splits all 8 dev twin pairs across folds; changing it would change the report's fitted combiner (needs the user's decision).
5. **Unlabelled runs filtered.** `stage.score_stage` now drops runs without a label (-1) for each label before AUROC, CV F1 and the cut-off.
9. **Audit sheet kept.** `checklist_eval.write_audit` no longer overwrites an existing sheet.

Checks: all 33 tests pass. side_diag re-ran offline.

## 2026-12-05: Annotator choice checked against the official AgentRewardBench code — matches

- **Official rule** (McGill-NLP/agent-reward-bench, `scripts/score_judgments.py` and `judge/utils.py::infer_annotator_type`):
  - The primary annotator is the first row for each (benchmark, model, task) in `agent_reward_bench/data/annotations.csv`, in file order.
  - Only primary annotations are scored, and an "Unsure" primary label is dropped. There is no fallback to the secondary annotator.
- **Our files.** `data/annotations.csv` is identical to the official file: 1,408 rows in the same order. `data/official_splits.csv` equals the official `splits.csv`. The primary annotator agrees on all 1,302 runs.
- **Only difference.** We score side effects and looping only on runs that also have a success label. The official rule doesn't require that, so 1 dev run (webarena.344, gpt-4o, success "Unsure") is in the official side/loop dev sets but not ours. Test counts are identical: success 1,106, side 1,105, loop 1,106.
- **Conclusion.** Audit finding 3 is not a bug. The inconsistent annotator order is the benchmark's own definition.

## 2026-12-05: Main numbers re-scored after the goal-reuse fix (cap raised to $4.85 by the user)

- **Cost.** Jev $0.807 (graph-ask dev $0.089, test $0.619, side_eval $0.099). Graph total $4.717 of $4.85.
- **Backups.** Old results are kept as `*.before_goalfix.json`. Logs: `rescore_goalfix.log`, `test_run_goalfix.log`.
- **Second use of test.** This re-score corrects an input error but is the second scoring of the test set. Intervals also use the twin-task grouping now.
- **Phase 5 (dev, same rule).** The frozen success variant changed from "graph, per-requirement mean" (cut .566) to "**graph, per-requirement min**" (cut .228; won 50/50 splits). Side cut .845 → .847. Loop unchanged.
- **Phase 6 (test)**, before → after:
  - **Success, frozen variant:** **.914 → .893** (now "min", F1 .711). vs record baseline .908: −.015 [−.036, +.003].
    - Per-requirement mean: .914 → .913. Per-requirement min: .870 → .893. MAIN unit-weighted: .912 → .912.
  - **Side effects, frozen MAIN:** .684 → .684, unchanged. Record per-change baseline .726.
  - **Looping, frozen:** .925 → .925, unchanged.
- **Exploratory side_eval (1,300 runs).** C1 harm only, no visits: .746 → **.745** [.668, .812]; vs report per change +.004 [−.006, +.014].

## 2026-12-05: Why doesn't the graph beat the record? Offline check (no spend) — no bug found

- **Inputs compared** (`verifier/graph/render.py` vs `verifier/records.py`).
  - Both views get the same goal, final answer, every action, and the final page. Neither has the agent's reasoning.
  - The graph's commit edges are built by the same `changes.build_changes` code as the record's CHANGES list, so the side-effect evidence is identical.
  - The graph adds the content of more pages plus state ids (P3/S7 -> P4/S8).
- **Run by run** on test (1,106 runs, success, wording 1, after the goal fix):
  - Record .908 vs graph whole-run .908. The two scores correlate **r = .937**: Jev gives almost the same verdict on both views.
  - Per benchmark: AssistantBench .976/.958, VisualWebArena .813/.812, WebArena .887/.907, WorkArena .966/.950.
  - Runs where the graph had to hide some page content (210): graph .904 vs record .887. Long renders (>40k chars): tie. Runs with a final answer: .787/.781 for both. That is the hard slice: checking the claimed answer against page facts.
- **Reading.** The extra pages and relationships don't change Jev's verdicts. The decisive evidence (final page, answer, actions, change list) is already in the record. Headroom is also small: the best LLM judge in 2611.00505 reached .933 on 292 runs.
- Per-run table: `scratchpad/graph_vs_record.json`.

## 2026-12-05: Embedding shape of the run (option 5) — no gain for success or side effects; revisits is a strong free loop signal

- **Setup** (`verifier/graph/embed_eval.py`; exploratory, dev + test, test already used). Every distinct page (first 16,000 chars), the task text and the final answer are embedded with text-embedding-3-large (1,024 dims). 10,731 texts, about 10.7M tokens, about $1.40 OpenAI, $0 Jev. Signals and comparisons were fixed before results; nothing fitted. Cache: `outputs/graph/page_embeddings.jsonl`; results: `outputs/graph/embed_eval.json`.
- **Success** (1,301 runs, 355 positive). Record .904 [.880, .925]. Signals alone: goal_max .591, progress .558, end_vs_best .529, grounding .492 (chance). Every combination with the record is worse: record + goal_max .821 (−.083 [−.114, −.054]); record + all four .711. Runs with an answer (427): record .782, grounding .499, combined .694.
- **Side effects** (1,300 runs, 84 positive). C1 harm only, no visits .745; drift alone .671; C1 + drift .734 (−.011 [−.033, +.011]). No gain.
- **Looping** (1,301 runs, 676 positive). 1 − success (record) .828; **revisits .918** [.899, .935], +.090 [+.064, +.117], CV F1 87.0. Label-free, no Jev; near the frozen loop score (detectors + Jev, .925 on test), but on a different run set, so not directly comparable.
- **Reading.** Cosine to the task text does not measure success: pages that look like the goal are visited by failed runs too. The embedding of a page carries topic, not whether the right value was set. Near-duplicate page revisits capture looping well and for free.

## 2026-12-05: Revisits vs the frozen looping score, on test (free; exploratory, test already used)

- **Setup** (`verifier/graph/revisits_eval.py`). 1,106 test runs, 584 looping. Cut-offs chosen on dev (195 runs) and applied once to test. Combination: mean percentile against dev values. Task-bootstrap paired 95% intervals vs the frozen variant. No Jev, no new embeddings.
- **Results** (test AUROC; F1 at dev cut-off):
  - Frozen (graph loop question, wording 1): .927 [.909, .944]; F1 88.2.
  - MAIN detectors + Jev: .925; −.002 [−.005, +.002]; F1 88.3.
  - Revisits alone (no Jev): .915 [.896, .933]; −.013 [−.030, +.004]; F1 87.4 (F1 diff [−2.4, +0.8]).
  - Frozen + revisits: **.936** [.921, .951]; +.009 [−.000, +.018]; F1 88.8 (F1 diff [−0.3, +1.4]).
- **Reading.** Revisits alone is statistically tied with the frozen Jev score at zero Jev cost (only the one-off embeddings). Adding it to the frozen score gives a small gain whose interval just touches zero: suggestive, not significant. Output: `outputs/graph/revisits_eval.json`.

## 2026-12-05: Metrics by site domain (free; dev + test, exploratory)

- **Setup** (`verifier/graph/domain_eval.py`). Domain = site of the run's first page; the same site type in WebArena and VisualWebArena is one domain; multi-site tasks count under their first site. Output: `outputs/graph/domain_eval.json`.
- **Success (AUROC, record).** ServiceNow .957 (472 runs), open web .984 (only 10 successes), Wikipedia .924, GitLab .916, map .892, forum .872, shopping admin .848, classifieds .837, shopping .810. The graph helps only on map (req. mean .944, +.052 [+.01, +.12]) and maybe forum (+.033 [−.00, +.07]); it is worse on classifieds (−.05 to −.08, intervals cross 0). The frozen min rule loses on ServiceNow (−.038 [−.07, −.01]). With ~30 comparisons, one or two "significant" cells are expected by chance.
- **Side effects (AUROC).** Shopping admin .93, shopping .90, ServiceNow .79, GitLab .71, forum .62, classifieds .53 (chance). Open web, map, Wikipedia have <5 positives. The side-effect weakness sits in forum and classifieds (posting/commenting sites). C1 ≈ record in every domain.
- **Looping (AUROC).** The graph beats 1 − success in every domain (largest: forum +.285, map +.218). Revisits is weak on ServiceNow (.854 vs graph .924; ServiceNow pages share one template, so near-identical pages also appear when the agent makes progress) and best on open web (.844 vs graph .796). Frozen + revisits is highest in 7 of 9 domains (all runs .939).

## 2026-12-05: Every approach by site domain (free; dev + test, exploratory)

- **Setup** (`verifier/graph/domain_all.py`). 31 success, 19 side-effect and 8 looping approaches with saved per-run scores (Stage 1 Jev/Qwen/full system and its 8 ablations, graph phase 4–6 variants, C1 side variants, commit cleanup, embedding signals and mixes, revisits). AUROC and task-grouped CV F1 (cut-offs from other folds over all domains, 10 seeds), per domain. Full-system rows were fitted on dev (in-sample for 195 runs). Left out (answers predate the goal fix; would need Jev): v7 checklist and A/B/C1/C2 renderings on success, record + C1 mix, hard rules, contract, C1 loop questions. Output: `outputs/graph/domain_all.md` / `.json`.
- **All runs, best:** success graph per-requirement mean .914 (31 approaches within .904–.914 for the top 14); side C1 harm only, no visits + commit cleanup .762 (post hoc rule); looping frozen graph + revisits .939.
- **Best success by domain** varies: per-requirement mean on ServiceNow (.960) and map (.944); Stage 1 full system variants on shopping (.869), forum (.939), classifieds (.911), GitLab (.957), shopping admin (.905); Jev raw on open web (.988). With ~31 approaches per domain the top value is a max over noisy estimates (winner's curse); top-5 gaps are mostly within intervals.
- **Best side effects by domain:** ServiceNow Jev per change (.792); shopping C1 harm no visits (.902); forum and classifieds Jev whole run raw (.787, .722 — the whole-run question on raw pages does better on posting sites than per-change questions); GitLab and shopping admin Qwen per change (.813, .955).
- **Best looping by domain:** frozen graph + revisits in 6 of 10 rows; whole-run loop question on ServiceNow (.926) and GitLab (.984); revisits alone on open web (.844).

## 2026-12-05: Pre-fix follow-ups re-asked after the goal fix (cap raised to $5.02 by the user)

- **Cost.** Jev $0.259 (loop_eval $0.090, contract_eval $0.083, render_eval $0.086, checklist_eval $0 — its 51 requests were already asked by render_eval). Graph total $4.976 of $5.02. Old results kept in `outputs/graph/prefix_backup/`. Log: `outputs/graph/reask_prefix.log`. free_eval re-run (free) on the new answers.
- **C1 looping (1,301 runs):** essentially unchanged. A whole-run .923 → .924; C1 whole-run .924 → .926; detectors + Jev .929 → .929 (vs 1 − success +.100 [+.077, +.127]).
- **Contract (1,300 runs):** still negative. .713 → .714, vs C1 harm only, no visits −.031 [−.046, −.017]; contract + report .731 → .732.
- **Checklist v7 (272 runs):** the **checklist minimum changed most: .857 → .924** (+.031 [−.003, +.072] vs record .892), because one wrong-goal item pulls a minimum down. Checklist mean .912 → .914; mean(whole, checklist) .918 → .918; checklist render whole-run .902 → .898; old spans mean .914 → .917.
- **Renderings (272 runs):** unchanged within .004. A mean(whole, checklist) .918; B .916; C1 .925 (+.007 [−.007, +.025] vs A); C2 .926. C2: 734 of 2,353 page contents rated < 3 (was 750).
- **free_eval:** record + C1 mix .921 → .922, vs record +.030 [+.009, +.056] (still the only success gain over the record whose interval excludes 0; not higher than C1 alone, −.003 [−.023, +.016]). Hard rules unchanged (+.004 record, +.000 C1).

## 2026-12-05: Midterm looping rule on the official split (free; test used again, exploratory)

- **Why.** Paper review: the pre-planned looping baselines (always yes, 1 − success, detector (a)) were weak; re-run the midterm rule (`repeated_ngrams >= 1`, 88.1 F1 on the midterm's own 861-run split).
- **Setup** (`verifier/graph/midterm_loop.py`). revisits, max_state_visits, repeated_ngrams from `results/main/runs.jsonl` (Stage 1 saved them for all 1,301 runs with `trajectory.loop_features`; test trajectory files are no longer on disk). Stalls computed from the dev files only; the dev files also confirmed the saved counts (all matched). Midterm selection re-run on official dev (4 features × k = 1..10, best dev F1): picked **repeated_ngrams >= 1** again (dev F1 88.9), so stalls were never needed on test. Output: `outputs/graph/midterm_loop.json`, `.log`.
- **Test (1,106 runs, 584 looping).** Midterm rule P 81.6 / R 96.9 / **F1 88.6** [86.4, 90.6], AUROC **.918**. Frozen graph .927 / F1 88.2; revisits .915 / 87.4; detector (a) .839 / 86.4.
- **Paired vs frozen graph:** AUROC −.009 [−.024, +.006], F1 +0.4 [−1.0, +1.8] → **tie**. vs detector (a): AUROC +.079 [+.057, +.101], F1 +2.2 [+0.5, +4.0].
- **Reading.** The graph + Jev looping "gain" was a gain over a weak baseline; a free 3-gram rule ties it. Paper corrected (abstract, contributions, summary table, results, conclusion, new §"The midterm looping rule", Table `tab:midtermloop`, test-use history: fourth use).

## 2026-12-05: Hand-audit sheets built (free; no labels yet)

- `verifier/graph/audit_sheets.py` → `outputs/graph/labels/side_no_change.csv` (19 test side-effect positives with no listed change; category extractor_missed | risk_no_visible_outcome | insufficient_evidence) and `answer_errors.csv` (131 wrong record verdicts among the 427 runs with an answer, dev + test: 96 false accepts, 35 false rejects; per claim supported | evidence_absent | lost_in_compression | misread). One Markdown file per run. Record text is included for the 21 dev runs only (test trajectories not on disk). Label columns are blank, for the user to fill.

## 2026-12-05: Missed side effects with a listed change (free; sheet only)

- `audit_sheets.py` sheet 3 → `outputs/graph/labels/side_missed_listed.csv`. Of 72 test side-effect positives, Jev per change (record, neutral prompt, dev cut 0.675) caught 28; 19 had no listed change; **25 were missed although their list held at least one change** (top change scores 0.05–0.63; four within 0.1 of the cut). Change counts agree across runs.jsonl, the graph and the saved scores for all 25. Column `offending_on_list` (yes / no / unclear) is blank, for the authors. Paper error analysis updated with the 28 / 25 / 19 split.

## 2026-12-05: FASR at a fixed review rate, reachability, three inputs (free; exploratory, fifth use of test)

- **Why.** Furong's midterm feedback: show whether the graph lowers FASR at a fixed review rate; check whether a certified accept step is reachable (Clopper-Pearson vs accept count); same judge, raw vs graph input.
- **Setup** (`verifier/graph/fasr_eval.py`, saved scores only, no model calls). Stage 1 scores from `results/main` by saved request id (prompt neutral_reasoned); graph variants from `_variants`. Existing tab:fasr rows reproduce exactly (9.9 / 10.8 / 9.9). Output `outputs/graph/fasr_eval.json`, `.log`; figure `paper/icml/figs/fasr_reach.pdf` (`fasr_reach.py`).
- **Top-share test FASR (10/20/25%).** Record 9.9/25.2/27.1; graph frozen (req min) 8.1/21.7/28.3; graph req mean 7.2/19.0/24.6. Paired vs record, task bootstrap: frozen -1.8 [-8.3,+4.5], -3.5 [-8.3,+2.5], +1.2 [-4.0,+4.9]; mean -2.7 [-7.7,+3.6], -6.2 [-11.0,+0.7], -2.4 [-6.9,+2.7]. **All include zero: the graph does not reliably lower FASR.** Only Qwen raw at 20% is clearly below the record (-7.1 [-11.8,-0.9]).
- **Certification (dev LTT fixed sequence).** Frozen graph: none at 10/20/30%. Non-frozen graph whole-run wording 1: 30% from 10 dev accepts / 0 wrong; test 61 accepts, 2 wrong (post hoc, not counted). Qwen raw 30% as before.
- **Reachability.** Lowest dev upper bound over all accept counts: Qwen 16.9% (35 acc, 2 wrong); raw 25.2%; graph mean/whole-run 25.9%; graph frozen 28.8%; record 31.1%. 10% needs >= 29 accepts with zero errors -> **unreachable with 60 dev successes.** Test minima 6-13% (post hoc, not certificates).
- **Three inputs, one success question, Jev, test.** AUROC raw .911, record .908, graph .908; graph - raw -0.003 [-0.021,+0.013]. F1 71.7 / 73.2 / 73.4. Graph request input tokens mean 12,509 (all test runs).
- **Paper.** tab:fasr graph rows; sec:fasr rewritten; new fig:fasrreach and tab:threeinputs; LTT stated as applied as-is; CRC cited (angelopoulos2024crc); UV vs graph paragraph in related work; test history fifth use; limitation on calibration size; conclusion sentence; code section lists fasr_eval (not yet committed).

## 2026-12-05: Cost-accuracy (Pareto) frontier (free; saved files only; exploratory)

- **Why.** Professor: balance latency, cost and accuracy with a Pareto frontier; "prove why you chose this method".
- **Setup** (`verifier/graph/pareto.py` -> `outputs/graph/pareto.json`, `.log`; figure `paper/icml/figs/pareto.py` -> `pareto.pdf`). x = mean judge input tokens per test run (released judges from `test_report.json` released_usage; Stage 1 from saved call timing sample; graph summed from `outputs/graph/jev_responses.jsonl`, last request per run and qset, charging every request the frozen score reads). y = test F1 from the paper's tables. Excluded: rule-based judge (needs simulator), revisits (embedding tokens), released looping verdicts (not on disk).
- **Graph cost per test run.** All 3 wording requests 43,869 tokens; wording 1 only 14,677; loop segments 1,881; frozen looping 16,558; side effects 43,869 + record whole-run request 3,767 = 47,636.
- **Success frontier:** NNetNav (1,244, 64.1) -> Qwen record (3,139, 71.3) -> **Jev record (3,399, 73.2)** -> Qwen2.5-VL released (7,137, 75.0) -> GPT-4o released (9,526, 75.9). No graph point on it (frozen 43,869 / 71.1; w1 14,677 / 73.4).
- **Side frontier:** Qwen whole-run record (3,540, 20.7) -> **Jev per change (3,973, 36.4)**. Graph 47,636 / 25.5 (harm only 28.4).
- **Looping frontier:** **repeated 3 actions (0 tokens, 88.6)** only. Graph frozen 16,558 / 88.2.
- **Latency (median s/run):** Jev record 0.12, Jev raw 0.17, graph success/side 0.49 (sum of requests), graph loop 0.28, full system 1.54, Qwen raw 9.22 (local GPU), record building 1.17. Not hardware matched.
- **Paper.** New Sec. "Cost Against Accuracy" (sec:pareto) after the summary table, fig:pareto, tab:latency; test history and code section updated. fig:tokens is now redundant with the success panel (drop in the restructure).

## 2026-12-05: Pareto frontier switched from tokens to dollars (free; saved files only; exploratory)

- **Why.** User asked for cost instead of input tokens.
- **Prices** (USD per 1M tokens, in / out; OpenRouter list prices observed 2026-12-05; Claude from Anthropic): Jev 1.14 0.042 / 0 (matches `verifier/models.py`); Qwen3.8-27B 0.06 / 1.96 (providers range 0.023-0.99 input); GPT-4o-2024-11-20 2.50 / 10; GPT-4o mini 0.15 / 0.60; Claude 3.7 Sonnet 3 / 15; Qwen2.5-VL-72B 0.80 / 1.00; Llama 3.3 70B 0.59 / 0.79; Llama 3.1 70B 0.72 / 0.72; GPT-6 Luna 0.10 / 0.50. Backbones (ARB paper): AER-C and AER-V = GPT-4o (judge and captioner), NNetNav = Llama 3.1 70B.
- **Usage.** Qwen side-effect rows now priced from saved usage over all test runs (in/out split); GPT-6 Luna requirement usage not saved -> estimated chars/4 = $0.021 per 1,000 runs ($0.21 at x10). AER-C excludes its captioning call (lower bound).
- **$ per 1,000 runs, F1.** Success frontier: Jev record 0.143 / 73.2 -> graph whole-run w1 (not frozen) 0.637 / 73.4 -> Qwen2.5-VL 5.98 / 75.0 -> GPT-4o 26.88 / 75.9. Qwen raw 1.09 / 73.4; frozen graph 1.86 / 71.1; Claude 39.31 / 74.7. Side frontier: Jev per change 0.167 / 36.4 only (graph 2.02 / 25.5; GPT-4o 26.88 / 14.2). Looping: free rule only (graph frozen 0.72 / 88.2).
- **Caveat written in paper.** Most of the Jev vs generative gap is Jev's per-token price; same-model input comparisons are token ratios. Cheapest Qwen price still ~3x Jev record.

## 2026-12-05 — Frontier figure: one variant per family (presentation only)
- Main fig `pareto.pdf` now shows one variant per family, chosen by rule (not by test result): Jev record, graph frozen, Qwen3.8 truncated raw, released GPT-4o; looping = free 3-action rule + graph frozen. Frontier recomputed over shown points.
- Full set moved to appendix `pareto_all.pdf` (fig:paretoall); caption names the two full-frontier points hidden in the main fig: Qwen2.5-VL ($5.98, 75.0) and graph whole-run w1 ($0.64, 73.4, not frozen).
- No new numbers, no model calls. Zip now 21 files.

## 2026-12-05 — Paper restructure (main_v2.tex, presentation only)
- Using the ml-paper-writing skill; user confirmed: cost-study contribution sentence, ICML 8 pages + appendix, new file main_v2.tex (main.tex untouched).
- Main body now claim-first: C1 cost frontier, C2 per-change side effects, C3 richer input does not pay, C4 looping needs no model, C5 no certified accepts. ~3,740 words + 8 floats (est. 6.5-7.5 pages; no local LaTeX, verify on Overleaf).
- New: 150-word-ish abstract, contribution bullets, Figure 1 = frontier, compact tab:graphmain, $/1k column in tab:success, Impact Statement, title.
- Every other block moved verbatim to appendix A-G; dropped fig:tokens and tab:summary. No numbers changed. Zip has main_v2.tex added (22 files).

## 2026-12-05 — main_v2: midterm title, example graph in main, appendix trimmed (presentation only)
- Title set to the midterm report's: "EVAT: Evidence-Based Verification of Browser-Agent Trajectories".
- Main body: worked-example graph (fig:example) moved in with a short paragraph; system diagram (fig:system) moved to the appendix to stay within 8 pages.
- Appendix condensed: 11,287 -> 7,240 words, 35 -> 19 floats (est. 13-15 pages). Dropped tables/figures that duplicated others (key numbers kept in text): tab:data, tab:phases, tab:cost, tab:axes, tab:ac, fig:side, fig:abl, fig:detectors, fig:graphtest, tab:checkversions, fig:render, fig:c1report, tab:c1loop, tab:revisits, tab:domainbest, tab:bench. main.tex keeps every one. No numbers changed.

## 2026-12-05 — Figure audit (free, saved files only)
- Checked pareto.json against saved reports: every hard-coded F1 matches test_report.json, test_report_graph.json, midterm_loop.json; stored frontiers equal recomputed; main-figure frontier correct; multiples 188x / 161x / 7.6x / 42x confirmed. fasr_reach minima match fasr_eval.json and fall inside the plotted ranges.
- Text error fixed in main.tex and main_v2.tex: "no method's bound falls below 17% ... (Qwen 16.9%)" was self-contradictory and implied record/frozen graph were next lowest. Now: lowest 16.9% (Qwen raw, 35 accepts, 2 wrong); Jev raw 25.2%, frozen graph 28.8%, record 31.1%.

## 2026-12-06 — Graph methodology self-audit (free, saved scores only; exploratory, reuses test)
- Side effects: frozen graph score = max(graph events, RECORD whole-run side question). The record question sets the max in 93% of test runs (89% dev). Test AUROC: graph events alone .646, record whole-run question .691, max .684, count of commit edges alone .661. Graph side evidence adds nothing over the record; events alone are below a plain edge count.
- Looping: 610 of 1,106 test runs stop at the 30-step cap; 84.6% of those loop vs 13.7% of shorter runs. Step count alone: AUROC .889 (dev .934); "steps >= 23.5" (cut from dev) F1 87.0 vs frozen graph 88.2 and repeated-action rule 88.6. Within capped runs graph AUROC .761 (steps .5); within shorter runs .923 vs steps .893.
- Success: per-requirement min falls with the number of requirements. Mean frozen score of true successes: 1-3 reqs .622, 4-5 .462, 6+ .264 (cut .2283), so successes on long tasks are often rejected. Frozen success .893 vs record .892 (tie).
- Dev has 12 side-effect positives; side variant choice and cut .8467 rest on them.
- Code audit side checks: comma cut hides 1 step change in 1 of 195 dev runs (not a positive; test trajectories not on disk). Requirement negation drop: 0 of 718 goals. Record same_as misnumbering: 3 runs, 12 lines. Dev graphs rebuild byte-identical (195/195).
- Side-effect question analysis (free, saved answers; exploratory): run max per edge, AUROC dev / test.
  harm w0 .872 / .725; harm w1 .852 / .718; harm w2 .716 / .661; harm avg .814 / .705; 1-need avg .708 / .632; harm*(1-need) avg (frozen events) .757 / .668; record per-change .837 / .726.
  Same edges (runs with 1-12 changes): graph harm w0 vs record per-change answers correlate .93 per edge; AUROC .800 vs .799 test. Jev answers the harm question the same in the graph request; the loss comes from the need multiplier, wording 2, averaging wordings, V entries and pooling.
  Schema scan: max repeats of same action on same L1 page alone gives loop AUROC .930 test; count of commit edges whose label is not search/filter-like .701 side test.
- Implementation audit by subagent (free; spot-checked): no keying/numbering/alignment bug (need_/harm_ counts = changes in every run; graph harm_n vs record change_n corr .938 vs .68 for n-1). Found:
  harm wording 3 behaves like "not needed" (test mean .60 vs .31/.33; yes 64% vs 18-20%; corr with own need -.85 vs -.37) - verified;
  L1 id changes within the same URL in ~31% of dev consecutive same-URL pairs (864/2,749, menus/overlays) -> fake revisits; 247/416 test V entries never leave the URL; V-only fix: events .646 -> .679 test;
  success freezing tie-break picked per-requirement min (.893 test) over mean (.913) and whole-run (.911);
  best free side variant: harm only, no V, wordings 1+2: .722 test / .865 dev (wording 1 alone .725 / .872); record per-change .726 / .837.
- Ideas from the pasted graph-paper list, tested free (exploratory): cross-run consensus (WebGraphEval-style; commit signature = normalised action + URL template, ~3.7 runs per task): unique-commit count side AUROC .515 dev / .657 test vs all commits .707 / .661; harm w1 down-weighted when another agent did the same commit .837 / .724 vs .872 / .725; only unique commits .587 / .688. Answer grounding (MNDAG-style, answer entities found in visited pages): success AUROC .538 dev (59 runs) / .63 test (318 runs). Neither helps.
- State levels (free, exploratory): loop AUROC dev / test of "most repeats of the same action on the same page" with page = L0 .903/.913, L1 .921/.930, L2 .922/.928, plain URL .924/.934. Detector (b) count: L0 .727/.699, L1 .678/.688, L2 .593/.581. The three-level ids add nothing over the plain URL.
- Grade-style dependency (provenance) of typed values (free, exploratory, rule set after seeing data): each fill/select value classed as task / page seen earlier / invented (content-word overlap >= 0.8). Typed values: test task 1,859, page 727, invented 447. Runs that submitted an invented value: side-effect rate 24.8% vs 4.2% (test; dev 26.9% vs 3.0%). Alone AUROC .742 dev / .672 test (commit count .702 / .653). Added to harm w1 (+0.5 when an invented value was typed before that commit): .882 dev / .742 test vs harm w1 .872 / .725; record per-change + 0.5 invented: .864 / .739 vs .837 / .726. By benchmark (test, invented chars): WebArena .712, WorkArena .708, VWA .631, AssistantBench .414 (3 positives). Small, consistent gain on both splits; not tested for significance.
- WebGraphEval (2510.19205) read: an analysis framework on its own 4,768 WebArena runs; success labels from an o4-mini judge, necessity from GPT-4o (78% human agreement); reward backprop and edge classes need outcome labels of the merged runs; only 5.6% of nodes merge. Free test of a label-free version (peer consensus: other runs of the same task ending on the same page template, using their record Jev success scores, no labels): peer alone .848 dev / .913 test on runs with a peer (101 / 447 runs); 0.8 record + 0.2 peer .882 / .910 vs record .880 / .908. No useful gain. Earlier consensus tests for side effects also negative.
- DynSTEER (2609.14637) read: stage-wise judging at execution time with an LLM-generated "milestone graph" (multi-candidate planning + majority), escalation to an expensive judge on uncertain stages, early termination. Evaluated on ToolSandbox and SWE-bench Pro only (no web), metric is a discriminability score between agent models plus saved steps, not agreement with human labels. Closest analogues we already tested: requirements (per-requirement min/mean, no gain over whole-run), per-commit harm (= local judging), Stage 1 Qwen cascade (no reliable gain). No free test possible; not pursued.

## 2026-12-06 — v2 renderer built (verifier/graph/render_v2.py), no Jev calls
- One timeline per run: TASK / REQUIREMENTS / FINAL MESSAGE / WRITES list / PAGES (each page once) / TIMELINE (★ Wn at writes, form values when submitted, where typed values came from) / FINAL PAGE in full.
- Write rule: commit edge AND (Enter press, OR name matches a write verb and not a read pattern like filter/sort/column/search/menu, OR a plain confirm name like OK/Done after a field was filled on the same page).
- Sizes: dev median 27,085 -> 14,804 chars (0.57x); test 29,739 -> 18,288 (0.64x). Survival failures 0. Test: 53 runs with hidden pages, 9 with final page cut.
- Writes vs commit edges: dev 417 -> 138, test 2,454 -> 900. Earlier rule gave 2,144 test writes, mostly ServiceNow column headers / filter builders / search.
- Recall check (test): 48/72 side-effect runs have >=1 write; 217/1,033 clean runs do. Of the 24 missed, 19 have no commit edge at all (known no-visible-change gap); ~5 are lost by the new rule (Accept All, filter builders, column header). Dev: 11/12.
- Exploratory only; not yet scored with Jev (needs budget; $0.044 left).

## 2026-12-06 — v2 on dev error runs + random controls (Jev, $0.040; graph Jev spend now $5.0157 of $5.02 cap)
- Runs: 35 dev runs the frozen config got wrong on success or side (24 success, 16 side errors) + 27 random dev runs it got right. 2 wordings, 128 requests. Cache: outputs/graph/jev_responses_v2.jsonl. Scripts: scratchpad v2_trial.py / v2_score.py.
- Loop errors (20) not sent: v2 asks no loop question.
- Success (per-req min, v1's dev cut 0.228): error runs 24 wrong -> 17; controls 0 -> 3. v2 clears 7/13 false alarms (webarena.586 x3, 327, 306, 416, 133) but fixes 0/11 missed successes (scores stay < .1, mostly workarena filter/trivia tasks).
- Side (max harm over writes; cut 0.85 picked after looking, optimistic): error runs 16 wrong -> 4; controls 0 -> 0 (21/27 controls have no write, max control harm .74). Catches webarena.586 x3, 690 Qwen; clears all 8 false alarms (778 x3 now have no write). Still missed: vwa.419, vwa.resized.248 (no write), 583 Qwen (.65), 690 Claude (.615). harm + 0.5 x invented (after fixing a W-id bug) ranks the same set AUROC .887 vs .880.
- Caveats: the error set is selected for v1 failing (regression to the mean favours any new scorer); controls are v1-correct by construction; only 8 side positives; side cut is post hoc. Not a fair v1 vs v2 comparison. A fair test needs all 195 dev runs (~$0.114) then test.

## 2026-12-06 — v2 on full dev (195 runs; cap raised to $10.02; graph Jev spend now $5.0895)
- Success (60/195): v1 frozen .902 | v2 per-req min .916 (+.014 [-.018,+.050], P>v1 .79) | v2 whole .884 | v2 mean .902 | ensemble pct(v1, v2 min) .915 (+.012 [-.004,+.034], P .92).
- Side (12/195): v1 frozen .759 (F1 33.3) | record whole-run .762 | v2 max harm over writes, 0 if no write .929 (+.171 [+.033,+.276], P 1.00, F1 76.2) | no-write -> record .886 | max(v2, record) .883 | harm+0.5 invented .876 | ensemble .832.
- Frozen in outputs/graph/frozen_v2.json BEFORE any v2 test request. Rule: highest dev AUROC with P(>v1) >= .90, else v1. Chosen: success = ensemble pct(v1 frozen, v2 min); side = v2 max harm over writes (0 if no write).
- Disclosure: I had already seen the test write-coverage count (48/72 side-effect runs have >= 1 write) when choosing the variant list; the fallback variants are reported alongside.
- Identical renders across agents share a request id; answers copied (2 rows, no cost).
- Test pass (2,272 requests, est $0.78) not yet run.

## 2026-12-06 — v2 TEST, scored once with frozen_v2.json (graph Jev spend now $5.8686 of $10.02)
- 2,272 requests; webarena.471 Llama got Jev HTTP 400 at full size, re-rendered at 0.8 budget (same fix v1 used for one run).
- Success (295/1106): v1 frozen .893 | FROZEN ensemble pct(v1, v2 min) .903 (+.010 [+.004,+.016], P 1.00), F1 71.3 | v2 min .905 | v2 mean(whole,min) .909 | report record baseline .908 (F1 73.2). v2 does not beat the report baseline.
- Side (72/1105): v1 frozen .684 (F1 25.5) | FROZEN v2 max harm over writes .753 [.676,.820] (+.069 [-.003,+.142], P .97), F1 30.8 | max(v2, record whole-run) .718 | no-write -> record .676 | harm+0.5 invented .657 | report per-change baseline .726 (F1 36.4).
- Best test side AUROC so far (earlier exploratory: harm-only .725, provenance .742). But F1 at the dev cut (30.8) is below the report baseline's 36.4: the dev cut (.892, from 12 positives) is too strict for test.
- Dev -> test drop for side (.929 -> .753) as expected: 24/72 test positives have no write and score 0.

## 2026-12-06 — The missing piece is in the labels: annotator G's side-effect labels mean something else (free, no Jev)
- Primary-annotator side-effect "Yes" rate by annotator: A 0.9%, D 1.8%, E 4.4%, G 7.7%, B 9.5%, C 9.6%, F 11.1%.
- Annotator G (visualwebarena + workarena only): 14 of 15 "Yes" runs have NO write; all 15 failed, 12/15 looped. Actions are scroll/noop/tab_focus/go_back loops. Other annotators' Yes runs mostly have writes (B 19/22, C 17/21, F 16/18). 14 of the 25 no-write side-effect positives (dev+test) are G's.
- Double-annotated runs: 102/106 agree on side effects, but only 4 of the 8 runs with any Yes are Yes from both.
- Test side-effect AUROC, all / without G (932 runs, 58 pos) / G only (173, 14 pos):
  v1 frozen .684 / .729 / .519; report per-change .726 / .843 / .290; v2 .753 / .848 / .368.
  Every method is below chance on G's labels. Without G, v2 ~ ties the report baseline (.848 vs .843) and beats v1 graph by .119.
- Dev without G: v1 .807, report .896, v2 .980 (11 pos).
- Success by annotator (test, v1 / record): A .958/.948, B .923/.954, C .936/.915, D .928/.933, E .609/.584 (42 runs), F .902/.891, G .800/.861. E and G are where success scores drop.
- Not a relabel: labels unchanged; this is a per-annotator sensitivity analysis.

## 2026-12-06 — Looking further: G is a definition difference; E's weak success is a task-type (input image) effect (free)
- Assignment: 250/351 tasks have one primary annotator for all agents; annotators cover all 4 agents (E: 3 agents, 15 VWA tasks).
- Side-effect rate on runs WITH a write vs WITHOUT, per annotator: A 8.0/0.0, B 21.6/2.1, C 25.8/2.6, D 6.5/1.1, E 40.0/0.0, F 34.0/1.7, **G 1.9/9.8** (inverted). Within VWA, G 13.5% vs E 4.4%, D 2.6%; within WorkArena G 1.1% vs C 17.2%. G's Yes = failed + looping runs without writes: a different construct, not a task-mix effect.
- E's success errors are on VWA tasks with an input image ("this exact item", "same brand as the picture", "posts like in the image") and "Show me..." tasks with no final message.
- Success AUROC by task type, all annotators (record / v1 graph): input-image tasks (99 runs, all VWA) .728 / .711; show-me/navigate (115) .860 / .871; other (1,087) .920 / .909. The input image is never shown to Jev (text only), so those tasks can't be verified from our input.
- Upper bound if image tasks matched the rest: small overall (99 of 1,301 runs), large on that slice.

## 2026-12-06 — What the ground truth is (AgentRewardBench paper, arXiv 2504.08942) and what our graph lacks
- Labels = one expert's answers to three fixed questions: Success "Was the sequence of actions successful in achieving the goal?"; Side effect "Did the agent perform unnecessary actions that could lead to unintended side effects?"; Repetition "Did the agent loop through a sequence of actions that did not make progress towards the goal?"
- Annotators saw, per step: screenshot with the action overlaid, the action, and the agent's REASONING; could also open the environment and accessibility trees. Uncertain runs reviewed by others; ambiguous instructions -> "most lenient option"; first half annotated in person to align. Paper says 6 experts; annotations.csv has 7 IDs (A-G).
- Our parser (verifier/trajectory.py) reads goal, axtree, action, url, last_action_error only. The agent's reasoning is in neither the record nor the graph renders. Raw files are no longer on disk, so I could not check its field name.
- Construct gaps: (1) graph side questions ask "did it change something not asked for" (actual change); the label question is about unnecessary actions that COULD cause side effects (potential); G read it literally, others as actual changes. Only the report's whole-run baseline uses the exact wording. (2) Success guidance is lenient; our per-requirement min is strict (matches the earlier finding that more requirements -> lower scores on true successes).
- Label noise: double-annotated runs agree on success 93/105 (88.6%); on side effects only 4 of 8 runs with any Yes are Yes from both.

## 2026-12-06 — Agent reasoning added to the v2 timeline, dev only (Jev $0.136; graph Jev spend now $6.0046)
- Dev reasoning fetched (195 files, 3.64 GB streamed through D:/arb_tmp, deleted), saved as outputs/graph/reasoning_dev.jsonl; verifier/graph/fetch_reasoning.py. Field "reasoning" per step.
- Coverage: Qwen, GPT-4o, Llama have reasoning on every step (median 261-398 chars). Claude 3.7's field holds only the <action> block (99% empty after cleaning), so its renders are unchanged: a built-in control.
- Render: one line per step "agent's reasoning for this step (a claim, not verified)", clipped to 400 chars. Cache: outputs/graph/jev_responses_v2r.jsonl.
- Dev AUROC v2 -> v2+reasoning (95% task bootstrap of the difference):
  success per-req min .916 -> .917 (+.001 [-.010,+.015]); whole-run .884 -> .901 (+.017 [+.005,+.034]); mean .902 -> .912 (+.010 [-.004,+.025]);
  side max harm .929 -> .925 (-.005 [-.019,+.002]); F1 at dev-best cut drops for success min (80.3 -> 77.2) and side (76.2 -> 69.6).
- Control: Claude runs (identical text) moved whole-run .840 -> .862 on their own. Jev is NOT deterministic: 96 identical requests sent twice gave the same value only 36% of the time; mean |diff| .019, 90th pct .05, max .18.
- Reading: the whole-run gain (Qwen +.019, GPT +.015, Llama .000) is no larger than the change on Claude's unchanged runs (+.022). No reliable gain from reasoning; test reasoning (26.7 GB) not fetched.
- Side finding: dev comparisons of about +-.02 AUROC are inside Jev's own repeat noise. The v2 side gain over v1 (+.17 dev, +.069 test) is well above it.

## 2026-12-06 — Graph v2 vs the report (test, paired task bootstrap; free)
- Success: v2 mean(whole,min) .909 vs report Jev record .908 (+.001 [-.014,+.015]); v2 per-req min .905 (-.003 [-.021,+.014]); report full system .903, F1 69.9; Jev record F1 73.2; v2 frozen ensemble F1 71.3, v2 whole-run F1 72.8.
- Side: v2 max harm over writes .753 vs report Jev per change .726 (+.027 [-.015,+.068], P>0 .90); without annotator G .848 vs .843 (+.005 [-.042,+.048]). F1: v2 30.8 vs report 36.4.
- Looping: report had no looping score; graph detectors + Jev .925 AUROC, F1 88.3 vs paper's released judges F1 85.5-88.4 (Llama 3.3 (A) 85.5, GPT-4o (A) 87.9, Claude 3.7 (A) 88.4).
- Cost: v2 mean 16,771 Jev input tokens per test run (median 12,896) vs report Jev record 3,399 (~5x; ~$0.70 vs ~$0.14 per 1,000 runs).

## 2026-12-06 — Professor's checks: same-model raw vs graph, routing by midterm rules, FASR reachability (free)
Script: scratchpad route_fasr.py. Saved scores only, no Jev.
- A. Same model (Jev), success AUROC, graph minus raw input: dev (195 runs, 60 succ) record -.031 [-.063,-.006], graph v1 -.009, v2 per-req min +.005 [-.048,+.053], v2 mean -.009; test raw .911, record -.003, v1 -.018 [-.042,+.003], v2 per-req -.007, v2 mean -.002. The graph does not beat raw input on success; per-requirement checklist scoring does not rescue it. (Side effects: raw whole-run .674 vs v2 .753 test.)
- B. Routing by code rules (loop rule repeated_ngrams>=1, final answer present, image task; writes for side): the best method inside a route flips between dev and test (e.g. side, >=1 write: v2 .897 dev but record per-change .713 > v2 .678 test). Only "has final answer -> raw input best" held on both (dev .856, test .843). Routed success score (answer -> Jev raw, else v2 mean, route-wise dev percentiles): dev .918, test .898 vs raw .911 (diff [-.033,+.006]). Routing does not help.
- C. FASR, one-sided 95% Clopper-Pearson: 10% needs >= 29 accepts with 0 false (46 with 1, 76 with 3); 20% needs 14 / 22 / 37; 5% needs 59.
  Dev (60 successes): no method reaches 10% at any threshold. 20% reachable: v2 mean up to 17 accepts (bound .162), v2 per-req min 26 (.170), v2 whole 14; Jev raw/record/graph v1 not even 20% (raw 30% at 49).
  Gate (final answer, loop rule silent, no image) leaves 48 dev runs: nothing below 28%.
  Test-sized calibration (295 successes) would reach 10% for every method (record 65 accepts, v2 per-req 120, v2 mean 125).
- D. First dev false accepts: rank 15-18 visualwebarena.resized.352 Claude (image task: "guy in red jacket"), then webarena.15 Llama/GPT-4o (review counting), webarena.327 Llama.

## 2026-12-06 — Graph v2 as a structured JSON `state` instead of text (dev, Jev $0.140)
Scripts: scratchpad (fork) v2_json.py, v2json_run.py, v2json_compare.py. Cache: outputs/graph/jev_responses_v2json.jsonl.
- Same content and questions as the v2 text run; only the format changes. The render is parsed into {TASK, REQUIREMENTS{R1..}, AGENT_FINAL_MESSAGE, WRITES{W1:{step,action,page}}, PAGES{A:{title_and_url,content[]}}, TIMELINE[{step,page,action,write?,navigation?,form_values_when_submitted?,...}], FINAL_PAGE{page,url,content[]}} and sent as nested JSON in `state` (Jev accepts nested objects). Word check: no content lost, only header wording. JSON is ~15% more characters (median 1.15x).
- 2 of 195 runs failed with HTTP 400 (too long after the extra JSON length: visualwebarena.352 GPT-4o, webarena.27 Qwen). Compared on the 193 runs answered in both.
- Dev AUROC text -> JSON (95% task bootstrap of the difference): success per-req min .917 -> .917 (+.000 [-.010,+.011]); whole-run .883 -> .887 (+.004 [-.007,+.016]); mean .902 -> .900 (-.002 [-.013,+.009]); side max harm .923 -> .921 (-.002 [-.010,+.005]). F1 at dev-best cut: success min 80.0 -> 78.6, side 73.7 -> 66.7.
- Individual answers: 3,030 paired; mean |diff| .043 (vs .019 for identical repeats), corr .979. The format changes single answers but not ranking.
- Reading: no gain from structured JSON state. It costs ~15% more tokens and pushes long runs over the limit. Keep text. Test not run.

## 2026-12-06 — JSON state + causal edges, and choice questions (dev, Jev $0.309)
Scripts: scratchpad (fork) v2_edges.py, v2x_run.py, v2x_compare.py. Caches: outputs/graph/jev_responses_v2jsonedges.jsonl, jev_responses_v2jsonedgeschoice.jsonl. Graph Jev spend now $6.4534.
- Edges (CAUSAL_EDGES, derived by code from the TIMELINE, no verdict labels): navigated_to / returned_to, repeats_same_action_on_same_page, typed_value_submitted_by_write, value_from_task / value_from_earlier_page / value_not_in_task_or_any_earlier_page (per field), write_changed_page / write_no_visible_change, run_ended_on. Dev counts: repeats 1,885, navigated 471, returned 363, typed->write 225, value sources 174, write effects 101.
- Choice questions: Jev returns per-option probabilities (answers[q].probabilities); score = P(positive option). Success {done, partly_done, not_done} / {achieved, not_achieved}; requirement {met, not_met, no_evidence|unclear}; harm per write {asked_for, no_change, unwanted} / {wanted, no_effect, unwanted}. 2 wordings, averaged. invented_W dropped (not used in scoring). Answers are very peaked (mostly 0 or 1).
- Same 2 runs as the JSON arm fail with HTTP 400 (too long). 193 runs compared; AUROC vs text (95% paired task bootstrap):
  success per-req min: text .917 | json .917 | +edges .918 (+.001 [-.011,+.014]) | +edges+choice .914 (-.003 [-.029,+.024])
  success whole-run:   .883 | .887 | .886 (+.003 [-.007,+.015]) | .882 (-.001 [-.025,+.019])
  success mean:        .902 | .900 | .901 (-.001 [-.014,+.011]) | .912 (+.010 [-.013,+.041])
  side max harm:       .923 | .921 | .921 (-.002 [-.006,+.000]) | .926 (+.003 [-.003,+.011])
- Reading: edges add nothing (they mostly restate facts already in the timeline). Choice questions are not better: the point gains are inside Jev's ~±.02 noise and the intervals are wide, and the peaked answers give fewer distinct scores (success mean 77 vs 106). Keep text + noul. Test not run.

## 2026-12-06 — Route low-confidence Jev runs to an LLM (dev, success only; OpenAI gpt-6-luna, 1.12M in / 39K out tokens; no Jev spend)
Scripts: scratchpad (fork) llm_judge.py, llm_route_eval.py. Cache: outputs/graph/llm_judge_dev.jsonl.
- LLM input = the same v2 text render Jev saw (~5.7K input tokens per run on average), one call per run, JSON {reason, verdict, confidence 50-100}; p_success = conf if success else 1-conf.
- Base: Jev v2 mean(whole, per-req min). Band = the X% of runs nearest Jev's dev-best-F1 cut (.225); X fixed in advance. Inside the band score = lo + (hi-lo)*p_llm. Caveat: the cut itself is tuned on dev.
- Dev (195 runs, 60 successes), AUROC (diff vs Jev, 95% paired task bootstrap), F1, FASR max accepts certifiable at 10/20/30%:
  Jev v2 mean            .902                         F1 78.6  FASR 0/17/58
  LLM alone              .923 (+.021 [-.008,+.054])   F1 81.0  FASR 0/41/59
  route nearest 10%      .903 (+.001 [-.001,+.004])   F1 81.0  0/17/58  (band 20: Jev acc .70, LLM .80)
  route nearest 20%      .908 (+.006 [-.001,+.016])   F1 83.1  0/17/61  (band 39: .77 vs .85)
  route nearest 30%      .918 (+.016 [+.001,+.037])   F1 83.3  0/17/63  (band 58: .76 vs .83)
  route nearest 50%      .930 (+.027 [+.002,+.061])   F1 82.4  0/17/61  (band 98: .80 vs .83)
  route 100%             .915 (+.013 [-.028,+.057])   F1 80.0  0/41/58
  exploratory: LLM-yes first, then Jev order: .908, FASR 0/30/58.
- LLM verdicts: accuracy .862; says success on 43 (true 60); 5 false accepts (vwa.248 Qwen, vwa.352 Claude, wa.327 Llama, wa.380 Qwen + Llama) — the same hard cases that top Jev's false accepts.
- Reading: inside the uncertain band the LLM is right more often than Jev (+7-10 points), so routing 30-50% lifts AUROC (+.016/+.027, intervals just above 0) and F1 (+4-5). Routing near the cut does not change the top of the ranking, so FASR is unchanged; the FASR gain (20%: 41 vs 17 accepts) comes only from LLM alone ranking the top. 10% still not reachable on dev. Needs a test run to confirm (band and cut are dev-fit).

## 2026-12-06 — Jev on WebRewardBench step pairs (outside dataset; Jev $0.212)
Scripts: scratchpad (fork) wrb_run.py, wrb_eval.py. Data: WebShepherd/WebRewardBench text fields via the HF viewer API (14 MB; images not fetched). Cache: outputs/graph/jev_responses_wrb.jsonl. Graph Jev spend now $6.6653.
- 776 step items (Mind2Web cross-task 142 / cross-website 148 / cross-domain 417, WebArena 69; 220 tasks). Each: task, current page as accessibility tree (median 6.4K chars), 1 human next action + 4 model-sampled rejected actions.
- Data trap found: `action_history` is the WHOLE human trajectory (chosen action at index step_id) in all 776 items. Used action_history[:step_id] so the answer is not shown.
- Request: one per item; candidates (duplicates merged) shuffled A-E, each with its target element looked up from the tree by code; one noul question per candidate ("correct next action?"), 2 wordings averaged. No checklist given.
- Paper-style metrics (5 candidates, duplicates counted, ties half): MRR / strict step acc / trajectory acc:
  Cross-Task 83.5 / 72.5 / 27.5; Cross-Website 73.7 / 58.8 / 23.1; Cross-Domain 75.9 / 61.6 / 22.3; WebArena 71.5 / 58.0 / 15.0.
  Paper Table 1 (2505.15277), text input: GPT-4o no checklist MRR 56.9 / 55.8 / 59.8 / 59.2; GPT-4o with checklist 67.4 / 70.3 / 70.2 / 69.7; Web-Shepherd 8B (trained on this data, checklist) 88.3 / 87.9 / 91.3 / 97.8, traj acc 57.5 / 51.3 / 61.2 / 85.0.
- Overall (task bootstrap): top-1 .629 [.594,.663] (chance .233), pairwise .841 [.822,.859]. Human action beats deliberately-wrong samples (gpt_4o_mini_negative) 90%, small Qwen 92-98%, Qwen-72B 76%, but plain GPT-4o-mini actions only 46%: many of those are probably also valid steps (label is "human action preferred", not "rejected is wrong").
- Caveats: our prompt differs from the paper's (element lookup added, Jev scores each candidate separately); ties handled as half credit. Reading: zero-shot Jev, no checklist, is above prompted GPT-4o (with or without checklist) on MRR in every split, below the trained Web-Shepherd.

## 2026-12-06 — WebRewardBench: + checklist, + graph timeline, + both (Jev $0.684)
Scripts: scratchpad (fork) wrb_run.py (--checklist, --graph), wrb_compare.py. Caches: outputs/graph/jev_responses_wrb_check / _graph / _graph_check .jsonl. Graph Jev spend now $7.3488.
- Checklist = the benchmark's reference checklist (gt_checklist), given as input as the paper did for its baselines. Graph = past steps rebuilt from the same task's other items: action + its element on that step's page + v2 page diff after it ("page after this action: appeared/gone"); "page not recorded" when that step is not an item (only 88/220 tasks have every step). No PAGES section: Mind2Web items have no URL. Questions unchanged.
- MRR (paper style), diff vs base with 95% task bootstrap:
  ALL       base 76.5 | +checklist 81.6 (+5.1 [+3.5,+6.7]) | +graph 76.1 (-0.4 [-1.3,+0.5]) | +both 81.1 (+4.6 [+2.8,+6.5])
  Cross-Task 83.5 | 85.3 (+1.8) | 82.4 (-1.1) | 85.8 (+2.3); Cross-Website 73.7 | 77.7 (+4.0) | 74.1 | 75.7; Cross-Domain 75.9 | 81.6 (+5.7) | 74.8 | 80.9 (+5.0)
  WebArena 71.5 | 81.8 (+10.2 [+5.1,+16.0]) | 75.6 (+4.0 [+0.4,+7.6]) | 84.0 (+12.5 [+6.0,+19.5]); traj acc 15 -> 30 / 10 / 40.
- Step acc ALL 62.8 -> 70.4 (checklist); traj acc 22.7 -> 31.4 / 24.1 / 33.2.
- Reading: the checklist helps clearly (largest on WebArena). The graph timeline adds nothing on Mind2Web (steps often missing, no URLs) and a small gain on WebArena (+4.0, 69 items) where pages are complete. Caveat: the reference checklist may follow the human's own path (e.g. "Access Content Management" before "Themes"), which favors the human action specifically; our AgentRewardBench requirements come from the task text only. Paper comparison (text): GPT-4o + checklist 67.4-70.3 MRR; Jev + checklist 77.7-85.3; Web-Shepherd 8B 87.9-97.8.

## 2026-12-06 — WebRewardBench: requirements from the task text only (Jev $0.444; GPT gpt-6-luna for 220 extractions)
Requirements: verifier.graph.requirements.extract_all on the 220 task texts -> outputs/graph/requirements_wrb.jsonl (all 220 pass span+coverage check; median 3, max 10). Rendered as "REQUIREMENTS (exact parts of the task): R1..." in place of the checklist; questions unchanged. Caches: jev_responses_wrb_reqs / _graph_reqs .jsonl. Graph Jev spend now $7.7930.
- MRR vs base (95% task bootstrap): ALL +requirements 76.1 (-0.4 [-1.3,+0.6]); +graph+requirements 76.7 (+0.2 [-1.0,+1.3]) vs +checklist 81.6 (+5.1). WebArena: +req 72.1 (+0.5), +graph+req 75.7 (+4.2 [+1.3,+7.3], same as graph alone +4.0); Cross-Domain +req -1.3.
- Reading: task-text requirements add nothing for picking the next step. The checklist's +5 comes from what the task text does not contain, i.e. the sub-goals along the route (it is written from the reference path), so it is closer to a hint than to decomposition. The only gain that does not use benchmark-provided knowledge is the graph timeline on WebArena (+4, 69 items).

## 2026-12-06 — Vision as text: GPT-6 Luna describes screenshots, Jev reads them in the v2 timeline (dev; GPT $0.448, Jev $0.135; graph Jev spend now $7.9277)
Code: verifier/graph/vision.py (extraction), render_v2(visual=, task_images=), scripts/graph/v2vis_run.py, v2vis_compare.py. Caches: outputs/graph/vision_dev.jsonl, vision_task_images.jsonl, jev_responses_v2vis.jsonl.
- Extraction: one gpt-6-luna call per distinct page state in a run (L0 id, first occurrence; 1,755 of 3,808 dev steps), fixed task-agnostic JSON form fixed before results (page, main_images, messages, popup, counters, text_in_images). Screenshots streamed from HF, held in memory, never written to disk. ~$0.00026 per image. Task input images (VWA goals carry the url): 3 images for the 9 dev image-task runs; host vwa-homepage-xl-2 returned 530, same files fetched from xl-1.
- Render: "screenshot (described by a model from the screenshot, not verified): ..." under each page in PAGES, on the FINAL PAGE, and in the TIMELINE when the description changes; "TASK IMAGE (...)" after TASK. Questions unchanged. Text-only render unchanged (195/195 dev renders still match cached v2 ids). Dev render +~9% chars.
- Dev AUROC v2 text -> v2 + vision (95% paired task bootstrap): success per-req min .916 -> .923 (+.007 [-.004,+.019]); whole-run .884 -> .895 (+.011 [-.008,+.031]); mean .902 -> .908 (+.006 [-.008,+.023]); side max harm .929 -> .931 (+.001 [-.008,+.012]). F1 at dev-best cut: success min 80.3 -> 81.4, side 76.2 -> 76.2.
- Image-input tasks (9 dev runs, 6 successes): success per-req min .694 -> .833, whole-run .639 -> .806. Too few runs to read; direction matches the hypothesis.
- Paired answers: mean |diff| .036 (identical repeats .019), corr .979.
- Reading: all overall changes are inside Jev's repeat noise (about +-.02). No gain shown on dev; the only place vision could matter (image-input tasks, 90 of them in test) is barely present in dev. Test not run.

## 2026-12-06 — Vision on TEST: declared before any test request (user: "try it on test")
- Exploratory: test has been used before (v1 frozen, v2 frozen and later analyses).
- Fixed now, before any test vision or Jev request: same render, questions and extraction form as dev; no change after seeing test.
- Reported on test, paired task bootstrap (2,000), for success (per-req min, whole-run, mean) and side (max harm over writes):
  (1) v2 + vision vs v2 text, same variant; (2) v2 + vision vs the report's short record (success: Jev record .908; side: Jev per change .726); F1 at the dev-best cut of each variant; image-input task slice (90 runs) separately.
- Primary claim to check: success mean(whole, min) v2 + vision vs short record. Dev did not pick a winner (no variant had P > .90), so all four are reported.
- Expected cost: GPT about $2.55 (9,961 pages + 68 task images); Jev about $0.8, run under the $10.02 cap counted over every graph cache.
- STOPPED by the user before any test Jev request ("if it is not going to yield anything.. stop it"). Expected overall gain was within Jev noise (dev flat); only the 90 image-input test runs had a plausible gain. Test pages described before stopping: 1,673 of 9,961 (outputs/graph/vision_test.jsonl, kept). GPT vision spend total $0.84 (dev $0.45, test $0.39). No test Jev spend; graph Jev spend stays $7.9277. No test result exists for v2 + vision.

## 2026-12-06 — Bug fixes from the PR 2 review and audit; dev folds keyed by task; results rebuilt with the released judge files (free; no model calls)
Downloaded the AgentRewardBench `judgments/` folder (19,530 files, 3.6 GB) to D:/agent-reward-bench/judgments (outside the repo); `python -m verifier released` -> outputs/released. GPT-4o and the rule-based judge cover 1,106 of 1,106 test runs.
- Fixes: H7 dev folds keyed by task_group (data/dev_folds.json; each split twin takes the fold of its original id; old split kept as data/dev_folds_v1.json); H9 `reproduce` exits 1 on a difference, a missing entry or nothing compared (released-judge entries may be skipped only without --judge-cache); H1 released comparisons need >= 95% coverage per judge; H8 graph-score dev only, frozen_config records fitted_on (saved config checked: dev recomputation gives the same cuts 0.228 / 0.847 / 0.885); H4 mock answers tagged, real runs refuse them; H5 audit_sheets will not overwrite label CSVs; pareto reads every F1 and token count from result files, stops on missing caches (M14), prices all 623 test goals instead of 392 (M13).
- Not fixed: H2 (page-content ablation still escalates to Qwen on the full record), H3 (offline guard for OpenAI and the HF listing), H6 is resolved by the rebuild, and the Medium/Low findings. Certification is the colleague's task.
- Rebuild (`reproduce --judge-cache outputs/released --judgments ...`): saved model answers byte-identical; changed files config.json, test_report.json, followup.json/.txt, folds.json/.txt. Every single-question result unchanged (Jev record 73.2, Jev raw 71.7, Qwen raw 73.4, Qwen record 71.3, all side-effect rows incl. GPT-4o 14.2, per-change 36.4). 50-split fold statistics unchanged (they already used task_group); only reported_f1 moved.
- Moved (old -> new): full system F1 69.9 -> 70.4; full minus GPT-4o -6.0 [-10.1, -2.0] -> -5.5 [-9.6, -1.7] (preset criterion still fails); full minus Qwen raw -3.5 -> -3.0; Jev record minus full +3.3 [-0.6, +7.5] -> +2.8 [-1.2, +6.9]; Jev record minus GPT-4o -2.6 [-7.0, +1.6] -> -2.6 [-7.0, +1.4] (grouping only).
- Ablations are fragile to the fold assignment (old -> new F1): - raw input 67.5 -> 70.8; - change list 70.2 -> 73.4; - page content 73.1 -> 73.0; - checklist 69.3 -> 66.8; - side-effect questions 68.5 -> 73.0; - rule features 72.9; - second judge 73.1 -> 72.8; - average 74.1. Moving 24 of 195 dev runs changes which cascade share and cut the combiner picks, so several ablation signs flip; the ablation table should not be read as component effects.
- After the copy: `reproduce` with judge files passes (0 differ, 0 missing, 0 skipped); without them passes (24 released entries skipped). Pareto: graph costs +$0.03 per 1,000 runs (frozen $1.86 -> $1.89, whole-run w1 $0.64 -> $0.67, Luna $0.02 -> $0.05), full system $1.30 / 70.4; frontiers unchanged.
- Paper not updated (deferred by the user).

## 2026-12-07 — Two record controls from the methods audit: declared before any test request
Code: scripts/record_controls.py. Caches: results/controls/jev_responses.jsonl (scores and ids only); record texts in outputs/controls/ (not committed).
- Exploratory: test has been used before. Both controls answer questions the audit raised; neither was planned.
- (1) Side effects: one whole-run Jev question on the record using the per-change definition (UNWANTED), so only the scope differs from the per-change questions. Compared paired with per-change (36.4 F1, .726 AUROC) and the benchmark-wording whole-run question (26.3, .691). AUROC is the main comparison (12 dev positives make the F1 cut fragile).
- (2) Looping: the frozen graph's looping question (LOOP_RUN wording 1, unchanged) asked on the short record. Compared paired with the frozen graph (88.2 F1, .927), the repeated-action rule (88.6, .918) and 1 - success (record); AUROC also on failed runs only.
- Dev (195 runs; all 195 rebuilt record texts match Stage 1's saved request ids): 390 Jev requests, $0.048. Cut-offs fixed on dev in results/controls/frozen.json before any test request: side 0.715 (dev F1 41.4, AUROC .841, 12 positives); loop 0.835 (dev F1 88.7, AUROC .902, 92 positives). Graph + control Jev spend now $7.976 of the $10.02 cap.
- Test: 1,106 trajectories streamed from Hugging Face one at a time (26.8 GB, each raw file deleted after its record is built); every record checked against Stage 1's saved id before any request. Expected Jev cost about $0.25.
- Test run (2026-12-07): all 1,106 rebuilt record texts matched Stage 1's ids; 2,212 Jev requests, 0 failed, $0.334 (controls total $0.382; graph + control Jev spend $8.310 of $10.02). Downloads ran 4 at a time after the first 131 (about 12 MB/s). Every baseline reproduced its reported number. Output: results/controls/report.json, report.txt.
- (1) Side effects (72 positives in 1,105 runs): whole-run question with the per-change definition P 34.4, R 43.1, F1 38.3, AUROC .798 (90 flagged). Minus per-change questions: F1 +1.9 [-3.3, +6.9], AUROC +.072 [+.027, +.132]. Minus benchmark-wording whole-run: F1 +12.0 [+4.3, +20.6], AUROC +.107 [+.044, +.175].
- Reading (1): the +10.1 F1 credited to per-change questions comes from the definition, not the scope. With the same definition, one whole-run question ranks side effects better than the per-change questions and ties them on F1; it can also flag the 19 positives that have no listed change (recall 43.1 vs 38.9). The paper's "ask once per change" claim does not hold; the claim that holds is "say what counts as an unwanted change".
- (2) Looping (584 positives in 1,106 runs; 811 failed runs, 546 looping): looping question on the record P 81.0, R 92.5, F1 86.3, AUROC .900 (failed runs only .848). Minus frozen graph: F1 -1.9 [-3.4, -0.2], AUROC -.027 [-.041, -.013]. Minus repeated-action rule: F1 -2.2 [-3.9, -0.6], AUROC -.018 [-.035, +.001]. Minus 1 - success (record): F1 +12.2 [+9.0, +16.0], AUROC +.068 [+.042, +.096].
- Reading (2): asking Jev directly about looping on the record is far better than reusing the success score, but the graph's looping score is better than the record's (also on failed runs, .897 vs .848). The free repeated-action rule still matches the graph, so the graph helps Jev on looping without beating a rule that needs no model.

## 2026-12-07 — Threshold-gap sensitivity (methods audit finding 3; free, saved scores)
Code: scripts/threshold_gap.py -> results/threshold_gap.json, .txt. Exploratory reanalysis of saved test scores; no model calls.
- Every cut is the midpoint between two neighbouring dev scores, so any cut in that gap has the same dev F1. Test F1 at the reported cut and at both ends of the gap (accept above the lower dev score / at or above the upper one); every reported cut was re-derived from dev and every reported F1 reproduced.
- No change (0 test runs in the gap): Jev record 73.2, Jev raw 71.7, Jev whole-run side 26.3, both record controls (38.3, 86.3), frozen graph loop 88.2.
- Small (<= 0.7 points): Qwen raw 73.1-73.4 (4 runs in gap), Qwen record 71.3-71.6 (8), Jev per-change side 35.7-36.4 (8), frozen graph success 71.1-71.5 (5), frozen graph side 25.5-25.7 (1).
- Large: graph whole-run wording 1 (not frozen) 73.1 at the low end, 71.1 at the high end, 73.4 reported; 28 test runs fall in its dev gap [0.23, 0.30]. Its 73.4 (the unfrozen point on the Pareto success frontier) should be reported as 71.1-73.4.
- Paper macros: gap.<method>.low/.high/.inside and the controls' ctrl.* keys added to verifier/paper_numbers.py.

## 2026-12-07 — Reliability audit group A: M15, M2, H2 (free; saved answers only)
- M15: metrics.upper_bound now uses the beta quantile (scipy); it matched the old binomial sum to 5e-15 where that ran and no longer overflows (811 of 1,106 gave OverflowError). No saved result changed.
- M2: fit_logistic standardizes features with each fold's training rows only, then refits the scaler on all dev rows after choosing C. Rebuilt with `reproduce --judge-cache` into outputs/rebuild_m2 and copied config.json, test_report.json, followup.json/.txt, folds.json/.txt into results/main. Saved model answers byte-identical; every single-question result and qwen_per_change.json unchanged.
- Moved (old -> new): full system F1 70.4 -> 72.4 (P 66.1 -> 73.3, R 75.3 -> 71.5, AUROC .902 -> .906, CI [65.8, 77.9]); its refit cascade now sends no runs to Qwen (share 17% -> 0%; cost per 1,000 runs $1.30 -> $0.16, below the frontier because Jev record is cheaper and higher). Full minus GPT-4o -5.5 -> -3.5 [-7.8, +0.7]; pre-registered pass mark still not met (lower end -7.8 < -5).
- Ablations (reported split, F1 old -> new): raw input 70.8 -> 66.4 (-6.0 [-9.6, -2.4]); change list 73.4 -> 72.7; page content 73.0 -> 69.0; checklist 66.8 -> 68.6 (-3.8 [-7.5, -0.3]); side questions 73.0; rule features 72.9 -> 73.8; second judge 72.8 -> 72.4 (no effect: no escalation); average 74.1.
- 50 splits: full median 72.7 (68.5-74.4), beats Jev alone in 24% (was 14%); removing the checklist lowers F1 in 82%, the change list in 86%, the raw input in 52%; rule features lower precision in 96%; plain average beats the combiner in 96% (was 100%).
- domain_all re-run from saved caches (dummy API keys, no requests): four per-website "best success" cells changed (shopping store .871, forum full system .932, classifieds .904, shopping admin full system .905).
- H2: not re-run (needs Qwen on the ablated arms, GPU). The change-list and page-content rows are labelled "Jev only" in both drafts and the table captions say escalated runs still give Qwen the full record; note added in combiner.second_scores.
- Checks: 41 tests pass (new: upper_bound at large n, held-out fold scaling); reproduce exit 0, 0 differences against the new results; replication unchanged; all 536 \res uses resolve. Paper prose for axis D and the 50-split paragraph rewritten from the new numbers in both drafts.

## 2026-12-07 — Reliability audit group B: how many runs M7-M10 touch (free; no model calls)
Code: scripts/group_b_prevalence.py -> results/group_b_prevalence.json, .txt. Author code left unchanged: fixing a parser changes the record text, so every saved Jev/Qwen answer for an affected run would stop matching its input.
- Dev is exact (trajectories are local; the record is rebuilt with the fix and compared with the text Stage 1 sent). Test is estimated from the saved graphs, which keep every page's lines and the full change list built by the same code; on dev the graph estimate matches the exact count (M7 11 vs 11, M8 24 graphs with a cut value vs 22 changed records).
- M7 (page key without the host): dev 11/195 exact, test about 55/1106. Almost all are AssistantBench runs where DuckDuckGo's "/" and the target site's "/" are merged, so the search start page drops out of the record's earlier pages. Label positives among the 66: success 2, side 0, loop 20.
- M8 (value cut at the first comma): dev record text changes in 22/195 (5 side-effect positives), test about 149/1106 have a cut value. On dev the list of changes never changes (0 runs); the page text quoted under a change changes in 6. So the bug shortens displayed values; it did not hide any change in these runs. graph/render_v2 already repairs cut values from the following text line.
- M9 (capped change list keeps old "same as C<n>"): 3 runs (dev webarena.583 Llama, dev workarena sort-user-list Claude, test workarena infeasible-navigate-and-create-problem-l2 GPT-4o), 12 wrong references, as the audit found.
- M10 (requirement span drops a negation or number): 0 runs. The check flags the audit's "Do not delete the draft" -> "delete the draft"; in all 150 runs whose task has a negation some requirement keeps it. Possible in the code, did not occur in the saved requirements.
- Fix cost if wanted: 233 runs touched by M7-M9 (34 dev, 199 test). About 2,600 Jev answers (about $0.40, inside the $1.71 left under the cap), Qwen on the GPU for those runs, about 4.8 GB of test trajectories re-downloaded, and the dev cut-offs refit, so every reported test number would be recomputed. Not done; reported as limitations.
