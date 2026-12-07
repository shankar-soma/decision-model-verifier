# Methods Review Report — Round 1
Date: 2026-12-06
Project: Decision Models as Verifiers for Web Agents (`decision-model-verifier`, branch `claude/research-methods-audit-e4adbf` at `95f3267`)
Paper audited: `paper/icml/main.tex` (the current ICML-format report; README still points to the older `paper/main.tex`)
Primary language: Python 3.13 (numpy 2.2.6, scipy 1.16.2, scikit-learn 1.7.2)

## Preliminary Assessment: Minor Revisions

No critical findings; 5 major findings, all addressable without changing the research design.

## Summary

This is a predictive/measurement study, not a causal one. The authors compare verifiers of recorded web-agent runs on AgentRewardBench: Jev, a decision model, reading a short record or a run graph, against Qwen3.8-27B and the judges released with the benchmark. The design is unusually careful. Choices are fixed on development data, intervals come from a task-clustered bootstrap, the paper lists every use of the test split, and it reports its own data bug (goal reuse) with before and after numbers. **Every headline number I checked replicates exactly from the saved model responses.** My replication re-implemented the label loader, thresholds and metrics with pandas and scikit-learn, without importing the authors' metric code. The numbers checked: Jev record F1 73.2 / AUROC .908, Jev raw 71.7 / .911, Qwen raw 73.4 / .873, side effect per change 36.4 / .726, graph per-requirement min .893, frozen looping .927 / F1 88.2, and midterm rule .918 / F1 88.6. All 33 unit tests pass. The data counts match the paper: 195 dev runs with 60 successes, 1,106 test runs with 295 successes, 72 side effect positives in 1,105 runs, 584 looping runs, and 93% of looping runs unsuccessful.

The problems are about reproducibility and output automation, not the core results. (1) The authors' own `python -m verifier reproduce` **does not finish with "every rebuilt value matches"**, as the README says it should. A later change to task grouping (VisualWebArena twins merged in `verifier/metrics.py:33`) also changed the Stage 1 bootstrap and the 50 random splits. The Stage 1 confidence intervals and several split-sensitivity numbers in the paper and README no longer come out of the current code. For example, "the full system beat Jev alone in 36% of splits" now gives 14%, and the F1 range "68.7 to 74.4" now gives 66.7 to 73.9. (2) Stage 2 (the graph verifier and every follow-up) cannot be rebuilt from the repository. The scripts read the git-ignored `outputs/graph/`, and the graphs, the graph Jev cache, embeddings, requirements, checklists and contracts are not committed. (3) Every number in the paper is typed by hand. That is how the drift in (1) went unnoticed.

On methods, one framing problem matters. The abstract and conclusion say the graph "detected looping far better than any signal the record had" and that the record "never scored looping". The Stage 1 record pipeline already computed `repeated_ngrams`, the midterm rule, and used it as a feature. That count ties the graph on test (.918 vs .927). Within unsuccessful runs only it ties exactly (.898 vs .897, my check). Part of the pre-registered looping gain (+0.088) comes from using a binary detector's AUROC as the baseline. The paper concedes most of this in §"The midterm looping rule", but the abstract, contributions and conclusion should say the same thing.

## Audit 1: Code Review

Scripts reviewed, starting from the headline result: `verifier/data.py`, `metrics.py`, `pipeline.py`, `combiner.py`, `runner.py`, `report.py`, `reproduce.py`, `models.py`, `graph/score.py`, `graph/stage.py` (scoring, freezing, test), `graph/fasr_eval.py`. The other graph follow-up scripts were checked only by tracing their outputs (Audit 4).

Checks that passed:
- **Missing values / unsure labels.** Unsure primary labels are dropped (`data.py:132-146`). Graph scoring drops unlabeled runs per label with `y >= 0` (`stage.py:487`). Side effect and looping use only runs that also have a success label, as the paper says.
- **Merges.** The split join keys on the base task id after removing `.resized` and `.improved`. My pandas re-implementation used `validate="many_to_one"` and found no run without a split.
- **Seeds.** Every stochastic step is seeded: the bootstrap (`random.Random(0)`), timing samples (11), spot checks (3), released-usage samples (5), random dev splits (seed 0–49) and audit sheets (0). Model calls use temperature 0.
- **Leakage.** Thresholds, prompts and variants are fit on dev. Graph test scoring runs only when no test report exists yet (`stage.py:554`). GPT sees only the task text. The verifier never sees labels, reward or agent reasoning.
- **AUROC** (`metrics.py:23`, `stage.py:538`) counts ties as half, which matters because Jev returns 2-decimal probabilities. The FASR bound is correct: a 10% certificate needs 29 accepts with no errors, which I checked.

### Critical Findings
None.

### Major Findings
| File | Line | Severity | Description |
|---|---|---|---|
| `verifier/metrics.py` | 33–46 | MAJOR | `task_group` now merges `visualwebarena.N` and `.resized.N`. It is shared by Stage 1 (`report.py:159`, `folds.py`, `followup.py`) and by the random splits in `combiner.dev_folds(seed)` (`combiner.py:224`). The change was made after the Stage 1 results in `results/main/` were saved, so those results can no longer be rebuilt (see Audit 3). The paper's Stage 1 intervals still treat the 92 test twin pairs as separate tasks (392 clusters, against 300 in Stage 2), which the authors themselves call wrong in §Decisions. |

### Minor Findings
| File | Line | Severity | Description |
|---|---|---|---|
| `verifier/metrics.py` | 16–20 | MINOR | `best_threshold` puts the cut halfway between dev scores. Test scores that fall in that gap decide the test F1. Graph whole-run (wording 1): dev cut 0.265 gives test F1 73.4, while an equally good dev cut of 0.295 gives 71.1. Side effect per change: 36.4 against 36.2. The paper uses "73.2 against 73.4" as evidence of a tie, but the difference is inside the noise from where the cut is placed. Report F1 as secondary, or give the range over dev-equivalent cuts. |
| `verifier/combiner.py` | 279–298, 322 | MINOR | The penalty strength C, the centre `c`, the cascade width and the final threshold are all chosen on out-of-fold scores, then applied to a model refit on all of dev. The refit model's scores are calibrated differently from the out-of-fold scores. This may add to the gap between dev F1 (76.0) and test F1 (69.9). The full system is already reported as not kept, so the impact is small. |
| `data/dev_folds.json` | — | MINOR | The saved Stage 1 folds put all 8 dev twin pairs in different folds. Out-of-fold scores leak between identical tasks. The paper discloses this. |
| `verifier/report.py` | 122–125, 184 | MINOR | A missing released-judge verdict is silently counted as "not success" (`.get(judge, False)`). Side effect verdicts are dropped only below 95% coverage. Report how many runs are missing. |
| `verifier/data.py` | 121–129 | MINOR | `read_jsonl` silently skips lines that do not parse. Offline mode then fails loudly on any missing answer, so results are not silently changed, but the skip should be counted and logged. |
| `verifier/__main__.py` | 40 | MINOR | The default is hard-coded to `--scratch D:/arb_tmp`. |
| `verifier/graph/fasr_eval.py` | 15 | MINOR | The docstring says the script writes `paper/icml/figs/fasr_reach.pdf`. It does not; `paper/icml/figs/fasr_reach.py` does. |

## Audit 2: Cross-Language Replication

R is not installed on the audit machine (`which Rscript` → none). In its place I ran an **independent Python re-implementation**: `code/replication/replicate_headline.py`. It uses pandas for labels and scikit-learn for AUROC, F1 and thresholds, does not import `verifier/`, and uses its own task-clustered bootstrap. Output: `code/replication/replication_output.csv`.

### Divergences Found
| Quantity (test) | Paper / authors' code | Independent replication | Difference |
|---|---|---|---|
| Jev record success F1 / AUROC | 73.2 / .908 | 73.209 / .908 | 0.000 |
| Jev record F1 95% CI | [67.8, 77.7] | [67.4, 77.9] (other RNG, twins merged) | ≤ 0.4 pt (expected) |
| Jev raw F1 / AUROC | 71.7 / .911 | 71.656 / .911 | 0.000 |
| Qwen raw F1 / AUROC | 73.4 / .873 | 73.367 / .873 (authors' cut) | 0.000 |
| Qwen record F1 / AUROC | 71.3 / .846 | 71.301 / .846 | 0.000 |
| Side, Jev per change F1 / AUROC | 36.4 / .726 | 36.364 / .726 (authors' cut); 36.242 (own cut rule) | 0.000 / 0.12 pt |
| Side, Jev whole run (record) | 26.3 / .691 | 26.277 / .691 | 0.000 |
| Graph per-req. min (frozen) F1 / AUROC | 71.1 / .893 | 71.119 / .893 | 0.000 |
| Graph per-req. mean AUROC | .913 | .913 | 0.000 |
| Graph whole-run w1 AUROC / F1 | .908 / 73.4 | .908 / 71.1 (own cut ≥ .30; authors' midpoint .265) | F1 2.3 pt: cut placement only (see Audit 1) |
| Graph looping frozen F1 / AUROC | 88.2 / .927 | 88.194 / .927 | 0.000 |
| Midterm rule F1 / AUROC | 88.6 / .918 | 88.576 / .918 | 0.000 |

No coefficient-level divergence above 0.01. The only differences come from where the threshold is placed between two dev scores, not from bugs.

Extra robustness check (`code/replication/loop_conditional.py`): looping AUROC among the **811 unsuccessful** test runs (546 looping).

| Score | AUROC, all runs | AUROC, failed runs only |
|---|---|---|
| Frozen graph (wording 1) | .927 | .897 |
| Midterm n-gram count (Stage 1 feature, no model) | .918 | .898 |
| Detector (a), binary | .839 | .790 |
| 1 − success (record) | .832 | .769 |

The looping signal is real: it is not just a way of spotting failed runs. The graph and the free rule are tied.

## Audit 3: Directory & Reproducibility

### Checklist Results
- [~] **All paths relative.** Mostly yes. Exceptions: the `D:/arb_tmp` default, and Colab `/content/...` paths in the notebook, which the README asks users to edit.
- [~] **Master script.** `python -m verifier reproduce` covers Stage 1 only. There is no master script for Stage 2 or the follow-ups (about 20 separate `python -m verifier.graph.*` commands).
- [~] **README with reproduction steps.** Thorough for Stage 1. It has no Stage 2 section; the paper's own `\todo` says so. It points to `paper/main.tex` rather than `paper/icml/main.tex`.
- [~] **Dependencies documented.** `requirements.txt` exists but has no upper pins, even though the authors note that scikit-learn versions change the fold split. It lists `vllm==0.34.0`, which is needed only for Path B. vLLM ships Linux wheels only, so `pip install -r requirements.txt` for the free CPU Path A will very likely fail on Windows and macOS, the platforms the README targets with PowerShell instructions. I did not run a clean install. `pytest` is not listed.
- [x] **Random seeds** set everywhere checked.
- [x] **Data source documented** (`DATA_TERMS.md`, Hugging Face snapshot command, terms of use).
- [x] **Output directories** created by code (`mkdir(parents=True)`). Reproduce refuses an existing folder.

### Findings
1. **MAJOR. The free reproduce path fails its own check.** I ran `python -m verifier reproduce` into a scratch folder. Result: `config.json` 0 of 422 differ; `test_report.json` 88 of 508 differ; `followup.json` 16 of 114; `qwen_per_change.json` 32 of 96; `folds.json` 435 of 564. Final line: `RESULT: some values differ, see above.` All the `test_report` and `followup` differences are confidence-interval bounds. Every point estimate matches. The `folds.json` differences change numbers printed in the paper and README:

   | Claim (paper §"Sensitivity to the development split", README) | Published | Rebuilt with current code |
   |---|---|---|
   | Full system F1 range over 50 splits | 68.7–74.4 | 66.7–73.9 |
   | Full system beats Jev alone | 36% of splits | 14% |
   | Removing change list lowers F1 | 90%, median 3.0 pt | 84%, median 2.1 pt |
   | Removing rule features lowers precision | 96%, median 8.2 pt | 98%, median 5.8 pt |
   | Plain average beats fitted combiner | 94% | 100% |
   | Removing second judge, worst F1 change | −4.6 | −1.1 |

   The qualitative conclusions hold, and are slightly stronger against the full system. But the published files and the code disagree. Either regenerate `results/main/*.json` and the paper numbers with the current grouping, or add a flag that restores the old grouping for Stage 1.
2. **MAJOR. Stage 2 cannot be reproduced from the repository.** Every `verifier/graph/*` script and every `paper/icml/figs/*.py` script reads `outputs/graph/`, which is git-ignored. `results/graph/` holds only the final JSONs and the answer files. These are missing: `graphs_{dev,test}.jsonl` (needed by `_variants` for side-effect events and loop steps), the graph `jev_responses.jsonl`, page embeddings, requirements, checklists, contracts, C2 relevance scores, and `side_c1_answers.json`. The paper's Code section is stale in two ways. It says `results/graph/` is "not yet in the repository", but part of it is now committed. It names commit `817da2f` as the code behind the results, but `fasr_eval.py` came after that commit. I could recompute graph success and looping from `answers_*.json` (Audit 2), but not side effects or any follow-up.
3. MINOR. `results/released/README.md`, linked from the README, does not exist.
4. MINOR. The repository root and `paper/` hold stale artifacts: `CMSC848N_Research_Project.zip`, two root PDFs, three Overleaf zips, and `main.before_rewrite.tex`. A reader cannot tell which report is current.

## Audit 4: Output Automation

### Tables Verified
I traced every table in `paper/icml/main.tex` to a saved file. Values match to the printed precision, except where noted.

| Table | Source | Status |
|---|---|---|
| tab:data | `official()` counts | ✔ (195/60/195/12/92; 1,106/295/1,105/72/584) |
| tab:success, tab:paired, tab:cost, tab:side, tab:sidepaired, tab:ac, tab:abl, tab:bench | `results/main/test_report.json`, `followup.json`, `per_change/qwen_per_change.json` | ✔ point estimates; ✘ CIs not rebuilt by current code (Audit 3.1); released-judge rows and paired GPT-4o comparison need judge files that are not redistributed, so they are "not rebuilt" |
| tab:devvariants | `results/graph/scores_dev.json` | ✔ |
| tab:graphtest, tab:goalfix | `results/graph/test_report_graph.json` | ✔ (after-fix values); before-fix column cannot be traced, because no before-fix file is committed |
| tab:threeinputs, tab:fasr, FASR text | `results/graph/fasr_eval.json` | ✔ (graph tokens 12,509 over 1,106 runs) |
| tab:checkeval, tab:checkversions | `results/graph/checklist_eval_v7.json` | ✔ AUROCs; versions v1–v6 not traceable to committed files |
| tab:render | `results/graph/render_eval_v1.json` | traced by file name, not re-run |
| tab:c1side, tab:c1loop | `side_eval_c1.json`, `loop_eval_c1.json`, `commit_clean.json`, `contract_eval.json` | ✔ (.745, .762, .714, .732 …) |
| tab:embed, tab:revisits, tab:midtermloop | `embed_eval.json`, `revisits_eval.json`, `midterm_loop.json` | ✔ |
| tab:domains, tab:domainbest | `domain_eval.json`, `domain_all.json/.md` | traced by file name; the paper cites `outputs/graph/domain_all.md`, but the committed copy is in `results/graph/` |

### Figures Verified
- Stage 1 figures: `verifier/figures.py` reads `results/` and writes to `paper/figs/` by default. **The ICML paper includes `paper/icml/figs/`**, so regenerating does not update the paper. The two copies already differ in size (for example `graph_render.pdf`: 18,221 against 18,210 bytes). `fold_splits.pdf` is drawn from the published `folds.json`, which the current code does not reproduce.
- Graph figures (`verifier/graph/figures.py`) default to `paper/figs` and read `outputs/graph`. `fasr_reach.py`, `example_graph.py` and `system_diagram.py` write to the current directory and read `outputs/graph`. None of them can run from a clean clone.
- I did not re-run the figures, because their inputs are missing. Runtime check skipped for that reason.

### Hardcoded Numbers Found
- **MAJOR.** Every number in `paper/icml/main.tex` is typed by hand: all 20+ tables, the abstract and the running text. The only generated inclusion is `figs/perchange.tex`. Audit 3.1 shows the cost: the paper's split-sensitivity numbers drifted from the code with no warning. Generate the tables (or a `\newcommand` macro file) from the result JSONs.
- MINOR. A small inconsistency in the text: "With 60 development successes, no method's bound falls below 17%; the lowest are Qwen (16.9%…)".
- MINOR. Unresolved `\todo{}` placeholders: Individual Contributions, AI-assistance paragraph ("authors confirm"), and the artifact list.

## Audit 5: Methods

The design is descriptive and predictive, so this audit covers validation, overfitting, leakage and selective reporting rather than identification.

### Identification Concerns
Not applicable (no causal claim). Validity concerns specific to this design:
- **MAJOR. Looping framing.** The abstract says the record "never scored" looping. The contributions and conclusion say the graph "detected looping far better than any signal the record had". But the Stage 1 record pipeline computed `repeated_ngrams` (`data.py:180`) and fed it to the full system. That count ties the frozen graph: .918 against .927 overall, and .898 against .897 on failed runs only. The pre-registered baseline, detector (a), is a 0/1 score, and AUROC structurally penalises a binary score against a continuous one. So the headline "+0.088 [+0.071, +0.107]" overstates the graph's gain, and so does "detected looping far better". Fix the abstract, contributions and conclusion to match §"The midterm looping rule". Use the count rule as the looping baseline throughout. Compare binary baselines by F1, or at a matched operating point.
- **Side effect axis B** changes scope and definition together (per change "did it change" against whole run "could lead to"). The paper discloses this. The 10.1-point F1 gain is not evidence for asking once per action.
- **Labels.** One primary annotator. The label definitions differ from the prompts' (infeasible-task submissions on ServiceNow). The paper discloses both.

### Inference Concerns
- **Clustering.** The task-clustered bootstrap is the right approach. Stage 1 (published) and Stage 2 define clusters differently: 392 against 300 test tasks. Use one definition and regenerate.
- **Multiplicity.** Dozens of uncorrected AUROC comparisons, about 30 per-website comparisons, and "best of 31 methods per site" (tab:domainbest). The paper says this, but tab:domainbest is still pure selection on test and is best moved to an appendix.
- **Few positives.** Side effect thresholds rest on 12 dev positives in 51 task clusters. The FASR certification rests on 60 dev successes. Both are disclosed, and the FASR analysis correctly concludes that nothing can be certified.
- **Repeated test use.** The test split was used five or more times, all disclosed in §"How the test split was used". This is the paper's strongest point on transparency.
- **F1 point estimates** depend on where the cut sits inside dev gaps (Audit 1). Treat F1 ties within about 2 points as uninformative. AUROC is correctly the primary metric for Stage 2.

### Robustness Gaps
- **The conclusion's "simpler setup" is built from post-hoc, test-reused choices.** These are C1 harm only with no visits (chosen from 11 variants on the same runs), the commit-edge cleanup rule (written after looking at false positives), and frozen graph plus revisits. The summary table marks these with †, but the Conclusion presents them as recommendations without that caveat. Label them exploratory there as well.
- **Embedding complementarity test.** An equal-weight percentile mean of a strong score (.904) and a near-chance signal (.49–.59) must lose AUROC. So "adding any of them makes it worse" follows from the weighting. The standalone AUROCs support "no success signal". The combination test does not add evidence. Use a small fixed weight, or a dev-fitted one, if complementarity matters.
- **Jev on the record was never asked the looping question.** The paper says so. That is the missing control needed to say whether the graph helps the decision model on looping.
- **Selective reporting.** I found no outcomes computed and then hidden. The code computes extra variants (for example `"  main without checklist"`), and the paper reports all of them in tab:graphtest and tab:devvariants. The one gap is the before-fix result files, which the paper cites but the repository does not contain.

## Recommended Actions
1. **(MAJOR)** Make `python -m verifier reproduce` pass again. Either regenerate `results/main/{test_report,followup,folds}.json` and `per_change/qwen_per_change.json` with the current twin-merged grouping and update every Stage 1 CI and split statistic in the paper and README (36% → 14%, 68.7–74.4 → 66.7–73.9, and so on), or add a `--legacy-groups` switch for Stage 1. Treat a non-matching run as a failed release check.
2. **(MAJOR)** Commit the Stage 2 inputs needed for an offline rebuild (`graphs_{dev,test}.jsonl`, graph Jev cache, requirements, checklists, contracts, relevance scores, embeddings cache, `side_c1_answers.json`, before-fix result files), within the dataset's terms. Point the graph scripts at `results/graph`, or add `--out`. Add a `reproduce-graph` stage and a README section. Remove the stale `\todo` and commit hash from the Code section.
3. **(MAJOR)** Rewrite the looping claims in the abstract, contributions and conclusion. Make the `repeated_ngrams` count (already in the Stage 1 record) the looping baseline, report the conditional-on-failure AUROC, and stop using AUROC for binary baselines.
4. **(MAJOR)** Generate every table and in-text number from the result JSONs (a `numbers.tex` macro file or table emitters). Make the figure scripts write to `paper/icml/figs/`, and delete the duplicate `paper/figs/` copies.
5. **(MAJOR)** Split `requirements.txt` into `requirements.txt` (CPU Path A, with versions pinned to those tested, plus `pytest`) and `requirements-gpu.txt` (`vllm==0.34.0`). Test Path A on a clean Windows or macOS environment.
6. (MINOR) Mark the Conclusion's recommended setup as exploratory. Move tab:domainbest to an appendix. Replace the equal-weight embedding combination with a fixed small weight, or drop the "makes it worse" claim.
7. (MINOR) Report F1 sensitivity to cut placement (midpoint against observed value), or use the observed-value rule. Present F1 ties within about 2 points as such.
8. (MINOR) Fix the README link to `paper/icml/main.tex`, add the missing `results/released/README.md`, remove the stale zips and PDFs, fix the "below 17%" sentence and the `fasr_eval.py` docstring, drop the `D:/arb_tmp` default, log the lines `read_jsonl` skips, and count runs missing released-judge verdicts.
9. (MINOR) Resolve the `\todo` placeholders (contributions, AI use, artifacts) before submission.

---
*Auditor files (no author code was modified):* `code/replication/replicate_headline.py`, `code/replication/loop_conditional.py`, `code/replication/replication_output.csv`. The reproduce run was written to a scratch folder outside the repository.
