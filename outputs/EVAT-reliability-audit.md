# EVAT decision-model verifier · Bug and reliability audit

**Scope.** Current working tree on branch `surendra`, base commit `c3c83c6`, including local edits to the audit-sheet generator and the untracked Pareto analysis. File references are relative to the repository root. No implementation fixes were applied.

**29 findings.** Nine High, seventeen Medium and three Low. The strongest direct evidence is a failed reproduction that exits successfully, a passing GPT-4o comparison with zero reference verdicts, and a page-content ablation that sends the full record to Qwen on 317 test runs.

**Verification.** I traced trajectory parsing, record and graph construction, model dispatch, restart caches, development calibration, held-out scoring, released-judge ingestion and report generation. I ran the offline reproduction against the bundled results on Windows with Python 3.13.7, NumPy 2.2.6, SciPy 1.16.2 and scikit-learn 1.7.2. The first pytest run had 32 passes and one fixture failure under a long Windows temporary path. The failing integration test passed with a shorter temporary root. HTTP calls in the offline-control probe were intercepted locally. Counts below come from the supplied files or the explicit fixture described.

## Status (updated 2026-12-07)

The findings below are kept as written. This table says what has happened to each since.

| Finding | Status | Where |
|---|---|---|
| H1 released-judge comparison with no reference verdicts | Fixed: needs at least 95% coverage per judge | 7152742 |
| H2 page-content ablation gives Qwen the full record | Labelled, not re-run: the change-list and page-content ablations are marked "Jev only" in both paper drafts (re-running needs Qwen on the GPU) | 061c002 |
| H3 `--offline` graph commands can send requests | Fixed: missing requirements, embeddings or graphs stop the command before any request; `domain_all` reads saved vectors only | this change, tests/test_offline.py |
| H4 live collection can reuse mock answers | Fixed: mock answers are tagged and real runs refuse them | 7152742 |
| H5 regenerating audit sheets erases labels | Fixed: label CSVs are never overwritten | 7152742 |
| H6 rebuild compares different resampling | Resolved by the rebuild with the released judge files | 7152742 |
| H7 dev folds split equivalent tasks | Fixed: folds keyed by task group (`data/dev_folds.json`) | 7152742 |
| H8 graph calibration accepts test labels | Fixed: graph-score fits on dev only; the frozen config records `fitted_on` | 7152742 |
| H9 reproduce returns success on failure | Fixed: exits 1 on a difference, a missing entry or nothing compared | 7152742 |
| M1 timing calls bypass the dollar limit | Open | |
| M2 scaling uses held-out folds | Fixed: scaler fitted on each fold's training rows (full system 70.4 -> 72.4) | 061c002 |
| M3 response ids omit part of the request | Open | |
| M4 preparing from a summary cache | Open | |
| M5 interrupted JSONL write loses the next answer | Fixed: every appender repairs a cut-off last line first (`verifier.data.open_append`); reading survives invalid UTF-8 | this change, tests/test_jsonl_append.py |
| M6 failed graph rebuild replaces a good split | Open | |
| M7 page keys without the host | Measured, not fixed: 11/195 dev runs (exact), about 55 test; reported as a limitation | 061c002, results/group_b_prevalence.txt |
| M8 field values cut at a comma | Measured, not fixed: record text changes in 22/195 dev runs, no change list changes | same |
| M9 capped change list keeps old references | Measured, not fixed: 3 runs, 12 references | same |
| M10 requirement drops a negation | Measured: 0 runs in the saved requirements (the check catches the audit's example) | same |
| M11 re-display diagnostic skips a state | Open | |
| M12 released-judge schema from one file | Open | |
| M13 Pareto pricing omits test goals | Fixed: prices all 623 test goals | 7152742 |
| M14 missing caches look free on the Pareto plot | Fixed: pareto stops on a missing cache | 7152742 |
| M15 binomial bound overflows | Fixed: beta quantile | 061c002 |
| M16 fetch resume loses the record check | Open | |
| M17 side-effect labels reread per candidate | Open (speed only) | |
| L1 follow-up ignores `--bootstrap` | Fixed: both follow-ups use it; AUROC differences use at most 1,000 of them (`AUROC_RESAMPLES`) | this change |
| L2 bad timing sample sizes fail late | Open | |
| L3 timing completeness by call type | Open | |

Fixing M7-M9 would change the record text, so the saved answers for 233 runs and the dev cut-offs would all have to be redone; see `docs/experiment_log.md` (2026-12-07, group B).

## Critical / High

### H1. Released-judge comparisons can pass with zero reference verdicts · High

**Location**  `verifier/report.py:181–186, 218–221` · report  
`verifier/report.py:121–125` · side_report

**What happens.** Missing success votes become False for every missing run. An entirely absent reference judge becomes an all-negative classifier with F1 zero. The resulting difference can make the preset comparison pass. The side-effect comparison also fills missing votes with False once coverage reaches 95%. In an offline report run with both reference files empty and 20 bootstrap replicates, the criterion returned passed=True. The bundled report records False.

**How to trigger it.** Supply an otherwise valid --judge-cache containing two empty JSONL files, or one missing the configured GPT-4o judge. Run report with the bundled model results and frozen config.

**Suggested fix.** Validate coverage per judge. Require the expected cohort for the preset criterion. For an explicitly partial comparison, score both models on the identical available keys and publish the denominator.

### H2. The page-content ablation gives the second judge the full record · High

**Location**  `verifier/combiner.py:39–40, 112–113, 135–138` · VARIANTS, second_scores, score_variant  
`verifier/runner.py:109–112` · collect_all

**What happens.** Jev receives record_nopages, but every non-raw variant uses Qwen’s ordinary record score when escalated. In the saved page-content ablation, 317 of 1,106 test runs (28.7%) took this path. Its 73.1 F1 cannot establish the effect of removing page content throughout the system.

**How to trigger it.** Inspect the saved second_judge_share for - page content and trace the arm used by second_scores. The same routing applies to - change list, whose saved test escalation share is zero.

**Suggested fix.** Collect Qwen scores on the same ablated arm and refit its cascade. If the experiment intentionally ablates only Jev’s input, label the existing result accordingly.

### H3. Offline graph commands can send external requests · High

**Location**  `verifier/graph/stage.py:334–347, 527–530` · ask_stage, fetch_build_stage  
`verifier/graph/requirements.py:122–135` · extract_all  
`verifier/graph/embed.py:48–59` · vectors  
`verifier/graph/fetch.py:59–65` · fetch_build

**What happens.** graph-ask applies --offline only to Jev. Missing requirements or embeddings reach OpenAI first. I intercepted a chat HTTP attempt with --offline, a dummy credential and one uncached synthetic goal. graph-fetch-build also requests the remote listing before checking completed graphs. The saved-cache-only domain analysis calls the same embedding writer on a miss (verifier/graph/domain_all.py:102–105).

**How to trigger it.** Use graph-ask --offline on a prepared graph with a missing requirement or action embedding and an available API key. For graph-fetch-build, setting --offline still enters listing().

**Suggested fix.** Propagate a cache-only transport policy to every client. List the missing keys locally and exit before any request. Reject incompatible fetch flags or support verified local manifests.

### H4. A live collection can silently reuse mock answers · High

**Location**  `verifier/runner.py:22–39, 48–53, 59–62` · Runner.__init__, job, send, collect  
`verifier/requests.py:51–52` · request_id

**What happens.** Mock and live requests use identical IDs, the same response files and the same derived configuration paths. A live run can report success while using synthetic responses. A local probe returned the literal mock response and made zero real-client calls.

**How to trigger it.** Collect a record success request with --mock, remove the flag, and collect the same request in the same --out directory.

**Suggested fix.** Give mock runs a separate cache and derived-output namespace. Store the backend mode in a run manifest and reject mixed-mode resumes.

### H5. Regenerating the hand-audit sheets erases completed labels · High

**Location**  `verifier/graph/audit_sheets.py:88–96, 114–139, 150–167` · main

**What happens.** All three human-editable CSVs are opened in write mode and generated with blank annotation cells. Rerunning the generator destroys completed judgments and notes. A failure halfway through can leave different sheets from different generations.

**How to trigger it.** Fill a category, offending step, claim verdict or note in an audit CSV, then rerun python -m verifier.graph.audit_sheets in that output directory.

**Suggested fix.** Preserve annotations by stable run key and claim/change identifier, or create a fresh version by default. Validate the merged sheets before replacing them atomically.

### H6. The documented rebuild compares different resampling protocols · High

**Location**  `verifier/metrics.py:33–46` · task_group, task_samples  
`verifier/combiner.py:18–28` · dev_folds  
`verifier/folds.py:28–34` · run  
`verifier/reproduce.py:71–78` · run

**What happens.** The current bootstrap and seeded folds group resized VisualWebArena twins. Bundled Stage 1 outputs were produced under the older grouping. The offline rebuild found 435 differences in folds.json, 32 in qwen_per_change.json and 16 in followup.json. The full-system minimum F1 changed from 68.74% to 66.67%. For Jev raw F1, restoring the old grouping reproduced both published confidence limits exactly.

**How to trigger it.** Run python -m verifier reproduce against the saved responses, using the default bootstrap count and a new output folder.

**Suggested fix.** Version the resampling protocol with each result bundle. Preserve a legacy reproduction path or regenerate and label the affected tables and figures under the corrected protocol.

### H7. The published development folds split eight equivalent tasks · High

**Location**  `verifier/combiner.py:18–24` · dev_folds  
`data/dev_folds.json`  
`tests/test_scoring.py:49–57` · test_saved_folds_cover_dev_and_keep_tasks_together

**What happens.** The default fit looks up raw task IDs. Eight canonical VisualWebArena tasks spanning 24 development runs occur across more than one fold. For example, the two forms of visualwebarena.118 occur in folds 3 and 4. A model can see an equivalent goal when predicting its held-out fold. The existing test compares raw IDs and passes.

**How to trigger it.** Group the output of dev_folds(list(official('dev'))) by metrics.task_group(key) and count distinct fold numbers per group.

**Suggested fix.** Freeze new folds by canonical task, assert one fold per canonical key and rerun development selection. Store the original split separately for historical reproduction. This finding concerns development folds; the canonical dev and test task sets in this checkout are disjoint.

### H8. Graph calibration accepts test labels and can freeze them for subsequent evaluation · High

**Location**  `verifier/__main__.py:39` · parse  
`verifier/graph/stage.py:476–504, 516–524, 553–560` · score_stage, test_stage

**What happens.** graph-score uses the caller’s split for variant selection and threshold fitting, then writes the generic frozen_config.json. graph-test accepts that file without checking which labels produced it. A test-split fixture passed through the actual scoring and write path. All three thresholds in the supplied graph config matched development-derived cuts in my check.

**How to trigger it.** Run graph-score --split test in a fresh calibration folder with test artifacts, or use --refit. A small split reproduces the write. On the full split, the separate binomial overflow below can interrupt it first.

**Suggested fix.** Reject non-dev splits before score_stage reads labels. Record the split and input/config fingerprints and verify them before graph-test scores any run.

### H9. The reproduction command returns success for failed verification · High

**Location**  `verifier/reproduce.py:22–28, 37–44, 71–79` · differences, compare, run

**What happens.** compare() accepts arbitrary absent sections, including every metric. Comparing a published systems section to {} returned True with zero values compared. Even detected numeric mismatches only change printed output. The actual failing rebuild exited with process status 0.

**How to trigger it.** Compare a nonempty published report to {}. Independently run the default rebuild with the supplied files and inspect its exit status.

**Suggested fix.** Allowlist only documented optional released-judge fields, require nonempty coverage of mandatory metrics and exit nonzero when any mandatory field is absent or outside tolerance.

## Medium

### M1. Jev timing calls bypass the dollar limit · Medium

**Location**  `verifier/pipeline.py:58, 78–94` · collect_stage, timing  
`verifier/runner.py:62–67` · collect

**What happens.** The budget guard covers ordinary collection. Timing sends up to three extra Jev calls per sampled run directly and stores usage separately. The supplied timing file contains 927,376 Jev input tokens excluded from the budget ledger, about $0.039 at the repository’s configured price.

**How to trigger it.** Resume with ordinary answers cached, missing timing entries, an available credential and --jev-budget 0. collect has no pending jobs to budget, but timing calls send().

**Suggested fix.** Use one spend ledger and reservation path for all dispatches, including timing and retries. Reserve a conservative bound before dispatch and reconcile actual usage.

### M2. Cross-validation scales features using held-out folds · Medium

**Location**  `verifier/combiner.py:79–98` · fit_logistic

**What happens.** The standardization mean and deviation come from all development rows before splitting. With L2 regularization, held-out feature variance can change fitted coefficients, out-of-fold scores and selection of C. The holdout’s feature distribution influences its own evaluation.

**How to trigger it.** Place extreme feature values in one held-out fold and compare the existing OOF scores to a scaler fitted on each training fold.

**Suggested fix.** Fit a scaler and logistic regression together inside each fold. Refit both on all development rows only after selecting C.

### M3. Response IDs omit part of the actual LLM request · Medium

**Location**  `verifier/requests.py:41–52` · system_prompt, request_id  
`verifier/models.py:72–83` · llm_request  
`verifier/runner.py:27–36` · job

**What happens.** The ID includes the question and user text, but omits the rendered system-prompt suffix, output limit and decoding options. Changing one can reuse an answer to the previous request. This matters for the repository’s documented switch from a 600-token to a 2,000-token limit.

**How to trigger it.** Keep the same output directory, model and record, change LLM_MAX_TOKENS or LLM_SUFFIX and collect again. The lookup ID stays the same.

**Suggested fix.** Hash a canonical serialized inference payload and parser version. Version the old IDs explicitly so published responses remain reproducible.

### M4. Preparing from a summary cache cannot restore full inputs · Medium

**Location**  `verifier/data.py:110–139` · Inputs.__init__, load, _prepare  
`verifier/__main__.py:54–59` · prepare_stage  
`verifier/runner.py:41–47` · send

**What happens.** When only runs.jsonl exists, its summaries count as prepared keys even when --cleaned is supplied. prepare reports completion without creating inputs.jsonl. A later missing model response needs text the summaries do not contain. I reproduced the missing output with a valid trajectory present.

**How to trigger it.** Keep runs.jsonl, remove inputs.jsonl in a scratch copy, then run prepare --cleaned against the original trajectories in the same output directory.

**Suggested fix.** Distinguish full-text and summary requirements. Make prepare materialize all missing text rows and reconcile summaries by key, while allowing summary-only offline scoring.

### M5. Interrupted JSONL writes can discard the next successful response · Medium

**Location**  `verifier/data.py:19–27` · read_jsonl  
`verifier/runner.py:74–90` · collect  
`verifier/graph/jev.py:49–67` · collect

**What happens.** Readers silently skip malformed lines and appenders do not repair the trailing record. Appending a valid result after a truncated final fragment joined the two objects into an unreadable line in my reproduction. Previously completed paid work is then missing on restart. Invalid UTF-8 tails can fail even earlier at read_text().

**How to trigger it.** Interrupt a writer before its trailing newline, restart it and append one complete result. Reload the cache and look for that second result.

**Suggested fix.** Recover only a damaged final record at a validated byte boundary before appending. Report interior corruption with its offset. Serialize writers when sharing a cache.

### M6. A failed graph rebuild replaces a good split with a partial one · Medium

**Location**  `verifier/graph/stage.py:23–51` · build_stage

**What happens.** The builder checks that paths exist, then truncates the existing graph file before parsing. Individual parsing/build errors are collected and skipped, and the stage returns normally even when zero graphs succeed. Later stages can consume incomplete inputs or fail on missing keys.

**How to trigger it.** Start with a valid built split, make one input file invalid JSON in a scratch copy and rerun graph-build. Inspect process status and key coverage.

**Suggested fix.** Build into a temporary file, validate exactly one graph per expected run and atomically replace the previous output only after success. Preserve the error summary and return a failing status otherwise.

### M7. Hostless page keys merge evidence from different websites · Medium

**Location**  `verifier/records.py:16–20, 122–129` · short_url, render

**What happens.** The renderer uses a display path as the key for page identity and for excluding the final URL. A visit to one site can overwrite or exclude a page from another site at the same path/query. The saved graphs contain 66 runs with at least one path/query shared by different hosts.

**How to trigger it.** Visit https://a.example/item and end on https://b.example/item with different page text. The first page is excluded from the earlier-pages section.

**Suggested fix.** Use an origin-aware canonical URL for identity and final-page comparisons. Shorten URLs only for display and retain the origin when it disambiguates pages.

### M8. Commas in field values silently erase state changes · Medium

**Location**  `verifier/changes.py:42–50` · page_lines  
`verifier/records.py:70–80` · page_digest  
`verifier/graph/build.py:104–117` · state

**What happens.** Both parsers split the value at its first comma, including commas inside the quoted value. A textbox containing Boston, MA rendered as the unterminated value 'Boston. Changing it to Boston, UK produces the same extracted field and can suppress graph and record evidence.

**How to trigger it.** Use a textbox AX line with value='Boston, MA', clickable before the action and value='Boston, UK', clickable afterward.

**Suggested fix.** Parse the quoted value including escapes in one shared AX attribute reader. Cover comma-bearing addresses, monetary values and quoted strings.

### M9. Capping a change list corrupts cross-references in model inputs · Medium

**Location**  `verifier/changes.py:168–181, 207–208` · build_changes, listed, describe  
`verifier/data.py:85–90` · build_row  
`verifier/records.py:138–145` · render

**What happens.** same_as stores a number in the uncapped list. The renderer renumbers the selected changes but prints the original reference. I found 12 incorrect references in three saved graphs when rendered through the short-record selection. In webarena.583, one displayed C10 refers to itself even though its original target was omitted.

**How to trigger it.** Render a run with more than 12 changes where visibility selection drops an earlier entry referenced by a retained repeat.

**Suggested fix.** Map original IDs to displayed IDs after selection. If the prior entry is omitted, reference its original step or explicitly say it was omitted.

### M10. The requirement validator accepts an instruction with reversed meaning · Medium

**Location**  `verifier/graph/requirements.py:25–28, 48–61, 95–109` · content_words, check, extract  
`verifier/graph/stage.py:355–366` · ask_stage

**What happens.** Negation and one-character numbers do not participate in word coverage. For Do not delete the draft, the span delete the draft passed with 100% coverage and ok=True. The downstream judge can receive the opposite requirement in its checklist even though the original goal is also displayed.

**How to trigger it.** Call check('Do not delete the draft', ['delete the draft']). Analogous omissions are possible with a required quantity such as 2.

**Suggested fix.** Require preservation of polarity, quantities and scope in each extracted requirement. Flag ambiguous coverage before using the extracted span for a per-requirement verdict.

### M11. The re-display diagnostic skips the state that proves the agent left · Medium

**Location**  `verifier/graph/side_diag.py:92–105` · signs

**What happens.** The scan starts strictly after the action’s destination. When a write navigates from A to B and the next observation returns to A, the scan never sees B. Including the destination changed re-display counts in 92 labelled runs and flipped the binary flag in 20. The count AUROC moved from 0.5007 to 0.5094.

**How to trigger it.** Use a write edge from A to B followed immediately by a return to A, with no subsequent departure. signs() reports zero re-displays.

**Suggested fix.** Iterate from the destination state inclusively, handle a missing destination explicitly, and regenerate the diagnostic.

### M12. Released-judge import infers an entire judge’s schema from one file · Medium

**Location**  `verifier/released.py:65–83` · build

**What happens.** One missing, malformed or partially tagged judgment in the first folder suppresses every valid verdict for that judge. A two-folder fixture with one malformed sample and one fully tagged success produced zero exported rows.

**How to trigger it.** Place an invalid sample in the first sorted experiment/benchmark location for a generic judge and a valid answer in its second location. Run released.

**Suggested fix.** Parse files individually or select the parser by an explicit judge schema. Report attempted, valid and missing counts per judge; fail when a requested comparison has inadequate coverage.

### M13. Pareto pricing omits 231 distinct test goals · Medium

**Location**  `verifier/graph/pareto.py:66–83` · luna_requirements  
`verifier/graph/requirements.py:112–135` · run_goal, extract_all

**What happens.** The extractor bills per (task ID, goal text), but the cost calculation counts only the first goal for each task ID. There are 623 distinct test goals across 392 IDs. With the script’s own estimator, correcting the key changes mean input/output tokens per run from 74.7/26.9 to 155.4/72.8.

**How to trigger it.** Run luna_requirements() on the supplied cache and compare its seen set with run_goal(g) over the test graphs.

**Suggested fix.** Count the exact test (task, goal) pairs and validate their coverage. Persist actual provider usage on new runs so retry costs can be measured.

### M14. Missing graph caches produce apparently free methods on the Pareto plot · Medium

**Location**  `verifier/graph/pareto.py:45–63, 66–83, 123–153` · graph_tokens, luna_requirements, main  
`verifier/data.py:19–27` · read_jsonl

**What happens.** Missing graph cache files read as empty lists. Missing requests contribute zero tokens while the graph F1 values are hard-coded. A checkout with an existing empty outputs/graph folder can consequently generate high-F1 graph entries priced at zero and include them on the frontier.

**How to trigger it.** Use the supplied results plus an empty outputs/graph directory in an isolated checkout and run python -m verifier.graph.pareto. The expected request cache lives in the ignored outputs directory.

**Suggested fix.** Validate exact expected request/goal coverage for each method and read F1 from the matching score artifact. Mark incomplete methods unavailable and exclude them from frontier computation.

### M15. The main binomial bound overflows at the benchmark’s test size · Medium

**Location**  `verifier/metrics.py:53–61, 71–85` · upper_bound, curve, select_threshold  
`verifier/graph/fasr_eval.py:55–57` · upper_bound

**What happens.** Computing combinations as Python integers and multiplying by floats overflows for realistic accepted counts. upper_bound(811, 1106) raised OverflowError. curve computes all thresholds eagerly, so even a later stopping rule cannot avoid the failure.

**How to trigger it.** Call upper_bound(811, 1106), or evaluate a threshold curve that reaches that accept/error count.

**Suggested fix.** Use the stable scipy.stats.beta.ppf implementation already present in graph/fasr_eval.py. Share the boundary handling and test zero, all-error and large samples.

### M16. Fetching graphs can lose the record-identity check on resume · Medium

**Location**  `verifier/graph/fetch.py:69–95` · fetch_build

**What happens.** The graph and its record_text_matches check are written to different files. Resume treats a graph row alone as complete. A crash between durable writes can permanently skip the missing check. The final count uses only the checks present, and a False match does not fail the stage.

**How to trigger it.** Leave a graph row without its matching check row in a scratch output folder and resume. That run is excluded from todo and the printed denominator shrinks.

**Suggested fix.** Store the check with the graph in one committed record, or reconcile both files against the expected split before skipping. Fail validation on missing or false matches.

### M17. Each side-effect label lookup rereads both CSVs once per retained candidate · Medium

**Location**  `verifier/data.py:30–44` · official

**What happens.** The inner membership test calls official(split) anew for every candidate. One real official('test', 'trajectory_side_effect') call returned 1,105 labels and opened each CSV 1,106 times, for 2,212 file opens. Graph and reporting stages repeat this operation.

**How to trigger it.** Count Path.open calls while loading that label on the official test split.

**Suggested fix.** Compute success_keys = official(split) once before the comprehension. Intersect the two sets or dictionaries in memory.

## Low

### L1. Follow-up ignores the requested bootstrap sample count · Low

**Location**  `verifier/followup.py:65, 194` · run  
`verifier/__main__.py:35` · parse

**What happens.** Success and side-effect follow-ups call task_samples with its 2,000-sample default irrespective of --bootstrap. Some AUROC intervals additionally use slices of 1,000. The same CLI invocation can use different replication counts across analyses.

**How to trigger it.** Invoke followup with --bootstrap 20 and inspect the number of task_samples indices built for success and side effects.

**Suggested fix.** Pass the configured count to both calls. If AUROC needs a separate cap, record requested and effective counts in the output.

### L2. Out-of-range timing sample sizes fail after model collection · Low

**Location**  `verifier/__main__.py:34` · parse  
`verifier/pipeline.py:52–58, 78–85` · collect_stage, timing

**What happens.** The CLI accepts negative values and counts greater than the 1,106 test runs. random.sample then raises ValueError after the main collection stage has already run.

**How to trigger it.** Supply --timing-n 1107 or -1 to jev or llm. The error occurs at timing() even with ordinary responses cached.

**Suggested fix.** Validate the range against the split before any dispatch; document zero as the way to disable timing.

### L3. Checking timing completeness by number of call types accepts partial measurements · Low

**Location**  `verifier/report.py:35–45, 188–207` · per_call, report  
`verifier/pipeline.py:86–94` · timing

**What happens.** Five distinct call labels are treated as complete even if only one timing observation exists per label, or different arms covered different runs. An interrupted timing pass can therefore produce a cost table from a small, unmatched sample without the incomplete-timing message.

**How to trigger it.** Retain one timing_calls.jsonl row per expected call label and rebuild report. All five types pass the guard.

**Suggested fix.** Compare each call’s distinct run keys with the expected timing sample; report per-arm coverage and mark partial cost estimates explicitly.

## Unverified Areas & Next Checks

- **Live integrations.** Fresh inference on Jev, OpenAI and a GPU-hosted Qwen server, real billing reconciliation, and the full remote trajectory download were outside the local verification run. Exercise timeout, retry, incomplete payload and usage-reporting paths against controlled endpoints before an authorized live smoke test.
- **Research impact.** The existing graph configuration’s three thresholds match the current development-derived values. The impact of rerunning the leaked page ablation with the correct Qwen arm, refitting with canonical groups and per-fold scaling, and repairing the text extraction on final F1 remains unmeasured. Keep these reruns separate from the historical reproduction.
- **Raw judgments and crash recovery.** Released-judge export was tested on fixtures. Check per-judge coverage against the original judgments, then test interruption between each pair of cache/checkpoint writes and a concurrent resume in disposable directories.
- **First regression checks.** Require an empty reference cache to suppress the preset pass/fail decision, make failed reproduction exit nonzero, enforce a no-network transport in offline mode, and verify that a populated human audit row survives regeneration.

