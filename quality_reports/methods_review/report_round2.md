# Methods review, round 2: status of round 1 findings

Base: branch `surendra` (7152742) plus the uncommitted fixes on `claude/research-methods-audit-e4adbf`, 2026-12-06.

## Fixed

| Round 1 finding | Fix |
|---|---|
| `reproduce` mismatch after the twin-grouping change | Already fixed on `surendra` (results rebuilt, twin-grouped folds). Re-run: every rebuilt value matches, exit 0. |
| Stage 2 not reproducible | Already fixed on `surendra` (`outputs/graph` committed, `scripts/graph/README.md`). |
| Paper numbers typed by hand and stale (69.9, [64.3, 74.9], 392 tasks, 68.7–74.4, ablation table) | `verifier/paper_numbers.py` writes `paper/icml/generated/stage1_numbers.tex` (352 keys). `main.tex` and `main_v2.tex` use `\res{key}` for every Stage-1 number; a missing key prints `??key`. All 531 uses resolve. |
| Ablation and fold prose described the old split | Rewritten from the rebuilt results in both drafts: only the checklist and change-list F1 changes exclude zero, neither holds across the 50 splits, and the full system beats Jev alone in 14% of them. |
| Looping claim overstated | Reworded in `main.tex`: the record was never asked about looping; added the failed-runs-only check (`scripts/graph/loop_given_failure.py`): the graph and the free midterm count tie (.897 and .898). |
| `vllm` in `requirements.txt` | Split into `requirements.txt` (CPU, pinned ranges) and `requirements-gpu.txt`. |
| Hard-coded `D:/arb_tmp` scratch path | Now the system temp folder. |
| Figure scripts wrote to the working directory or the old `paper/figs` | Write next to themselves in `paper/icml/figs`; Stage-1 figures regenerated. |
| `read_jsonl` crashed on a half-written line | Skips it and prints a warning with the count. |
| README pointed to a missing file and an old draft | Fixed links, install steps, and the fold range (66.7–73.9). |
| Paired AUROC and top-share FASR printed but not saved | Saved in `results/main/followup.json` (old values unchanged). |

## Left as is (methods notes, not bugs)

- F1 thresholds: checked in `scripts/threshold_gap.py`. Every headline F1 moves by at most 0.7 points across its dev gap; only the unfrozen graph whole-run variant moves (71.1 to 73.4, 28 test runs in the gap) and should be reported as a range.
- The combiner is not recalibrated after the cascade average (moot on the reported split, where the refit cascade now sends no runs to Qwen).
- Reliability audit (`outputs/EVAT-reliability-audit.md`) group A fixed on 2026-12-07: M15 (bound overflow), M2 (scaling inside folds; full system 70.4 -> 72.4), H2 (two ablations labelled Jev-only). Group B (record/graph text bugs) measured, not fixed (`scripts/group_b_prevalence.py`): M7 touches 11/195 dev runs (exact; about 55 test), mostly DuckDuckGo's start page dropping out; M8 changes record text in 22/195 dev runs but no change list; M9 3 runs; M10 0 runs. Fixing would mean new answers for 233 runs and refit cut-offs, so they go in the limitations. Group C (tooling) remains open.
- The graph result tables are still typed by hand; they were checked against `outputs/graph` and match.
- Two controls run on 2026-12-07 (`scripts/record_controls.py`, `results/controls/`): with the same definition, one whole-run side-effect question matches the per-change questions on F1 (38.3 vs 36.4) and beats them on AUROC (.798 vs .726), so the per-change gain came from the wording; the looping question on the record (AUROC .900) is below the graph (.927) and the free rule (.918).
- `outputs/graph` contains page text; the authors decided to keep it as is.

## Checks run

`pytest tests` 39 passed; `python -m verifier reproduce` exit 0; `code/replication/replicate_headline.py` matches every headline number (Qwen differs by 0.1–0.3 F1 from cut placement only). No LaTeX compiler is installed here, so the PDFs were not built.

Assessment: Accept with minor revisions.
