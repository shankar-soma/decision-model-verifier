# Decision Models as Verifiers for Web Agents

Jev (a hosted decision model) against Qwen3.8-27B (an LLM judge) as verifiers of web agent runs on [AgentRewardBench](https://github.com/McGill-NLP/agent-reward-bench). This repo reproduces the numbers in the report. Every Jev and Qwen answer behind them is saved in the repo, so no API key, GPU or dataset download is needed for the first option.


## Setup

```bash
# Linux / MacOS
git clone https://github.com/shankar-soma/decision-model-verifier.git && cd decision-model-verifier
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

```bash
# Windows
git clone https://github.com/shankar-soma/decision-model-verifier.git && cd decision-model-verifier
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
```


## Option 1: using saved answers

```bash
python -m verifier reproduce --replay          # main results
python scripts/reproduce_all.py                # every analysis in the report
```

`--replay` refits the thresholds on the development runs, rebuilds the test tables, ablations and 50-split test, and prints them next to ours. Files are written to `outputs/`; no committed file is changed.

Optional: `python -m verifier.figures` redraws the report figures into `outputs/figs/`.


## Option 2: re-run Jev from scratch

```bash
cp .env.example .env                      # put your key in .env as JEV_API=...
python -m verifier reproduce --saved-llm  # asks Jev again, reuses our saved Qwen answers (no GPU)
```

The benchmark is streamed from Hugging Face one run at a time (about 30 GB of traffic, nothing large is kept on disk). Results go to `outputs/fresh_run/` and are printed next to ours at the end.

- Jev is not deterministic, so there could be small differences of about a point of F1.
- Every answer is saved as it arrives, so it can resume.
- Leave out `--saved-llm` to ask Qwen again too. Install `requirements-gpu.txt`, start the server in another terminal, then run `python -m verifier reproduce`:
  `vllm serve Qwen/Qwen3.8-27B --max-model-len 32768 --gpu-memory-utilization 0.9 --max-num-seqs 64 --port 8000`
- `--graph` also builds the run graphs and asks Jev the graph questions. `--judges` adds the released-judge comparisons (downloads 3.7 GB).
- To run the steps one at a time, see `python -m verifier --help`; the order is `prepare`, `jev`, `llm`, `fit`, `per-change`, `report`, `followup`, `folds`.


## Where each result comes from

| Result | Command | Saved in |
|---|---|---|
| F1, AUROC, tokens, cost, ablations, 50-split test | `python -m verifier reproduce --replay` | `results/main/`, `results/per_change/` |
| Calibration (Brier, ECE) | `python scripts/calibration.py` | `results/calibration.txt` |
| Review band | `python scripts/review_band.py` | `results/review_band.txt` |
| Record controls | `python scripts/record_controls.py report` | `results/controls/` |
| Universal Verifier baseline | `python scripts/uv_rescore.py` | `results/uv/` |
| Record sections, code-only baselines, Jev against Qwen by run length and agent | `python scripts/success_sources.py` | `results/success_sources.txt` |
| Independent re-implementation of the headline numbers | `python code/replication/replicate_headline.py` | `results/main/` |
| Run graph results | see `scripts/graph/README.md` | `outputs/graph/` |

The graphs themselves are not committed because they copy benchmark page text (see `DATA_TERMS.md`). The graph results above need them rebuilt first; `scripts/graph/README.md` has the steps.


## Notes

- Jev is a hosted model, so a live rerun cannot match our numbers exactly. All checks in Option 1 use the answers we saved.
- The dev cross-validation folds are saved in `data/dev_folds.json`, because newer scikit-learn releases split the same data differently.
- The Qwen stages were not re-run from scratch with the final code. Option 2 with `--saved-llm` is the verified live path.
