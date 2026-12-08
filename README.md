# Decision Models as Verifiers for Web Agents
 
Judging whether a recorded web agent run succeeded, and whether it changed something nobody asked for.

The current report is [`paper/icml/main.tex`](paper/icml/main.tex) (ICML format). `paper/main.tex` and
`paper/final_report.tex` are earlier drafts.
 
## The problem
 
Web agents click and type through websites to finish tasks for a user. They can report success when the task is not
done, and they can finish a task while also doing something unwanted, such as placing a second order. LLM judges can
check a recorded run, but they read a long input and write out their reasoning for every run.
 
We ask whether a **decision model** can do this checking with much less input. A decision model (here Jev) returns a
probability for each yes/no question instead of writing text. We compare it with an open-weights LLM judge
(Qwen3.8-27B) on [AgentRewardBench](https://github.com/McGill-NLP/agent-reward-bench).
 
## Approach
 
![Verifier pipeline](paper/figs/architecture.png)
 
1. **Build a short record.** Code turns each run into a timeline, a list of actions that may have changed something,
   repetition counts and trimmed page text. No model is used here.
2. **Ask.** Jev reads the record and answers all questions in one request.
3. **Decide.** Success uses one probability. For side effects, Jev is asked about each listed change, and the highest
   score is the run's score.
Prompts and thresholds are chosen on the 195 development runs only. Results are on the official test split (1,106 runs).
We also built a larger system (the dashed boxes) and tested it by removing one part at a time.
 
## Results
 
| Test result | Setup | F1 |
|---|---|---|
| Success | Jev, short record (about 3,400 input tokens per run) | 73.2 |
| Success | Qwen, raw input (about 11,100 input tokens per run) | 73.4 |
| Success | GPT-4o, best judge released with the benchmark (their numbers) | 75.9 |
| Side effect | Jev, one question per listed change | 36.4 |
| Side effect | Jev, one whole-run question, same record | 26.3 |
 
![Success F1 against input tokens](paper/figs/tokens_f1.png)
 
*Gray points are the benchmark's released judges. Their numbers use their own inputs and prompts.*
 
![Side-effect F1 by question style](paper/figs/side_effects.png)
 
- Jev on the short record scores close to Qwen on the raw input, with about 70% fewer input tokens.
- Asking about each change helped Jev find side effects. The gain for Qwen was not clear.
- We did not meet our preset margin against GPT-4o.
- The larger system did not reliably beat Jev alone, and its score depends on the cross-validation split.
- These verifiers are useful for screening and ranking runs, not for accepting them without review.
# Reproducing the results
 
| Path | Needs | Cost |
|---|---|---|
| **A.** Rebuild results from our saved model responses | Python | free, CPU, a few minutes |
| **B.** Run everything from scratch on your own machine | dataset, Jev key, GPU | about $2 of Jev, about 3.5 GPU hours |
| **C.** Run everything on Google Colab | same as B | same as B |
 
## A. From saved responses in `results/`
 
**1. Clone and install** (we tested with Python 3.13)
 
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt   # CPU only; the GPU judge is in requirements-gpu.txt (Linux)
```
 
**2. Rebuild**
 
```bash
python -m verifier reproduce
```
 
This refits thresholds on development data, rebuilds the test report, ablations and later analyses, and compares each
rebuilt number with ours. It should end with `RESULT: every rebuilt value matches.` Output goes to a new folder under
`outputs/`. No keys are needed and nothing is sent to any model.
 
**3. Redraw the figures** (optional)
 
```bash
python -m verifier.figures --out outputs/figs
```
 
Comparisons with the released judges (GPT-4o, the rule-based judge, their token counts) need the benchmark's judgment
files, which we do not redistribute. Without them `reproduce` skips those entries and says so. To include them, download
the judgments (Path B, step 2) and build the verdict cache once; `reproduce` then picks it up:

```bash
python -m verifier released --judgments $J --out results/released
python -m verifier reproduce
```
 
## B. From scratch
 
Do steps 1 and 2 from Path A first. The GPU step needs Linux.
 
**1. Add your keys**

```bash
#.env
JEV_API=<your Jev key>
HF_TOKEN=<your Hugging Face token, optional>
```

Load it in the terminal. Alternatively, update ~/.bashrc or ~/.zshrc.

```bash
set -a; source .env; set +a
```

**2. Download AgentRewardBench**

```bash
pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download('McGill-NLP/agent-reward-bench', repo_type='dataset', local_dir='trajectories', ignore_patterns=['screenshots/*'])"

export C=$PWD/trajectories/cleaned
export J=$PWD/trajectories/judgments
export OUT=outputs/fresh_run
```

Read the dataset's terms of use first (see [`DATA_TERMS.md`](DATA_TERMS.md)). Do not commit the `trajectories/` folder.
 
**3. Prepare inputs (CPU, no model calls)**

```bash
python -m verifier released --judgments $J --out $OUT/released
python -m verifier prepare  --cleaned $C --out $OUT
```

**4. Jev calls (CPU, costs money)**

```bash
python -m verifier devcheck --out $OUT --jev-budget 1.0 # optional check
python -m verifier jev      --out $OUT --jev-budget 2.5 # run the test set
```

The command stops before spending more than the budget (in dollars).
 
**5. Open-weights judge (GPU)**
 
We used a Colab G4. Smaller GPUs are not tested. In one terminal, start the server and wait until it is ready:
 
```bash
pip install -r requirements-gpu.txt
vllm serve Qwen/Qwen3.8-27B --max-model-len 32768 --gpu-memory-utilization 0.9 --max-num-seqs 64 --port 8000
```
 
In a second terminal (activate the environment, load `.env` and set `OUT` again):
 
```bash
python -m verifier llm        --out $OUT
python -m verifier fit        --out $OUT      # uses development labels only, then frozen
python -m verifier per-change --out $OUT --per-change-out outputs/fresh_per_change
```
 
Stop the server when these finish.
 
**6. Test results and analyses (CPU)**
 
```bash
python -m verifier report   --out $OUT --judge-cache $OUT/released --judgments $J
python -m verifier followup --out $OUT --judge-cache $OUT/released --judgments $J
python -m verifier folds    --out $OUT
```
 
Results are written to `outputs/fresh_run/` (`test_report.json`, `followup.txt`, `folds.txt`) and
`outputs/fresh_per_change/`. Every answer is saved as it arrives, so rerunning a command only sends what is missing.
 
## C. From scratch on Google Colab
 
The notebook [`notebooks/reproduce.ipynb`](notebooks/reproduce.ipynb) runs all of the above.
 
**1. Put the repository on Drive.** Upload it, or run this in a Colab cell:
 
```python
from google.colab import drive
drive.mount('/content/drive')
!git clone https://github.com/<your-username>/<repo-name>.git /content/drive/MyDrive/<repo-name>
```
 
**2. Open the notebook** from Drive and edit the paths:
 
- `REPO` in the Setup cell: your repository folder
- `DATA` in the Part 2 cell: where the dataset goes, default `/content/drive/MyDrive/agent-reward-bench`
**3. Add your keys as Colab secrets.** Click the key icon in the left sidebar, add `JEV_API` and `HF_TOKEN`, and turn
on "Notebook access" for each. Do not type keys into notebook cells.
 
**4. Download the dataset** to Drive (once), in a new cell:
 
```python
from huggingface_hub import snapshot_download
snapshot_download('McGill-NLP/agent-reward-bench', repo_type='dataset',
                  local_dir='/content/drive/MyDrive/agent-reward-bench/trajectories',
                  ignore_patterns=['screenshots/*'])
```
 
**5. CPU runtime.** In the Setup cell set `CHECK_INPUTS = True` and `RUN_FROM_SCRATCH = True`. Then run, in order:
 
- Setup (and the install and test cell below it)
- Part 1 (optional)
- Part 2, which should report that all 1,301 runs give identical requests
- Part 3a, the released verdicts and all Jev calls
**6. GPU runtime.** Choose *Runtime > Change runtime type > G4 GPU*. A new runtime starts empty, so rerun:
 
- Setup (with `RUN_FROM_SCRATCH = True`) and the install cell
- the cell that defines `DATA` and `FRESH`
- the Part 3a cell that reads the secrets
- all of Part 3b (installs vLLM, starts the server, runs the LLM judge, `fit` and `per-change`, stops the server)
The first server start downloads the model weights and can take a while.
 
**7. Back to a CPU runtime.** Rerun Setup, the install cell and the paths cell, then run Part 3c for the test report,
later analyses and figures.
 
**If a runtime disconnects**, rerun the same cells. Saved answers are not requested again.
 
 
## D. Graph verifier results

The graph verifier (states and actions built by code, read by Jev) has every Jev and GPT answer and every score in
`outputs/graph/`. The graphs themselves are not committed, because they keep page text from each step (see
[`DATA_TERMS.md`](DATA_TERMS.md)). Rebuild them from the trajectories; the build is deterministic and is checked
against the hashes our results used. No keys are needed:

```bash
python -m verifier.graph.unpack                                            # unzips the two embedding files
python -m verifier graph-build --split dev --cleaned <cleaned folder> --out outputs/graph      # 195 dev graphs from local trajectories
python -m verifier graph-fetch-build --split test --out outputs/graph                          # 1,106 test graphs, streamed (26.7 GB, one file at a time)
python -m verifier.graph.check_hashes                                      # every graph must match outputs/graph/graph_hashes.json
```

Then follow [`scripts/graph/README.md`](scripts/graph/README.md), which lists the command behind each result.

## E. Baselines on the matched backend and later analyses

- Universal Verifier (Microsoft fara `a675d6d`) on Qwen3.8-27B, all 1,106 test runs: `verifier/uv.py` prepares
  UV's inputs and scores its outputs; `notebooks/uv_colab.ipynb` runs it on Colab. Settings and every change:
  `results/uv/FREEZE.md`; results: `results/uv/test/report.json`.
- Qwen on the graph text: `verifier/qwen_graph.py`; results: `results/uv/qwen_graph_report.json`.
- Calibration (Brier, ECE): `python scripts/calibration.py` (needs `python -m verifier.graph.unpack` first);
  review band: `python scripts/review_band.py`. Both read saved answers only.

## Other folders

- `quality_reports/methods_review/`: the two rounds of the independent methods review (findings, what was fixed,
  what was left as a limitation). `outputs/EVAT-reliability-audit.md` is the separate code audit, with a status
  table at the top.
- `code/replication/`: the reviewer's independent re-implementation of the headline numbers. It reads only
  `results/` and `data/`, never imports `verifier/`, and uses different libraries, so it checks our metric code:
  `python code/replication/replicate_headline.py`.
- `scripts/`: analyses added after the main pipeline (record controls, threshold gap, text-bug prevalence); each
  file says what it reads and writes, and `docs/experiment_log.md` has its results.

# Notes 
 
- **The cross-validation split matters.** The full system is fit with five folds of the 195 development runs. Our
  split is saved in `data/dev_folds.json`, because newer scikit-learn releases split the same data differently.
  It is keyed by task, so both ids of a VisualWebArena twin (`N` and `resized.N`) share a fold. The earlier split,
  which put 8 twin tasks in two folds, is kept in `data/dev_folds_v1.json` as a record only.
  With 50 random splits its test F1 ranges from 68.5 to 74.4 (median 72.7). Single-question results use no folds.
- **Output limit.** Our first run capped LLM answers at 600 tokens and cut some off. Those were asked again with
  2,000. This code uses 2,000 throughout. We have not rerun the whole pipeline from scratch with this code.
- **Not an exact rerun.** Jev is a hosted model and can change.

# Credits 
AgentRewardBench (data, labels, released judges), Jev by TypeSafe, Qwen3.8-27B by the Qwen team, vLLM,
scikit-learn, NumPy, SciPy and Matplotlib. Universal Verifier (MMRubricAgent) from Microsoft's fara repository. Citations are in the report. See [`DATA_TERMS.md`](DATA_TERMS.md) for terms of use.
 