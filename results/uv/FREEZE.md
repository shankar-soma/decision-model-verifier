# Frozen settings for the UV test run

Values come from the dev pilot; this file was committed **before** the first test shard ran. After that, only
crash fixes are allowed, each logged below with its date and reason. Nothing is chosen by looking at test scores.

Frozen on: 2026-12-07 · commit: the commit that adds this file

## Backend (matched to the Stage 1 Qwen judge)

| Setting | Value |
|---|---|
| Model | `Qwen/Qwen3.8-27B`, bf16, no quantization |
| Server | vLLM 0.34.0: `--max-model-len 32768 --gpu-memory-utilization 0.9 --max-num-seqs 64` |
| Added for UV | `--limit-mm-per-prompt '{"image": 10}'` (UV sends screenshots); `--default-chat-template-kwargs '{"enable_thinking": false}'` (as the Stage 1 judge) |
| Sampling | UV sends no temperature; the server's default for the model applies (UV as published). vLLM takes it from the model's `generation_config.json`: temperature 1.0, top_k 20, top_p 0.95 (server log, read 2026-12-07 during the test run; not a change). The Stage 1 Qwen judge uses temperature 0. |
| GPU | Colab G4: NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB |
| Both UV roles | `--judge-model` and `--o4mini-model` = `Qwen/Qwen3.8-27B` |

## UV

| Setting | Value |
|---|---|
| Code | `microsoft/fara` at `a675d6d`, `webeval/scripts/verify_trajectories.py` |
| Options | UV defaults: `--success outcome --rubric-threshold 0.8 --max-images-per-criterion 5 --mm-keypoint-score-threshold 3 --majority-vote-instances 1` |
| `--processes` | 16 (affects speed only; the pilot ran 8 runs in 15 min with 4) |
| Evidence | goal, actions, the screenshot after each action, final answer (the agent's last `send_msg_to_user` text or `report_infeasible` reason); no agent reasoning, accessibility tree, labels or rewards (`verifier/uv.py`) |

## Runs

All 1,106 official test runs, in the 14 shards of `results/uv/runs/test_shards/`. No run is added, dropped or
re-picked.

## Counting

- **Completed:** UV wrote a score file with an outcome verdict.
- **Model abstention:** UV finished but gave no outcome verdict. Not retried; reported as is.
- **Execution failure:** UV stopped on the run with an error. Each shard may be rerun at most **2** more times to
  retry these; whatever still fails is reported as a failure.

## Results reported

- Coverage: completed / abstention / failure / not run, out of 1,106.
- On completed runs: UV outcome verdict (precision, recall, F1) and UV rubric score (AUROC), next to Jev on
  the short record and Qwen on the truncated raw input and on the record, on the same runs; task-bootstrap 95% CIs (`uv collect`).
- The same, without the 5 tasks seen in the midterm UV runs (`results/uv/runs/midterm_seen.json`).
- Cost: tokens and GPU time per run (`uv meter`), next to the GPT-5.2 reference (`results/uv/reference/`). The meter
  counts every request to the server; nothing but UV uses it during the test shards.

## Changes after freezing

- 2026-12-07, before the first test shard: merged main (PR #2) into this branch, and the notebook installs vLLM from
  `requirements-gpu.txt`, where main moved it. No UV setting, converter code or backend setting changed; the Qwen
  graph scores were identical before and after the merge.
- 2026-12-07, during shard 00: `--processes` raised from 16 to 24, and the shards split into disjoint ranges across
  Colab sessions (ours and a teammate's, each a G4 with the same notebook), to finish sooner (16 processes projected 16-17 hours). Speed only: UV judges each run
  independently, and the server kept 0 requests waiting at 16. Runs in progress when UV was stopped were rerun from
  the start; finished runs were kept.
- 2026-12-07: the repo notebook still had `--processes 4` from before the pilot (the session that ran shard 00 had
  16); set to 24 to match the line above.
- 2026-12-07, during shard 02, before any test score was viewed (only coverage counts had been printed): reporting
  only, no UV setting changed. `uv collect` adds Qwen on the record as a comparison row, and no longer prints an AUROC
  for UV's yes/no verdict (on 0/1 values it equals balanced accuracy; P/R/F1 are kept). Sampling defaults recorded above.
- 2026-12-08: shards 08–09 ran in a teammate's G4 session and 10–11 on a teammate's A100 80 GB, same notebook and
  settings (speed only). Shard 12 ran twice with the same coverage; we report our copy, picked before any test
  score was computed.
- 2026-12-08: 5 execution failures, all "one screenshot fails to load" (`validation.13` for all four agents,
  `webarena.730` Llama). Shard 09 was retried once and failed the same way; no further retries.
- 2026-12-08: cost sums each reported shard's meter snapshots in `results/uv/test/` (shard 00 from its first start).
