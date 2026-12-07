# Data and terms

This repository uses [AgentRewardBench](https://github.com/McGill-NLP/agent-reward-bench) (Lu et al., 2025).
Its [dataset card](https://huggingface.co/datasets/McGill-NLP/agent-reward-bench) sets terms of use and asks that
derived data carry the same terms. Those terms apply to `data/annotations.csv`, `data/official_splits.csv` and
everything in `results/`. In short, as we read them: research use, no unlawful or rights-infringing use, and any
extra terms of the third-party sources apply. The dataset card is the authoritative text.

What we changed or left out before submitting:

- Trajectories, screenshots and judgment files are not included. Download them from the benchmark authors.
- The prepared model inputs (`inputs.jsonl`) are not included, because they are copies of page content.
  `python -m verifier prepare` rebuilds them from the trajectories.
- Email addresses in model answers and review files are replaced by `[email]`. No score or label was changed.

## Graph verifier files (added later, on the `surendra` branch)

`outputs/graph/` holds the graph verifier's model answers, scores and evaluations. Files that copy page content are
not committed, for the same reason as `inputs.jsonl`:

- the graphs (`graphs_dev.jsonl`, `graphs_test.jsonl`), which keep page text from each step. Rebuild them from the
  trajectories; `outputs/graph/graph_hashes.json` checks that a rebuilt graph is the one our results used.
- the agents' reasoning (`reasoning_dev.jsonl`), screenshot descriptions (`vision_*.jsonl`), rendered example inputs
  (`examples/`, `render_examples/`) and the hand-review sheets (`labels/**/*.md`). The review sheets' label CSVs are
  committed.

What remains committed holds task text, model answers and scores. The only email addresses in it are the synthetic
`@workarena.com` addresses from WorkArena's task text. The same dataset terms apply to everything in `outputs/graph/`.

WebRewardBench (used for one side experiment) has no license on its Hugging Face page, so its text and our answers on
it are not committed; the scripts that produced them are, under `scripts/graph/wrb_*.py`.
