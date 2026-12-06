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

`outputs/graph/` is committed so the graph results can be reproduced without downloading the 26.7 GB of trajectories.
Unlike the files above, it contains derived benchmark content: the graphs keep page text from each step, and
`reasoning_dev.jsonl` keeps the agents' reasoning. Email addresses in these files are not redacted (they come from the
benchmark's test websites), because changing the text would change the saved Jev requests. The same dataset terms
apply. This is a temporary choice to make the work reproducible; we plan to move these files to a dataset host later.
