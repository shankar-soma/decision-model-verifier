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
