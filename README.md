# How Far Must a Benchmark Move?

Exact weight-shift radii for reward-model leaderboards (RewardBench and RewardBench 2).

A leaderboard score is a weighted mix of sub-scores. This project computes, for any two models, the smallest share of benchmark weight that has to move before their order becomes a tie, and which models could reach first place within a given budget.

- **Paper:** [paper/paper.pdf](paper/paper.pdf)
- **Plain-language article:** [article/article.md](article/article.md)

## Headline results

| | Top-10 pairs that can tie moving ≤10% of the weight |
|---|---|
| RewardBench (core, item-complete submissions) | 23 of 45 |
| RewardBench 2, official six domains | 23 of 45 |
| RewardBench 2, five domains (without Ties) | 12 of 45 |

- Among RewardBench submissions with per-item files, #1 (INF-ORM-Llama3.1-70B) and #2 (QRM-Gemma-2-27B) are 0.67 points apart and tie after moving 6.1% of the weight. On the official leaderboard LDL-Reward-Gemma-2-27B sits between them; it releases only aggregates, so it is outside the item-level pool.
- Within a 10% budget, 3 models can reach first place on RewardBench; on five-domain RewardBench 2 only the leader can until ~70%.
- Counts are per pair (each pair has its own nearest tie), not one reweighting and not a probability.
- The official RewardBench 2 Ties score is a margin-based composite that cannot be rebuilt from the released item outcomes; the six-domain analysis uses the published Ties aggregates. Related upstream reports: [#273](https://github.com/allenai/reward-bench/issues/273), [#297](https://github.com/allenai/reward-bench/issues/297).
- The method applies established minimum weight-change analysis (Wolters & Mareschal 1995; Charalambous et al. 2013); the contribution is the application to these leaderboards.

## Reproduce

```sh
uv venv --python 3.12 .venv && uv pip install -r requirements.txt
.venv/bin/python fetch.py      # downloads the pinned per-item results from Hugging Face (~4 GB) into data/
sh work/run.sh                 # rebuilds every file in work/results/
cd paper && tectonic paper.tex # rebuilds the PDF
```

`work/results/` already contains every output used in the paper and article.

## Data

Per-item results from the Allen Institute for AI: [allenai/reward-bench-results](https://huggingface.co/datasets/allenai/reward-bench-results) and [allenai/reward-bench-2-results](https://huggingface.co/datasets/allenai/reward-bench-2-results).

## License

Code: MIT. Paper and article text: CC BY 4.0.
