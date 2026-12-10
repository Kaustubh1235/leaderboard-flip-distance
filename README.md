# How Far Must a Benchmark Move?

Exact weight-shift radii for reward-model leaderboards (RewardBench and RewardBench 2).

A leaderboard score is a weighted mix of sub-scores. This project computes, for any two models, the smallest share of benchmark weight that has to move before their order becomes a tie, and which models could reach first place within a given budget.

- **Paper:** [paper/paper.pdf](paper/paper.pdf)
- **Plain-language article:** [article/article.md](article/article.md)

## Headline results

| | Top-10 pairs that can tie moving ≤10% of the weight |
|---|---|
| RewardBench (core) | 23 of 45 |
| RewardBench 2, five domains | 12 of 45 |
| RewardBench 2, all six published domains | 23 of 45 |

- RewardBench #1 vs #2 (0.67-point gap) ties after moving 6.1% of the weight.
- Within a 10% budget, 3 models can reach first place on RewardBench; on five-domain RewardBench 2 only the leader can until ~70%.
- Audit: 16 RewardBench item files omit PRM-Math; for all 174 RewardBench 2 runs with complete Ties outcomes, the plain item mean differs from the published Ties score (median 9.01 points); 12 of 188 runs differ on another domain (max 44.41 points).

## Reproduce

```sh
uv venv --python 3.12 .venv && uv pip install -r requirements.txt
.venv/bin/python fetch.py      # downloads public per-item results from Hugging Face (~4 GB) into data/
sh work/run.sh                 # rebuilds every file in work/results/
cd paper && tectonic paper.tex # rebuilds the PDF
```

`work/results/` already contains every output used in the paper and article.

## Data

Per-item results from the Allen Institute for AI: [allenai/reward-bench-results](https://huggingface.co/datasets/allenai/reward-bench-results) and [allenai/reward-bench-2-results](https://huggingface.co/datasets/allenai/reward-bench-2-results).

## License

Code: MIT. Paper and article text: CC BY 4.0.
