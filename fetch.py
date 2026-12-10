from huggingface_hub import snapshot_download
for repo, pats, dest in [
  ("allenai/reward-bench-results", ["eval-set-scores/**","eval-set/**","README.md"], "data/rb1-results"),
  ("allenai/reward-bench", ["data/**","README.md"], "data/rb1"),
  ("allenai/reward-bench-2-results", ["eval-set-scores/**","eval-set/**"], "data/rb2-results"),
  ("allenai/reward-bench-2", ["data/**","README.md"], "data/rb2"),
]:
    p = snapshot_download(repo, repo_type="dataset", allow_patterns=pats, local_dir=dest, max_workers=8)
    print("done", repo, p, flush=True)
