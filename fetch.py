"""Download the exact Hugging Face dataset revisions used in the paper (about 4 GB)."""
from huggingface_hub import snapshot_download

for repo, rev, pats, dest in [
    ("allenai/reward-bench-results", "96302cc604e4f257dc526272c803c4eff27e3469", ["eval-set-scores/**", "eval-set/**", "README.md"], "data/rb1-results"),
    ("allenai/reward-bench", "168d848cdbbea9764fae4a544dc9ca1e6cca4931", ["data/**", "README.md"], "data/rb1"),
    ("allenai/reward-bench-2-results", "b19c7033e964187d12e74a43a07f2d727a3d37e5", ["eval-set-scores/**", "eval-set/**"], "data/rb2-results"),
    ("allenai/reward-bench-2", "7ff08853b0d5686e79b13fda8677024f566a104a", ["data/**", "README.md"], "data/rb2"),
]:
    p = snapshot_download(repo, repo_type="dataset", revision=rev, allow_patterns=pats, local_dir=dest, max_workers=8)
    print("done", repo, rev[:7], p, flush=True)
