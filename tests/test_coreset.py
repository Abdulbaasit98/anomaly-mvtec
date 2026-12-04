"""Checks for greedy_coreset: unique indices, and better coverage than random sampling."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from patchcore import greedy_coreset  # noqa: E402


def coverage(x, idx):
    d = torch.cdist(x, x[idx]).min(dim=1).values
    return d.max().item()  # k-center objective: worst-case distance to the selected set


def test_unique_and_size():
    x = torch.randn(500, 32)
    idx = greedy_coreset(x, 50)
    assert idx.shape == (50,)
    assert len(set(idx.tolist())) == 50


def test_beats_random_on_clustered_data():
    g = torch.Generator().manual_seed(1)
    centers = torch.randn(20, 16, generator=g) * 10
    x = torch.cat([c + torch.randn(200, 16, generator=g) for c in centers])  # 4000 points, 20 clusters
    k = 40
    cs = coverage(x, greedy_coreset(x, k))
    rnd = [coverage(x, torch.randperm(x.shape[0], generator=g)[:k]) for _ in range(5)]
    print(f"coreset worst-case dist={cs:.2f}, random mean={sum(rnd)/len(rnd):.2f}")
    assert cs < sum(rnd) / len(rnd)


if __name__ == "__main__":
    test_unique_and_size()
    test_beats_random_on_clustered_data()
    print("ok")
