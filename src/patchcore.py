"""PatchCore-style anomaly detection (simplified).

Steps:
  1. Extract mid-level patch features from a frozen backbone (layer2 + layer3, locally averaged).
  2. Build a memory bank from patches of normal training images.
     (Simplification: random subsampling instead of the greedy coreset from the paper.)
  3. For a test image, each patch's anomaly score = distance to its nearest memory-bank patch.
  4. Image score = max patch score; pixel map = upsampled patch-score grid, Gaussian-smoothed.

Backbones:
  - "timm":  wide_resnet50_2 with weights loaded from a local .pth (needed for the real method)
  - "yolo":  yolov8n backbone hooks (fallback when no ImageNet weights are available; documented in README)
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F


class TimmBackbone(torch.nn.Module):
    def __init__(self, weights_path: str | None = None):
        super().__init__()
        import timm
        self.net = timm.create_model("wide_resnet50_2", pretrained=weights_path is None,
                                     features_only=True, out_indices=(2, 3))
        if weights_path:
            state = torch.load(weights_path, map_location="cpu")
            missing, _ = self.net.load_state_dict(state, strict=False)
            print(f"loaded {weights_path}: {len(missing)} missing keys")
        self.net.eval()

    @torch.no_grad()
    def forward(self, x):
        return list(self.net(x))


class YoloBackbone(torch.nn.Module):
    """Captures the outputs of layers 4 and 6 of a yolov8n DetectionModel."""

    def __init__(self, weights_path: str):
        super().__init__()
        from ultralytics import YOLO
        self.model = YOLO(weights_path).model.eval()
        self._feats: dict[int, torch.Tensor] = {}
        for idx in (4, 6):
            self.model.model[idx].register_forward_hook(self._make_hook(idx))

    def _make_hook(self, idx):
        def hook(_m, _i, out):
            self._feats[idx] = out
        return hook

    @torch.no_grad()
    def forward(self, x):
        self._feats = {}
        self.model(x)
        return [self._feats[4], self._feats[6]]


def local_aggregate(feat: torch.Tensor, k: int = 3) -> torch.Tensor:
    return F.avg_pool2d(feat, kernel_size=k, stride=1, padding=k // 2)


@torch.no_grad()
def greedy_coreset(x: torch.Tensor, n: int, seed: int = 0, proj_dim: int = 128) -> torch.Tensor:
    """Greedy k-center coreset (PatchCore).

    Picks n rows of x so that every row is close to some selected row.
    Distances are computed in a random projection of dimension proj_dim to save time.
    Returns the selected indices (LongTensor of length n).
    """
    N, C = x.shape
    if n >= N:
        return torch.arange(N)
    gen = torch.Generator().manual_seed(seed)
    proj = torch.randn(C, min(proj_dim, C), generator=gen) / (min(proj_dim, C) ** 0.5)
    z = x @ proj
    selected = [int(torch.randint(N, (1,), generator=gen))]
    min_d = torch.cdist(z, z[selected[-1]:selected[-1] + 1]).squeeze(1)
    for _ in range(n - 1):
        nxt = int(torch.argmax(min_d))
        selected.append(nxt)
        min_d = torch.minimum(min_d, torch.cdist(z, z[nxt:nxt + 1]).squeeze(1))
    return torch.tensor(selected, dtype=torch.long)


class PatchCoreLite:
    def __init__(self, backbone: torch.nn.Module, device: str = "cpu",
                 max_bank: int = 50_000, seed: int = 0, selection: str = "random"):
        self.backbone = backbone.to(device)
        self.device = device
        self.max_bank = max_bank
        self.selection = selection  # "random" or "coreset"
        self.gen = torch.Generator().manual_seed(seed)
        self.bank: torch.Tensor | None = None
        self.grid: tuple[int, int] | None = None

    @torch.no_grad()
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B,3,H,W) -> patch embeddings (B, h*w, C)."""
        feats = self.backbone(x.to(self.device))
        target = feats[0].shape[-2:]
        pooled = []
        for f in feats:
            f = local_aggregate(f)
            if f.shape[-2:] != target:
                f = F.interpolate(f, size=target, mode="bilinear", align_corners=False)
            pooled.append(f)
        z = torch.cat(pooled, dim=1)                      # (B, C, h, w)
        self.grid = (z.shape[-2], z.shape[-1])
        return z.flatten(2).transpose(1, 2)               # (B, h*w, C)

    @torch.no_grad()
    def fit(self, loader) -> None:
        bank = []
        for x, *_ in loader:
            e = self.embed(x)                             # (B, P, C)
            bank.append(e.reshape(-1, e.shape[-1]))
        bank = torch.cat(bank, dim=0)
        if bank.shape[0] > self.max_bank:
            if self.selection == "coreset":
                idx = greedy_coreset(bank, self.max_bank)
            else:
                idx = torch.randperm(bank.shape[0], generator=self.gen)[: self.max_bank]
            bank = bank[idx]
        self.bank = bank

    @torch.no_grad()
    def score(self, x: torch.Tensor, chunk: int = 4096):
        """Returns (image_scores (B,), patch_maps (B,h,w))."""
        assert self.bank is not None, "call fit() first"
        emb = self.embed(x)                               # (B, P, C)
        B, P, C = emb.shape
        flat = emb.reshape(-1, C)
        mins = []
        for s in range(0, flat.shape[0], chunk):
            d = torch.cdist(flat[s:s + chunk], self.bank)  # (chunk, M)
            mins.append(d.min(dim=1).values)
        patch_scores = torch.cat(mins).reshape(B, P)
        h, w = self.grid
        maps = patch_scores.reshape(B, 1, h, w)
        maps = F.interpolate(maps, size=x.shape[-2:], mode="bilinear", align_corners=False)
        maps = gaussian_blur(maps, sigma=4.0)
        image_scores = patch_scores.max(dim=1).values
        return image_scores.cpu(), maps.squeeze(1).cpu()


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    k = int(4 * sigma + 1) | 1
    coords = torch.arange(k, dtype=x.dtype, device=x.device) - k // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :])[None, None]
    return F.conv2d(x, kernel, padding=k // 2)
