"""Train the memory bank on normal images and report image/pixel AUROC for one MVTec category."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from data import MVTecDataset
from patchcore import PatchCoreLite, TimmBackbone, YoloBackbone


def build_backbone(name: str, weights: str | None):
    if name == "timm":
        return TimmBackbone(weights)
    if name == "yolo":
        if not weights:
            raise SystemExit("--weights is required for the yolo backbone")
        return YoloBackbone(weights)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--category", required=True)
    ap.add_argument("--backbone", choices=["timm", "yolo"], default="timm")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--img", type=int, default=256)
    ap.add_argument("--bank", type=int, default=50_000)
    ap.add_argument("--selection", choices=["random", "coreset"], default="random")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(0)
    train_ds = MVTecDataset(args.root, args.category, "train", args.img)
    test_ds = MVTecDataset(args.root, args.category, "test", args.img)
    print(f"{args.category}: train={len(train_ds)} test={len(test_ds)}")

    model = PatchCoreLite(build_backbone(args.backbone, args.weights), max_bank=args.bank,
                          selection=args.selection, device=args.device)
    model.fit(DataLoader(train_ds, batch_size=8, shuffle=False, num_workers=0))
    print("memory bank:", tuple(model.bank.shape))

    img_scores, labels, pix_maps, pix_gts = [], [], [], []
    for x, y, mask, _ in DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=0):
        s, maps = model.score(x)
        img_scores.append(s.numpy())
        labels.append(y.numpy())
        pix_maps.append(torch.nn.functional.interpolate(
            maps.unsqueeze(1), size=mask.shape[-2:], mode="bilinear").squeeze(1).numpy())
        pix_gts.append(mask.numpy())

    img_scores = np.concatenate(img_scores)
    labels = np.concatenate(labels)
    pix_maps = np.concatenate(pix_maps).ravel()
    pix_gts = np.concatenate(pix_gts).ravel()

    result = {
        "category": args.category,
        "backbone": args.backbone,
        "weights": args.weights,
        "img_size": args.img,
        "bank_size": int(model.bank.shape[0]),
        "selection": args.selection,
        "n_train": len(train_ds),
        "n_test": len(test_ds),
        "image_auroc": float(roc_auc_score(labels, img_scores)) if len(set(labels)) > 1 else None,
    }
    if pix_gts.max() > 0:
        # subsample pixels so roc_auc_score stays memory-friendly on CPU
        rng = np.random.default_rng(0)
        idx = rng.choice(pix_gts.size, size=min(2_000_000, pix_gts.size), replace=False)
        result["pixel_auroc"] = float(roc_auc_score(pix_gts[idx], pix_maps[idx]))
    print(json.dumps(result, indent=2))

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.category}_{args.backbone}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
