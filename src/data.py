"""MVTec AD loader.

Expected layout (official release):
  <root>/<category>/train/good/*.png
  <root>/<category>/test/<defect_type>/*.png      (defect_type == "good" for normal)
  <root>/<category>/ground_truth/<defect_type>/*_mask.png
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class Sample:
    path: Path
    label: int          # 0 = normal, 1 = defective
    mask_path: Path | None


def list_samples(root: Path, category: str, split: str) -> list[Sample]:
    cat_dir = root / category
    samples: list[Sample] = []
    if split == "train":
        for p in sorted((cat_dir / "train" / "good").glob("*.png")):
            samples.append(Sample(p, 0, None))
        return samples
    if split != "test":
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    for defect_dir in sorted((cat_dir / "test").iterdir()):
        if not defect_dir.is_dir():
            continue
        defect = defect_dir.name
        for p in sorted(defect_dir.glob("*.png")):
            if defect == "good":
                samples.append(Sample(p, 0, None))
            else:
                mask = cat_dir / "ground_truth" / defect / f"{p.stem}_mask.png"
                samples.append(Sample(p, 1, mask))
    return samples


class MVTecDataset(Dataset):
    def __init__(self, root: Path, category: str, split: str, img_size: int = 256):
        self.samples = list_samples(root, category, split)
        self.img_size = img_size
        self.tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        s = self.samples[i]
        img = Image.open(s.path).convert("RGB")
        x = self.tf(img)
        if s.mask_path is not None and s.mask_path.exists():
            m = Image.open(s.mask_path).convert("L").resize((self.img_size, self.img_size), Image.NEAREST)
            mask = torch.from_numpy((np.array(m) > 0).astype(np.float32))
        else:
            mask = torch.zeros(self.img_size, self.img_size)
        return x, s.label, mask, str(s.path)
