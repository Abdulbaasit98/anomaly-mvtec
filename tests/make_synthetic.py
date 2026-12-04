"""Create a tiny MVTec-shaped synthetic dataset to smoke-test the pipeline.

Not a benchmark: normal images are smooth random textures, defects are dark rectangles.
Use only to check that loading, scoring and metrics run end to end.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/synthetic")
cat = "synth"
rng = np.random.default_rng(0)


def texture():
    t = gaussian_filter(rng.normal(size=(256, 256)), sigma=3)
    t = (t - t.min()) / (t.max() - t.min() + 1e-8)
    return (np.stack([t, t * 0.8, t * 0.6], -1) * 255).astype(np.uint8)


def defect(img):
    img = img.copy()
    y, x = rng.integers(40, 200, size=2)
    h, w = rng.integers(20, 40, size=2)
    img[y:y + h, x:x + w] = 20
    mask = np.zeros((256, 256), np.uint8)
    mask[y:y + h, x:x + w] = 255
    return img, mask


for sub in ["train/good", "test/good", "test/scratch", "ground_truth/scratch"]:
    (root / cat / sub).mkdir(parents=True, exist_ok=True)

for i in range(20):
    Image.fromarray(texture()).save(root / cat / "train/good" / f"{i:03d}.png")
for i in range(10):
    Image.fromarray(texture()).save(root / cat / "test/good" / f"{i:03d}.png")
for i in range(10):
    img, mask = defect(texture())
    Image.fromarray(img).save(root / cat / "test/scratch" / f"{i:03d}.png")
    Image.fromarray(mask).save(root / cat / "ground_truth/scratch" / f"{i:03d}_mask.png")
print("wrote", root / cat)
