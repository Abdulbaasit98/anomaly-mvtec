# Finding surface defects without defect labels: PatchCore-style anomaly detection on MVTec AD

A detector that learns only from defect-free images and flags anything that looks different.
It follows the PatchCore idea: patch features from an ImageNet-pretrained Wide-ResNet-50-2 are
stored in a memory bank, and each test patch is scored by its distance to the nearest stored patch.
The image score is the highest patch score; the patch scores, upsampled and smoothed, form the defect map.

## Results: all 15 MVTec AD categories

Wide-ResNet-50-2 (ImageNet) features, 50,000-patch memory bank with random subsampling, 256 px input.
Bottle was run on CPU; the other categories on a Colab GPU (NVIDIA L4), under a minute each.

| Category | Train images | Test images | Image AUROC | Pixel AUROC |
|---|---|---|---|---|
| bottle | 209 | 83 | 1.000 | 0.987 |
| cable | 224 | 150 | 0.992 | 0.988 |
| capsule | 219 | 132 | 0.963 | 0.990 |
| carpet | 280 | 117 | 0.989 | 0.988 |
| grid | 264 | 78 | 0.977 | 0.970 |
| hazelnut | 391 | 110 | 1.000 | 0.988 |
| leather | 245 | 124 | 1.000 | 0.992 |
| metal_nut | 220 | 115 | 0.996 | 0.988 |
| pill | 267 | 167 | 0.936 | 0.977 |
| screw | 320 | 160 | 0.858 | 0.989 |
| tile | 230 | 117 | 1.000 | 0.945 |
| toothbrush | 60 | 42 | 0.942 | 0.990 |
| transistor | 213 | 100 | 0.998 | 0.976 |
| wood | 247 | 79 | 0.987 | 0.926 |
| zipper | 240 | 151 | 0.979 | 0.984 |
| **mean (15 categories)** | | | **0.974** | **0.978** |

Per-category files: `results/<category>_timm.json`.

What the numbers say:
- Mean image AUROC 0.974 and mean pixel AUROC 0.978 over all 15 categories.
- Image AUROC rounds to 1.000 on 4 categories (bottle, hazelnut, leather, tile) and is 0.99 or higher on 3 more (cable, metal_nut, transistor).
- The weak cases are screw (0.858), pill (0.936) and toothbrush (0.942). Screws appear at many rotations and the defects are small,
  so a random 50k bank may miss rare but normal patches. Greedy coreset selection, which keeps the most spread-out patches,
  is the planned test of that explanation.
- Localization is weakest on wood (pixel 0.926) and tile (0.945), textures where defects blend into the natural pattern.

Limits:
- Random subsampling instead of the paper's greedy coreset, and 256 px input without the paper's center crop.
  The numbers are close to, but not directly comparable with, the published PatchCore results.
- One run per category (the memory bank subsampling uses a fixed seed).
- An earlier fallback run on bottle with a YOLOv8n backbone gave image AUROC 1.00 and pixel AUROC 0.986 (`results/bottle_yolo.json`).

## Run

```bash
pip install torch torchvision timm scikit-learn scipy pillow
# MVTec AD in data/mvtec_ad/<category>/{train,test,ground_truth}; WRN50 weights in models/
cd src
python run.py --root ../data/mvtec_ad --category bottle --backbone timm --weights ../models/wide_resnet50_2.pth --img 256 --bank 50000 --selection random
```

Results are written to `results/<category>_<backbone>.json`. The data (MVTec AD, CC BY-NC-SA 4.0) and model weights are not committed.

## Next

- Add greedy coreset selection and compare it with random subsampling at the same bank size.

## Run more categories in Colab

https://colab.research.google.com/github/Abdulbaasit98/anomaly-mvtec/blob/main/notebooks/mvtec_categories.ipynb

Choose a GPU runtime and run all cells. Category archives are downloaded into Google Drive under `MyDrive/mvtec/` if they are not there yet.
