# Finding surface defects without defect labels: PatchCore-style anomaly detection on MVTec AD

A detector that learns only from defect-free images and flags anything that looks different.
It follows the PatchCore idea: patch features from an ImageNet-pretrained Wide-ResNet-50-2 are
stored in a memory bank, and each test patch is scored by its distance to the nearest stored patch.
The image score is the highest patch score; the patch scores, upsampled and smoothed, form the defect map.

## Results

Wide-ResNet-50-2 (ImageNet) features, 50,000-patch memory bank with random subsampling, 256 px input.
Bottle was run on CPU; the other categories on a Colab GPU (NVIDIA L4), under a minute each.

| Category | Train images | Test images | Image AUROC | Pixel AUROC |
|---|---|---|---|---|
| bottle | 209 | 83 | 1.000 | 0.987 |
| capsule | 219 | 132 | 0.963 | 0.990 |
| carpet | 280 | 117 | 0.989 | 0.988 |
| metal_nut | 220 | 115 | 0.996 | 0.988 |
| screw | 320 | 160 | 0.858 | 0.989 |
| **mean (5 categories)** | | | **0.961** | **0.988** |

Per-category files: `results/<category>_timm.json`.

What the numbers say:
- Defect localization is strong in every category (pixel AUROC 0.988 to 0.990).
- Screw is the weak case (image AUROC 0.858). Screws appear at many rotations and the defects are small,
  so a random 50k bank may miss rare but normal patches. Greedy coreset selection, which keeps the most
  spread-out patches, is the planned test of that explanation.

Limits:
- 5 of the 15 MVTec AD categories. The mean is over these 5 only and is not comparable with published full-benchmark PatchCore results.
- Random subsampling instead of the paper's greedy coreset.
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

- Run the remaining 10 categories.
- Add greedy coreset selection and compare it with random subsampling at the same bank size.

## Run more categories in Colab

https://colab.research.google.com/github/Abdulbaasit98/anomaly-mvtec/blob/main/notebooks/mvtec_categories.ipynb

Choose a GPU runtime and run all cells. Category archives are downloaded into Google Drive under `MyDrive/mvtec/` if they are not there yet.
