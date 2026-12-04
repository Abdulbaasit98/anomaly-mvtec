# Finding surface defects without defect labels: PatchCore-style anomaly detection on MVTec AD

A detector that learns only from defect-free images and flags anything that looks different.
It follows the PatchCore idea: patch features from an ImageNet-pretrained Wide-ResNet-50-2 are
stored in a memory bank, and each test patch is scored by its distance to the nearest stored patch.
The image score is the highest patch score; the patch scores, upsampled and smoothed, form the defect map.

## Results

| Category | Backbone | Memory bank | Selection | Test images | Image AUROC | Pixel AUROC |
|---|---|---|---|---|---|---|
| bottle | Wide-ResNet-50-2 (ImageNet) | 50,000 patches | random | 83 | 1.00 | 0.987 |
| bottle | YOLOv8n (fallback backbone) | 50,000 patches | random | 83 | 1.00 | 0.986 |

Source files: `results/bottle_timm.json`, `results/bottle_yolo.json`. Input size 256 px, 209 training images.

Limits:
- One category so far. This is not a full MVTec AD benchmark and should not be compared with published PatchCore numbers.
- The memory bank uses random subsampling instead of the paper's greedy coreset. A greedy coreset on 2 CPU cores did not finish on a 10k bank; it needs a faster implementation or a GPU.

## Run

```bash
pip install torch torchvision timm scikit-learn scipy pillow
# MVTec AD in data/mvtec_ad/<category>/{train,test,ground_truth}; WRN50 weights in models/
cd src
python run.py --root ../data/mvtec_ad --category bottle --backbone timm --weights ../models/wide_resnet50_2.pth --img 256 --bank 50000 --selection random
```

Results are written to `results/<category>_<backbone>.json`. The data (MVTec AD, CC BY-NC-SA 4.0) and model weights are not committed.

## Next

- Run more categories (capsule, screw, carpet, metal_nut) and report a per-category table.
- Add greedy coreset selection and compare it with random subsampling at the same bank size.

## Run more categories in Colab

https://colab.research.google.com/github/Abdulbaasit98/anomaly-mvtec/blob/main/notebooks/mvtec_categories.ipynb

Put the MVTec AD category archives (for example `capsule.tar.xz`) in Google Drive under `MyDrive/mvtec/`, choose a GPU runtime, and run all cells.
