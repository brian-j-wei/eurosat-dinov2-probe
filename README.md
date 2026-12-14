# Label-efficient land-use mapping on EuroSAT

CSE5104 FL26, Project 3. Frozen **DINOv2 ViT-S/14 + linear probe** vs. three course baselines
(PCA + logistic regression, PCA + RBF-SVM, small CNN) at **20 / 100 / all** labels per class.

## Data
[EuroSAT](https://github.com/phelber/EuroSAT) RGB: 27,000 Sentinel-2 tiles, 64×64, 10 classes.
Downloaded by `prepare_data.py` (torchvision).

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/check_env.py
```
Tested: Python 3.12, RTX 4060 Laptop (8 GB). Runs on CPU too (slower).

## Run
```bash
./run_all.sh
```

| Step | Script | Section header |
|---|---|---|
| 1 | `prepare_data.py` | `data preprocessing` |
| 2 | `baselines_pca.py`, `baseline_cnn.py` | `baseline evaluation` |
| 3 | `dinov2_probe.py` | `novel technique` |
| 4 | `failure_modes.py` | `failure-mode inspection` |
| 5 | `make_figures.py` | tables + figures |
| 6 | `report/make_card.py` | 1-page card |

## Protocol
- Test: 20% stratified hold-out (5,400 tiles), seed 5104. Final predictions only.
- Budgets: 20 / 100 per class (3 nested draws), all (21,600).
- Tuning: 5-fold stratified CV on the labeled subset, macro-F1. sklearn models tune on ≤ 5,000 samples, then refit on all of it.
- Timing: train = final fit, inference = 5,400 test tiles. DINOv2 includes feature extraction.

## Live demo
`demo.ipynb` (kernel: this `.venv`): raw data → DINOv2 features → 20-label comparison → inference speed → failure cases. Runs in under 1 min using cached features and the CV-chosen settings.

## Outputs
- `results/summary.md`: main table
- `results/failure_modes.md`: failure-mode tables
- `results/runs/`: per-run metrics + test predictions
- `figures/`: plots
- `report/experiment_card.pdf`: Part C
