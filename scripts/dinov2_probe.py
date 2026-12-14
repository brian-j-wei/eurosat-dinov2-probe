"""==== novel technique ====
Frozen DINOv2 ViT-S/14 CLS features (64->224 px) + logistic regression probe.
Times include feature extraction (train tiles in fit, test tiles in inference)."""

import json

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import DATA, Timer, cv, load_arrays, load_splits, runs, save_run, tuning_subset

FEATS = DATA / "dinov2_cls.npy"
FEAT_TIMES = DATA / "dinov2_extract_times.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)  # ImageNet
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
GRID = {"clf__alpha": [1000, 100, 10, 1, 0.1, 0.01, 0.001]}  # alpha = 1/C


def preprocess(batch_uint8):
    x = torch.from_numpy(batch_uint8).to(DEVICE).permute(0, 3, 1, 2).float() / 255
    x = F.interpolate(x, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
    return (x - MEAN.to(DEVICE)) / STD.to(DEVICE)


@torch.inference_mode()
def extract(model, images, batch=256):
    out = [model(preprocess(images[i:i + batch])).cpu() for i in range(0, len(images), batch)]
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    return torch.cat(out).numpy()


def extract_all(images, splits):
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(DEVICE).eval()
    extract(model, images[:512])  # warm-up
    feats = np.zeros((len(images), 384), dtype=np.float32)
    times = {}
    for part in ("pool", "test"):
        idx = np.asarray(splits[part])
        with Timer() as t:
            feats[idx] = extract(model, images[idx])
        times[part] = {"seconds": t.seconds, "n": len(idx), "per_image_s": t.seconds / len(idx)}
        print(f"extract {part}: {len(idx)} tiles, {t.seconds:.1f}s")
    np.save(FEATS, feats)
    FEAT_TIMES.write_text(json.dumps(times, indent=1))


def probe():
    return Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=3000))])


def main():
    images, labels, _ = load_arrays()
    splits = load_splits()
    if not FEATS.exists():
        extract_all(images, splits)
    feats = np.load(FEATS)
    ext = json.loads(FEAT_TIMES.read_text())
    test = np.asarray(splits["test"])

    for budget, seed, idx in runs(splits):
        tune_idx = tuning_subset(idx, labels)
        search = GridSearchCV(probe(), GRID, cv=cv(), scoring="f1_macro", n_jobs=8, refit=False)
        with Timer() as t_tune:
            search.fit(feats[tune_idx], labels[tune_idx])

        model = probe().set_params(**search.best_params_)
        with Timer() as t_fit:
            model.fit(feats[idx], labels[idx])
        with Timer() as t_inf:
            pred = model.predict(feats[test])

        extract_train = ext["pool"]["per_image_s"] * len(idx)
        extract_test = ext["test"]["seconds"]
        save_run("dinov2_probe", budget, seed, len(idx), labels[test], pred,
                 {"tune_s": t_tune.seconds, "fit_s": extract_train + t_fit.seconds,
                  "infer_s": extract_test + t_inf.seconds},
                 {**search.best_params_, "cv_macro_f1": round(float(search.best_score_), 4),
                  "tuned_on": len(tune_idx), "probe_fit_s": round(t_fit.seconds, 2),
                  "extract_train_s": round(extract_train, 2),
                  "extract_test_s": round(extract_test, 2)})


if __name__ == "__main__":
    main()
