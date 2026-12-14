"""Shared paths, splits, CV protocol, metrics."""

import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"
FIGURES = ROOT / "figures"
SEED = 5104

ARRAYS = DATA / "eurosat_rgb.npz"
SPLITS = DATA / "splits.json"

BUDGETS = ["20", "100", "all"]  # labels per class
N_SEEDS = {"20": 3, "100": 3, "all": 1}
CV_FOLDS = 5
TUNE_CAP = 5000  # sklearn grid search: max tuning samples


def load_arrays():
    d = np.load(ARRAYS, allow_pickle=False)
    return d["images"], d["labels"], [str(c) for c in d["classes"]]


def load_splits():
    return json.loads(SPLITS.read_text())


def runs(splits):
    for budget in BUDGETS:
        for seed, idx in enumerate(splits["budgets"][budget]):
            yield budget, seed, np.asarray(idx)


def cv():
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)


def tuning_subset(idx, labels):
    if len(idx) <= TUNE_CAP:
        return idx
    sub, _ = train_test_split(idx, train_size=TUNE_CAP, stratify=labels[idx], random_state=SEED)
    return np.sort(sub)


def scores(y_true, y_pred):
    return {"accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, average="macro")}


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0


def save_run(model, budget, seed, n_train, y_test, y_pred, times, params):
    RUNS.mkdir(parents=True, exist_ok=True)
    tag = f"{model}__{budget}__s{seed}"
    row = {"model": model, "budget": budget, "seed": seed, "n_train": int(n_train),
           **scores(y_test, y_pred), **times, "params": params}
    (RUNS / f"{tag}.json").write_text(json.dumps(row, indent=1, default=str))
    np.save(RUNS / f"{tag}__pred.npy", y_pred.astype(np.int8))
    print(f"{tag}: acc={row['accuracy']:.3f} f1={row['macro_f1']:.3f} "
          + " ".join(f"{k}={v:.1f}s" for k, v in times.items()) + f" {params}", flush=True)
    return row
