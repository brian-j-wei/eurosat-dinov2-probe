"""==== data preprocessing ====
EuroSAT RGB -> uint8 array; 80/20 stratified test split; nested 20/100/all label budgets."""

import json

import numpy as np
from sklearn.model_selection import train_test_split
from torchvision.datasets import EuroSAT
from tqdm import tqdm

from common import ARRAYS, DATA, N_SEEDS, SEED, SPLITS


def main():
    ds = EuroSAT(root=DATA / "raw", download=True)
    images = np.empty((len(ds), 64, 64, 3), dtype=np.uint8)
    labels = np.empty(len(ds), dtype=np.int64)
    for i, (img, y) in enumerate(tqdm(ds, desc="decode")):
        images[i] = np.asarray(img.convert("RGB"))
        labels[i] = y
    np.savez(ARRAYS, images=images, labels=labels, classes=np.array(ds.classes))

    # test set: 20%, never used for training/tuning
    pool, test = train_test_split(np.arange(len(labels)), test_size=0.2, stratify=labels,
                                  random_state=SEED)
    pool, test = np.sort(pool), np.sort(test)

    # budgets: 3 draws, 20 ⊂ 100 per class
    budgets = {"20": [], "100": [], "all": [pool.tolist()]}
    for s in range(N_SEEDS["100"]):
        rng = np.random.default_rng(s)
        pick = {"20": [], "100": []}
        for c in range(len(ds.classes)):
            order = rng.permutation(pool[labels[pool] == c])
            pick["20"] += order[:20].tolist()
            pick["100"] += order[:100].tolist()
        for b in pick:
            budgets[b].append(sorted(pick[b]))

    SPLITS.write_text(json.dumps({"test": test.tolist(), "pool": pool.tolist(), "budgets": budgets}))
    print(f"{len(labels)} tiles, {len(ds.classes)} classes | pool {len(pool)} | test {len(test)}")


if __name__ == "__main__":
    main()
