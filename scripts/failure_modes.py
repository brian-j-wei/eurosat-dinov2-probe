"""==== failure-mode inspection ====
Top confusions, DINOv2 vs CNN agreement, misclassified example tiles."""

import matplotlib.pyplot as plt
import numpy as np

from common import FIGURES, RESULTS, RUNS, load_arrays, load_splits

NAMES = {"dinov2_probe": "DINOv2 probe", "small_cnn": "Small CNN"}


def preds(model, budget):
    return np.load(RUNS / f"{model}__{budget}__s0__pred.npy")


def top_confusions(y, p, classes, k=5):
    pairs = [(np.sum((y == t) & (p == q)), t, q) for t in range(len(classes))
             for q in range(len(classes)) if t != q]
    out = []
    for n, t, q in sorted(pairs, reverse=True)[:k]:
        out.append((classes[t], classes[q], int(n), n / np.sum(y == t)))
    return out


def main():
    images, labels, classes = load_arrays()
    test = np.asarray(load_splits()["test"])
    y = labels[test]
    md = ["# Failure modes (test set, draw 0)", ""]

    for budget in ("20", "all"):
        for model in NAMES:
            md += [f"## {NAMES[model]}, {budget} labels/class", "",
                   "| True | Predicted | Count | % of true class |", "|---|---|---|---|"]
            md += [f"| {t} | {q} | {n} | {r:.1%} |"
                   for t, q, n, r in top_confusions(y, preds(model, budget), classes)]
            md.append("")

    md += ["## DINOv2 vs CNN agreement", "", "| Labels/class | Both right | Only DINOv2 right | Only CNN right | Both wrong |",
           "|---|---|---|---|---|"]
    for budget in ("20", "all"):
        d = preds("dinov2_probe", budget) == y
        c = preds("small_cnn", budget) == y
        md.append(f"| {budget} | {np.sum(d & c)} | {np.sum(d & ~c)} | {np.sum(~d & c)} | {np.sum(~d & ~c)} |")
    (RESULTS / "failure_modes.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # example tiles: DINOv2 (all labels) top-4 confusions, 3 tiles each
    p_d, p_c = preds("dinov2_probe", "all"), preds("small_cnn", "all")
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(4, 3, figsize=(7, 10.2))
    for row, (t, q, n, _) in enumerate(top_confusions(y, p_d, classes, k=4)):
        ti, qi = classes.index(t), classes.index(q)
        hits = np.flatnonzero((y == ti) & (p_d == qi))
        for col, j in enumerate(rng.choice(hits, 3, replace=False)):
            ax = axes[row, col]
            ax.imshow(images[test[j]])
            ax.set_xticks([]), ax.set_yticks([])
            cnn = "CNN right" if p_c[j] == y[j] else f"CNN: {classes[p_c[j]]}"
            ax.set_title(f"{t} → {q}\n{cnn}", fontsize=8.5)
    fig.suptitle("DINOv2 probe mistakes, all labels (true → predicted)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "failure_examples.png", dpi=150, bbox_inches="tight", facecolor="white")

    # 1-row strip for the card: 2 tiles from each of the top-4 confusions
    fig, axes = plt.subplots(1, 8, figsize=(14, 2.3))
    rng = np.random.default_rng(1)
    for k, (t, q, n, _) in enumerate(top_confusions(y, p_d, classes, k=4)):
        hits = np.flatnonzero((y == classes.index(t)) & (p_d == classes.index(q)))
        for c, j in enumerate(rng.choice(hits, 2, replace=False)):
            ax = axes[2 * k + c]
            ax.imshow(images[test[j]])
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(f"{t} →\n{q}", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "failure_strip.png", dpi=150, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
