"""Summary tables (results/) + figures (figures/)."""

import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402

from common import BUDGETS, FIGURES, RESULTS, RUNS, load_arrays, load_splits  # noqa: E402

# fixed order + color per model
MODELS = {
    "dinov2_probe": ("DINOv2 + linear probe (novel)", "#257de0"),
    "small_cnn": ("Small CNN", "#f47230"),
    "pca_svm": ("PCA + RBF-SVM", "#00b894"),
    "pca_logreg": ("PCA + logistic regression", "#f2a600"),
}
SHORT = {"dinov2_probe": "DINOv2 probe", "small_cnn": "Small CNN",
         "pca_svm": "PCA + SVM", "pca_logreg": "PCA + LogReg"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 11, "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": GRID,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def load_runs():
    rows = [json.loads(p.read_text()) for p in sorted(RUNS.glob("*.json"))]
    df = pd.DataFrame(rows)
    df["budget"] = pd.Categorical(df["budget"], BUDGETS, ordered=True)
    df["model"] = pd.Categorical(df["model"], list(MODELS), ordered=True)
    return df.sort_values(["model", "budget", "seed"])


def summarize(df):
    agg = (df.groupby(["model", "budget"], observed=True)
             .agg(n_train=("n_train", "first"), runs=("seed", "count"),
                  acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"),
                  f1_mean=("macro_f1", "mean"), f1_std=("macro_f1", "std"),
                  tune_s=("tune_s", "mean"), fit_s=("fit_s", "mean"), infer_s=("infer_s", "mean"))
             .reset_index())
    agg.to_csv(RESULTS / "summary.csv", index=False)

    def pm(m, s):
        return f"{m:.3f}" if np.isnan(s) else f"{m:.3f} ± {s:.3f}"

    lines = ["| Model | Labels/class | n train | Accuracy | Macro-F1 | Tune (s) | Train (s) | Inference (s) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in agg.itertuples():
        lines.append(f"| {MODELS[r.model][0]} | {r.budget} | {r.n_train:,} | {pm(r.acc_mean, r.acc_std)} | "
                     f"{pm(r.f1_mean, r.f1_std)} | {r.tune_s:.1f} | {r.fit_s:.1f} | {r.infer_s:.2f} |")
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return agg


def preds(model, budget, seed=0):
    return np.load(RUNS / f"{model}__{budget}__s{seed}__pred.npy")


def fig_sample_tiles(images, labels, classes, splits):
    rng = np.random.default_rng(0)
    pool = np.asarray(splits["pool"])
    fig, axes = plt.subplots(2, len(classes), figsize=(15, 3.35),
                             gridspec_kw={"hspace": 0.03, "wspace": 0.06})
    for c, name in enumerate(classes):
        pick = rng.choice(pool[labels[pool] == c], 2, replace=False)
        for row, i in enumerate(pick):
            ax = axes[row, c]
            ax.imshow(images[i])
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
        axes[1, c].set_xlabel(name.replace("Herbaceous", "Herbaceous\n"), fontsize=9.5, color=TEXT)
    fig.suptitle("EuroSAT: 64×64 px Sentinel-2 RGB tiles, 2 random training examples per class",
                 x=0.125, ha="left", fontsize=12)
    fig.savefig(FIGURES / "sample_tiles.png")
    plt.close(fig)


def fig_label_efficiency(agg, splits, n_classes):
    n_all = len(splits["pool"]) / n_classes
    xs = {"20": 20, "100": 100, "all": n_all}
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ends = []
    for model, (label, color) in MODELS.items():
        d = agg[agg.model == model]
        x = [xs[b] for b in d.budget]
        ax.errorbar(x, d.f1_mean, yerr=d.f1_std.fillna(0), color=color, lw=2, marker="o", ms=7,
                    mec="white", mew=1.5, capsize=3, label=label)
        ends.append([d.f1_mean.iloc[-1], SHORT[model]])
    # end labels, de-overlapped
    ends.sort(reverse=True)
    for i in range(1, len(ends)):
        ends[i][0] = min(ends[i][0], ends[i - 1][0] - 0.055)
    for y, name in ends:
        ax.annotate(name, (n_all, y), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=10, color=TEXT)
    ax.set_xscale("log")
    ax.set_xticks(list(xs.values()))
    ax.set_xticklabels(["20", "100", "all (1,600–2,400)"])
    ax.minorticks_off()
    ax.set_xlim(15, n_all * 3.2)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Labeled training images per class (log scale)")
    ax.set_ylabel("Macro-F1 on hold-out test set")
    ax.set_title("Label efficiency: macro-F1 vs. number of labels", loc="left", fontsize=12)
    ax.legend(frameon=False, loc="lower right", fontsize=9.5)
    ax.text(0, -0.2, "Points: mean over 3 random label draws (1 for 'all'); bars: ±1 std. "
            "Test set: 5,400 tiles.", transform=ax.transAxes, fontsize=8.5, color=TEXT2)
    fig.savefig(FIGURES / "label_efficiency.png")
    plt.close(fig)


def fig_runtime(agg):
    d = agg[agg.budget == "all"].set_index("model").loc[list(MODELS)]
    names = [MODELS[m][0] for m in d.index]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True)
    for ax, col, title in [(axes[0], "fit_s", "Training time (s)"),
                           (axes[1], "infer_s", "Inference time on 5,400 test tiles (s)")]:
        y = np.arange(len(d))[::-1]
        ax.barh(y, d[col], height=0.55, color="#257de0")
        for yi, v in zip(y, d[col]):
            ax.text(v + d[col].max() * 0.015, yi, f"{v:,.1f}", va="center", fontsize=9.5, color=TEXT)
        ax.set_yticks(y)
        ax.set_yticklabels(names)
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, d[col].max() * 1.15)
        ax.grid(axis="y", visible=False)
        ax.set_title(title, loc="left", fontsize=11)
    fig.suptitle("Compute cost with all labels (21,600 training tiles, RTX 4060 Laptop GPU)",
                 x=0.02, ha="left", fontsize=12, y=1.04)
    fig.text(0.02, -0.08, "DINOv2 times include feature extraction (train: the labeled tiles; "
             "inference: the test tiles). Hyperparameter search time is excluded; see summary.md.",
             fontsize=8.5, color=TEXT2)
    fig.savefig(FIGURES / "runtime.png")
    plt.close(fig)


def fig_confusion(labels, classes, splits):
    y = labels[np.asarray(splits["test"])]
    panels = [("small_cnn", "20"), ("dinov2_probe", "20"), ("small_cnn", "all"), ("dinov2_probe", "all")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 11.5))
    for ax, (model, budget) in zip(axes.flat, panels):
        p = preds(model, budget)
        cm = confusion_matrix(y, p, normalize="true")
        ax.imshow(cm, cmap=BLUES, vmin=0, vmax=1)
        ax.grid(False)
        for i in range(len(classes)):
            for j in range(len(classes)):
                if cm[i, j] >= 0.05:
                    ax.text(j, i, f"{cm[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=8,
                            color="white" if cm[i, j] > 0.55 else TEXT)
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8.5)
        ax.set_yticks(range(len(classes)))
        ax.set_yticklabels(classes, fontsize=8.5)
        f1 = f1_score(y, p, average="macro")
        lab = "20 labels/class (draw 0)" if budget == "20" else "all labels"
        ax.set_title(f"{MODELS[model][0]}, {lab}: macro-F1 {f1:.3f}", loc="left", fontsize=10.5)
        ax.set_xlabel("Predicted", fontsize=9.5)
        ax.set_ylabel("True", fontsize=9.5)
    fig.suptitle("Confusion matrices (rows sum to 1; cells ≥ .05 labeled)", x=0.06, ha="left",
                 fontsize=12, y=0.995)
    fig.tight_layout()
    fig.savefig(FIGURES / "confusion.png")
    plt.close(fig)


def fig_per_class_f1(labels, classes, splits, n_seeds=3):
    y = labels[np.asarray(splits["test"])]
    mat = np.array([[np.mean([f1_score(y, preds(m, "20", s), average=None)[c] for s in range(n_seeds)])
                     for c in range(len(classes))] for m in MODELS])
    fig, ax = plt.subplots(figsize=(12, 3.4))
    ax.imshow(mat, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if mat[i, j] > 0.55 else TEXT)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels([v[0] for v in MODELS.values()], fontsize=9.5)
    ax.set_title("Per-class F1 with 20 labels per class (mean of 3 draws)", loc="left", fontsize=12)
    fig.savefig(FIGURES / "per_class_f1.png")
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    images, labels, classes = load_arrays()
    splits = load_splits()
    df = load_runs()
    df.drop(columns="params").to_csv(RESULTS / "all_runs.csv", index=False)
    agg = summarize(df)
    fig_sample_tiles(images, labels, classes, splits)
    fig_label_efficiency(agg, splits, len(classes))
    fig_runtime(agg)
    fig_confusion(labels, classes, splits)
    fig_per_class_f1(labels, classes, splits)
    print(f"figures -> {FIGURES}")


if __name__ == "__main__":
    main()
