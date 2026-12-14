"""==== baseline evaluation ====
Pixels -> standardize -> whitened PCA -> logistic regression / RBF-SVM. 5-fold CV grid search."""

import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import SEED, Timer, cv, load_arrays, load_splits, runs, save_run, tuning_subset

MODELS = {
    "pca_logreg": (LogisticRegression(max_iter=3000),  # alpha = 1/C
                   {"pca__n_components": [5, 10, 25, 50, 100],
                    "clf__alpha": [1000, 100, 10, 1, 0.1, 0.01]}),
    "pca_svm": (SVC(kernel="rbf"),
                {"pca__n_components": [5, 10, 25, 50], "clf__C": [1, 10, 100],
                 "clf__gamma": [0.01, 0.03, 0.1, 0.3, 1.0]}),
}


def pipeline(clf):
    return Pipeline([("scale", StandardScaler()),
                     ("pca", PCA(whiten=True, svd_solver="randomized", random_state=SEED)),
                     ("clf", clf)])


def main(names):
    images, labels, _ = load_arrays()
    X = images.reshape(len(images), -1).astype(np.float32) / 255.0
    splits = load_splits()
    test = np.asarray(splits["test"])

    for name in names:
        clf, grid = MODELS[name]
        for budget, seed, idx in runs(splits):
            tune_idx = tuning_subset(idx, labels)
            search = GridSearchCV(pipeline(clf), grid, cv=cv(), scoring="f1_macro", n_jobs=8,
                                  refit=False)
            with Timer() as t_tune:
                search.fit(X[tune_idx], labels[tune_idx])

            model = pipeline(clf).set_params(**search.best_params_)
            with Timer() as t_fit:
                model.fit(X[idx], labels[idx])
            with Timer() as t_inf:
                pred = model.predict(X[test])

            save_run(name, budget, seed, len(idx), labels[test], pred,
                     {"tune_s": t_tune.seconds, "fit_s": t_fit.seconds, "infer_s": t_inf.seconds},
                     {**search.best_params_, "cv_macro_f1": round(float(search.best_score_), 4),
                      "tuned_on": len(tune_idx)})


if __name__ == "__main__":
    main(sys.argv[1:] or list(MODELS))
