import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from common import (get_plt, load_full, cv_splits, MODEL_FACTORIES, scores, summarize,
                    paired_compare, save_table, FIG_DIR, RESULTS_DIR, SEED)
from feature_selection import rank_features

BASES = ["RF", "GB", "LR"]
FS_K = 10

class Columns:
    """Wraps a model so it only sees some columns (picked on its own training data)."""

    def __init__(self, key, k=None):
        self.key, self.k = key, k

    def fit(self, X, y):
        self.cols = (np.arange(X.shape[1]) if self.k is None
                     else rank_features(X, y, "gb_importance")[:self.k])
        self.m = MODEL_FACTORIES[self.key]().fit(X[:, self.cols], y)
        return self

    def predict(self, X):
        return self.m.predict(X[:, self.cols])

    def proba(self, X):
        return self.m.proba(X[:, self.cols])

def base_set(use_fs):
    return {b: (lambda b=b: Columns(b, FS_K if (use_fs and b == "RF") else None)) for b in BASES}

def stack_fold(Xtr, ytr, Xte, factories):
    """Return test-set probabilities for each base model and the stacked meta model."""
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    Z_tr = np.zeros((len(ytr), len(factories)))
    for itr, iva in inner.split(Xtr, ytr):
        for j, make in enumerate(factories.values()):
            Z_tr[iva, j] = make().fit(Xtr[itr], ytr[itr]).proba(Xtr[iva])

    fitted = {b: make().fit(Xtr, ytr) for b, make in factories.items()}
    Z_te = np.column_stack([fitted[b].proba(Xte) for b in factories])

    meta = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Z_tr, ytr)
    return fitted, Z_te, meta

def run_fold(fold, tr, te, X, y):
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    rows, coefs = [], []
    for use_fs in [False, True]:
        tag = " + FS" if use_fs else ""
        fitted, Z_te, meta = stack_fold(Xtr, ytr, Xte, base_set(use_fs))
        for j, b in enumerate(BASES):
            if use_fs and b != "RF":
                continue
            name = MODEL_FACTORIES[b].name + (" + FS" if use_fs else "")
            rows.append({"method": name, "fold": fold,
                         **scores(yte, fitted[b].predict(Xte), Z_te[:, j])})
        avg = Z_te.mean(axis=1)
        rows.append({"method": "Soft vote (average)" + tag, "fold": fold,
                     **scores(yte, (avg >= 0.5).astype(int), avg)})
        p = meta.predict_proba(Z_te)[:, 1]
        rows.append({"method": "Stacking" + tag, "fold": fold,
                     **scores(yte, (p >= 0.5).astype(int), p)})
        coefs.append({"version": "Stacking" + tag, "fold": fold,
                      **{f"w_{b}": c for b, c in zip(BASES, meta.coef_[0])}})
    return rows, coefs

def main():
    Xdf, y = load_full()
    X = Xdf.to_numpy(dtype=float)
    splits = cv_splits(X, y)
    print(f"Stacking: {X.shape[0]} students, {len(splits)} folds")

    out = Parallel(n_jobs=-1)(delayed(run_fold)(i, tr, te, X, y) for i, (tr, te) in enumerate(splits))
    res = pd.DataFrame([r for rows, _ in out for r in rows])
    coefs = pd.DataFrame([c for _, cs in out for c in cs])
    res.to_csv(RESULTS_DIR / "stacking_raw.csv", index=False)

    summ = summarize(res).round(3)
    save_table(summ, "stacking_summary")

    comps = []
    for base in ["Random Forest (scratch)", "Gradient Boosting", "Logistic Regression",
                 "Soft vote (average)"]:
        for metric in ["f1", "roc_auc", "bal_acc"]:
            comps.append(paired_compare(res, base, "Stacking", metric))
    for base in ["Stacking", "Random Forest (scratch) + FS"]:
        for metric in ["f1", "roc_auc", "bal_acc"]:
            comps.append(paired_compare(res, base, "Stacking + FS", metric))
    comps = pd.DataFrame(comps).round(4)
    save_table(comps, "stacking_paired")

    w = coefs.groupby("version")[[f"w_{b}" for b in BASES]].agg(["mean", "std"]).round(3)
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    save_table(w.reset_index(), "stacking_meta_weights")

    order = list(summ.method)
    plt = get_plt()
    if plt is not None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for ax, metric in zip(axes, ["f1", "roc_auc"]):
            m = summ.set_index("method").loc[order, f"{metric}_mean"]
            se = summ.set_index("method").loc[order, f"{metric}_std"] / np.sqrt(res.fold.nunique())
            colors = ["tab:red" if "Stacking" in n else "tab:blue" for n in order]
            ax.barh(order, m, xerr=se, color=colors, alpha=0.8, capsize=3)
            ax.set_xlim(m.min() - 0.05, m.max() + 0.03)
            ax.set_xlabel(metric.upper().replace("_", "-"))
            ax.invert_yaxis()
            ax.grid(axis="x", alpha=0.3)
        fig.suptitle("Stacking vs base models (10x5-fold CV, mean ± s.e.)")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "stacking_comparison.png", dpi=150)

    print(summ.to_string(index=False))
    print(comps[["baseline", "challenger", "metric", "mean_diff", "win_rate", "wilcoxon_p"]]
          .to_string(index=False))
    print(w.to_string())

if __name__ == "__main__":
    main()