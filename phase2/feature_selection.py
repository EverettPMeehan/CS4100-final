import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

from common import (get_plt, load_full, cv_splits, MODEL_FACTORIES, scores, summarize,
                    paired_compare, save_table, FIG_DIR, RESULTS_DIR, SEED)

K_GRID = [5, 10, 15, 20, 30, 40, 56]
CHOSEN_K = 10
CHOSEN_SELECTOR = "gb_importance"
CONFIRM_SEED = 2026
INNER_K_GRID = [5, 10, 15, 20, 30, 56]
MODELS = ["RF", "GB"]

def rank_features(X, y, method):
    """Return feature indices sorted from most to least useful (training data only)."""
    if method == "mutual_info":
        s = mutual_info_classif(X, y, discrete_features=False, random_state=SEED)
    elif method == "gb_importance":
        s = GradientBoostingClassifier(n_estimators=100, max_depth=2,
                                       random_state=SEED).fit(X, y).feature_importances_
    else:
        raise ValueError(method)
    return np.argsort(-s, kind="mergesort")

def choose_k(Xtr, ytr, model_key, selector):
    """Inner 3-fold CV on the training fold -> k with the best mean ROC-AUC."""
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    res = {k: [] for k in INNER_K_GRID}
    for itr, iva in inner.split(Xtr, ytr):
        order = rank_features(Xtr[itr], ytr[itr], selector)
        for k in INNER_K_GRID:
            cols = order[:k]
            m = MODEL_FACTORIES[model_key]().fit(Xtr[itr][:, cols], ytr[itr])
            res[k].append(roc_auc_score(ytr[iva], m.proba(Xtr[iva][:, cols])))
    return max(INNER_K_GRID, key=lambda k: (np.mean(res[k]), -k))

def run_fold(fold, tr, te, X, y):
    rows, picks = [], []
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]

    for method in ["mutual_info", "gb_importance"]:
        order = rank_features(Xtr, ytr, method)
        for k in K_GRID:
            cols = order[:k]
            for mk in MODELS:
                m = MODEL_FACTORIES[mk]().fit(Xtr[:, cols], ytr)
                rows.append({"part": "sweep", "selector": method, "k": k, "model": mk,
                             "fold": fold, **scores(yte, m.predict(Xte[:, cols]),
                                                    m.proba(Xte[:, cols]))})

    for method in ["mutual_info", "gb_importance"]:
        order = rank_features(Xtr, ytr, method)
        for mk in MODELS:
            k = choose_k(Xtr, ytr, mk, method)
            picks.append({"fold": fold, "selector": method, "model": mk, "k": k,
                          "features": list(order[:k])})
            cols = order[:k]
            m = MODEL_FACTORIES[mk]().fit(Xtr[:, cols], ytr)
            rows.append({"part": "nested", "selector": method, "k": k, "model": mk, "fold": fold,
                         **scores(yte, m.predict(Xte[:, cols]), m.proba(Xte[:, cols]))})
    return rows, picks

def run_confirm_fold(fold, tr, te, X, y):
    """Part C: all features vs top-CHOSEN_K features, on folds never used for choosing k."""
    rows = []
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    order = rank_features(Xtr, ytr, CHOSEN_SELECTOR)
    for k in [X.shape[1], CHOSEN_K]:
        cols = order[:k]
        for mk in MODELS:
            m = MODEL_FACTORIES[mk]().fit(Xtr[:, cols], ytr)
            label = f"{mk} (all {X.shape[1]} features)" if k == X.shape[1] \
                else f"{mk} + FS (top {CHOSEN_K})"
            rows.append({"method": label, "model": mk, "k": k, "fold": fold,
                         **scores(yte, m.predict(Xte[:, cols]), m.proba(Xte[:, cols]))})
    return rows

def main():
    Xdf, y = load_full()
    X = Xdf.to_numpy(dtype=float)
    names = np.array(Xdf.columns)
    splits = cv_splits(X, y)
    print(f"Feature selection: {X.shape[0]} students, {X.shape[1]} features, {len(splits)} folds")

    out = Parallel(n_jobs=-1)(delayed(run_fold)(i, tr, te, X, y) for i, (tr, te) in enumerate(splits))
    res = pd.DataFrame([r for rows, _ in out for r in rows])
    picks = pd.DataFrame([p for _, ps in out for p in ps])
    res.to_csv(RESULTS_DIR / "feature_selection_raw.csv", index=False)

    sweep = res[res.part == "sweep"]
    sweep_tab = (sweep.groupby(["selector", "model", "k"])[["f1", "roc_auc"]]
                 .agg(["mean", "std"]).round(3))
    sweep_tab.columns = [f"{a}_{b}" for a, b in sweep_tab.columns]
    save_table(sweep_tab.reset_index(), "feature_selection_sweep")

    plt = get_plt()
    if plt is not None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
        for ax, metric in zip(axes, ["f1", "roc_auc"]):
            for (sel, mk), g in sweep.groupby(["selector", "model"]):
                m = g.groupby("k")[metric].mean()
                se = g.groupby("k")[metric].std() / np.sqrt(g.fold.nunique())
                ls = "-" if sel == "mutual_info" else "--"
                ax.errorbar(m.index, m.values, yerr=se.values, ls=ls, marker="o", capsize=3,
                            label=f"{mk}, {sel.replace('_', ' ')}")
            ax.axvline(56, color="grey", lw=0.8, ls=":")
            ax.set_xlabel("number of features kept (k)  [56 = all, Phase 1]")
            ax.set_ylabel(metric.upper().replace("_", "-"))
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=8)
        fig.suptitle("Feature selection sweep (10x5-fold CV, mean ± s.e.)")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "feature_selection_sweep.png", dpi=150)

    base = sweep[(sweep.selector == "mutual_info") & (sweep.k == 56)].copy()
    base["method"] = base.model + " (all 56 features)"
    nested = res[res.part == "nested"].copy()
    nested["method"] = nested.model + " + FS (" + nested.selector.str.replace("_", " ") + ")"
    both = pd.concat([base, nested])
    save_table(summarize(both).round(3), "feature_selection_nested_summary")

    comps = []
    for mk in MODELS:
        for sel in ["mutual info", "gb importance"]:
            for metric in ["f1", "roc_auc", "bal_acc"]:
                comps.append(paired_compare(both, f"{mk} (all 56 features)",
                                            f"{mk} + FS ({sel})", metric))
    save_table(pd.DataFrame(comps).round(4), "feature_selection_nested_paired")

    k_tab = picks.groupby(["selector", "model"]).k.describe()[["mean", "50%", "min", "max"]].reset_index()
    save_table(k_tab.round(1), "feature_selection_chosen_k")

    sel_rf = picks[(picks.selector == "gb_importance") & (picks.model == "RF")]
    freq = pd.Series([names[i] for f in sel_rf.features for i in f]).value_counts() / len(sel_rf)
    freq = freq.rename("selection_rate").reset_index().rename(columns={"index": "feature"})
    save_table(freq.head(20).round(3), "feature_selection_top_features")

    csplits = cv_splits(X, y, seed=CONFIRM_SEED)
    cout = Parallel(n_jobs=-1)(delayed(run_confirm_fold)(i, tr, te, X, y)
                               for i, (tr, te) in enumerate(csplits))
    conf = pd.DataFrame([r for rows in cout for r in rows])
    conf.to_csv(RESULTS_DIR / "feature_selection_confirm_raw.csv", index=False)
    save_table(summarize(conf).round(3), "feature_selection_summary")
    ccomps = [paired_compare(conf, f"{mk} (all {X.shape[1]} features)",
                             f"{mk} + FS (top {CHOSEN_K})", metric)
              for mk in MODELS for metric in ["f1", "roc_auc", "bal_acc"]]
    save_table(pd.DataFrame(ccomps).round(4), "feature_selection_paired")

    print(summarize(both).round(3).to_string(index=False))
    print(summarize(conf).round(3).to_string(index=False))
    print(pd.DataFrame(ccomps).round(3).to_string(index=False))
    print(k_tab.round(1).to_string(index=False))
    print(freq.head(12).round(2).to_string(index=False))

if __name__ == "__main__":
    main()