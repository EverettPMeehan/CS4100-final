import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from student_project.student_project import (
    load_data, preprocess_data, RandomForest, train_gb_pipeline,
)

warnings.filterwarnings("ignore")

FULL_DATA = REPO_ROOT / "datasets" / "student-mat.csv"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
FIG_DIR = Path(__file__).resolve().parent / "figures"
RESULTS_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

SEED = 42
N_SPLITS = 5
N_REPEATS = 10

RF_TREES = 50
RF_DEPTH = 5

def load_full():
    """Full UCI dataset (395 students), preprocessed with the Phase 1 pipeline."""
    if not FULL_DATA.exists():
        raise FileNotFoundError(f"Phase 2 needs the full dataset at {FULL_DATA}")
    proc = preprocess_data(load_data(FULL_DATA))
    X = proc.drop(columns=["at_risk"])
    y = proc["at_risk"].to_numpy().astype(int)
    return X, y

def cv_splits(X, y, n_splits=N_SPLITS, n_repeats=N_REPEATS, seed=SEED):
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    return list(rskf.split(X, y))

class ScratchRF:
    """Phase 1 from-scratch RandomForest (bagging + majority vote)."""
    name = "Random Forest (scratch)"

    def __init__(self, n_estimators=RF_TREES, max_depth=RF_DEPTH, random_state=SEED):
        self.rf = RandomForest(n_estimators=n_estimators, max_depth=max_depth,
                               random_state=random_state)

    def fit(self, X, y):
        self.rf.fit(np.asarray(X, dtype=float), np.asarray(y))
        return self

    def predict(self, X):
        return np.asarray(self.rf.predict(np.asarray(X, dtype=float))).astype(int)

    def proba(self, X):

        X = np.asarray(X, dtype=float)
        votes = np.array([np.asarray(t.predict(X)) for t in self.rf.trees]).astype(int)
        return votes.mean(axis=0)

class GB:
    """Phase 1 Gradient Boosting pipeline."""
    name = "Gradient Boosting"

    def fit(self, X, y):
        self.cols = [f"f{i}" for i in range(np.asarray(X).shape[1])]
        self.model = train_gb_pipeline(pd.DataFrame(np.asarray(X, dtype=float), columns=self.cols),
                                       np.asarray(y))
        return self

    def _df(self, X):
        return pd.DataFrame(np.asarray(X, dtype=float), columns=self.cols)

    def predict(self, X):
        return self.model.predict(self._df(X)).astype(int)

    def proba(self, X):
        return self.model.predict_proba(self._df(X))[:, 1]

class LR:
    """Class-balanced logistic regression (the extra, non-tree model)."""
    name = "Logistic Regression"

    def __init__(self, C=0.5):
        self.C = C

    def fit(self, X, y):
        self.model = LogisticRegression(C=self.C, class_weight="balanced", max_iter=2000)
        self.model.fit(np.asarray(X, dtype=float), np.asarray(y))
        return self

    def predict(self, X):
        return self.model.predict(np.asarray(X, dtype=float)).astype(int)

    def proba(self, X):
        return self.model.predict_proba(np.asarray(X, dtype=float))[:, 1]

MODEL_FACTORIES = {"RF": ScratchRF, "GB": GB, "LR": LR}

def scores(y_true, y_pred, p):
    out = {"f1": f1_score(y_true, y_pred, zero_division=0),
           "bal_acc": balanced_accuracy_score(y_true, y_pred)}
    try:
        out["roc_auc"] = roc_auc_score(y_true, p)
    except ValueError:
        out["roc_auc"] = np.nan
    return out

def summarize(df, group_col="method", metrics=("f1", "roc_auc", "bal_acc")):
    """mean ± std of each metric over the CV folds."""
    agg = df.groupby(group_col, sort=False)[list(metrics)].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    return agg.reset_index()

def paired_compare(df, baseline, challenger, metric, group_col="method", fold_col="fold"):
    """Compare two methods fold-by-fold (same folds): mean difference, win rate, Wilcoxon p.
    Note: CV folds overlap in training data, so p-values are optimistic — we report the
    win rate alongside them."""
    a = df[df[group_col] == baseline].set_index(fold_col)[metric]
    b = df[df[group_col] == challenger].set_index(fold_col)[metric]
    d = (b - a.reindex(b.index)).dropna()
    try:
        p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    except ValueError:
        p = np.nan
    return {"baseline": baseline, "challenger": challenger, "metric": metric,
            "baseline_mean": a.mean(), "challenger_mean": b.mean(),
            "mean_diff": d.mean(), "win_rate": (d > 0).mean(),
            "tie_rate": (d == 0).mean(), "wilcoxon_p": p, "n_folds": len(d)}

def save_table(df, name, floatfmt=3):
    df.to_csv(RESULTS_DIR / f"{name}.csv", index=False)
    with open(RESULTS_DIR / f"{name}.md", "w") as f:
        f.write(to_markdown(df.round(floatfmt)))
    return df

def to_markdown(df):
    """Simple markdown table (avoids needing the optional 'tabulate' package)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"

def get_plt():
    """Return matplotlib.pyplot if installed, else None (figures are then skipped)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        print("matplotlib not installed -> skipping figures (tables are still written)")
        return None
