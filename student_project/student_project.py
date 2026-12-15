# student_project/student_project.py
"""
Student starter (broken by design) for CS4100/5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter

# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.

    Currently this function is left as a TODO for you to implement.
    """
    if path is None:
        repo_root = Path(__file__).resolve().parent.parent
        names = ["student-mat-mini.csv",
                 os.path.join("datasets", "student-mat-mini.csv"),
                 os.path.join("datasets", "student-mat.csv"),
                 "student-mat.csv"]
        for name in names:
            for root in [Path.cwd(), repo_root]:
                if (root / name).exists():
                    path = root / name
                    break
            if path is not None:
                break
    if path is None or not Path(path).exists():
        raise FileNotFoundError("could not find student-mat-mini.csv or student-mat.csv")

    df = pd.read_csv(path, sep=";")
    if df.shape[1] == 1:
        df = pd.read_csv(path, sep=",")
    df.columns = [c.strip().strip('"') for c in df.columns]
    return df


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    TODO: implement using load_data().
    """
    df = load_data()
    return {"mean_G3": float(df["G3"].mean()),
            "median_absences": float(df["absences"].median())}


def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.

    TODO: implement using load_data().
    """
    df = load_data()
    return df.corr(numeric_only=True)


def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    df = df.dropna(subset=["G3"]).copy()
    y = (df["G3"] < 10).astype(int)

    X = df.drop(columns=[c for c in ["G1", "G2", "G3", "at_risk"] if c in df.columns])
    num_cols = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    for c in num_cols:
        X[c] = X[c].astype(float).fillna(X[c].median())
    for c in cat_cols:
        X[c] = X[c].fillna(X[c].mode().iloc[0]).astype(str)

    X = pd.get_dummies(X, columns=cat_cols, dtype=float)

    X = X.astype(float).fillna(0.0)
    col_range = (X.max() - X.min()).replace(0, 1.0)
    X = (X - X.min()) / col_range

    X["at_risk"] = y.values
    return X.reset_index(drop=True)


# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)

    TODO: implement. The starter returns an unfitted pipeline / raises if sklearn is missing.
    """
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
        from sklearn.model_selection import train_test_split
    except Exception:
        raise NotImplementedError("sklearn not available in the environment; install dependencies.")

    leak_cols = ["G1", "G2", "G3", "at_risk"]

    if X_train is None or y_train is None:
        df = load_data().dropna(subset=["G3"])
        y = (df["G3"] < 10).astype(int)
        X = df.drop(columns=[c for c in leak_cols if c in df.columns])
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.25,
                                                  random_state=42, stratify=y)

    if not isinstance(X_train, pd.DataFrame):
        X_train = pd.DataFrame(np.asarray(X_train))
        X_train.columns = [f"f{i}" for i in range(X_train.shape[1])]

    X_train = X_train.drop(columns=[c for c in leak_cols if c in X_train.columns])
    y_train = np.asarray(y_train).astype(int)

    num_cols = X_train.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    cat_cols = [c for c in X_train.columns if c not in num_cols]

    preprocessor = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", MinMaxScaler())]), num_cols),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ], remainder="drop")

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", GradientBoostingClassifier(n_estimators=30, learning_rate=0.05,
                                                  max_depth=1, random_state=42)),
    ])

    classes, counts = np.unique(y_train, return_counts=True)
    class_w = {c: len(y_train) / (len(classes) * n) for c, n in zip(classes, counts)}
    weights = np.array([class_w[v] for v in y_train])

    model.fit(X_train, y_train, classifier__sample_weight=weights)
    return model


# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
def gini(counts):
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    return 1.0 - np.sum(p ** 2)


class DecisionTree:
    def __init__(self, max_depth=None):
        """
        Simple DecisionTree skeleton. Students may implement any reasonable tree
        representation (tuple/dict/class with 'predict' method).
        """
        self.max_depth = max_depth
        self.tree = None
        self.min_samples_leaf = 1
        self.max_features = None
        self.class_weight = None
        self.random_state = None

    def fit(self, X, y):
        """Student: implement recursive split building and store in self.tree"""
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        y = np.asarray(y).ravel()
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        k = len(self.classes_)
        if self.class_weight == "balanced":
            self.weights = len(y_idx) / (k * np.maximum(np.bincount(y_idx, minlength=k), 1))
        else:
            self.weights = np.ones(k)
        self.rng = np.random.default_rng(self.random_state)
        self.tree = self._build(X, y_idx, 0)
        return self

    def _class_counts(self, y_idx):
        return np.bincount(y_idx, minlength=len(self.classes_)) * self.weights

    def _make_leaf(self, y_idx):
        counts = self._class_counts(y_idx)
        return {"leaf": True,
                "label": self.classes_[np.argmax(counts)],
                "proba": counts / counts.sum()}

    def _best_split(self, X, y_idx):
        n, n_features = X.shape
        parent = self._class_counts(y_idx)
        parent_gini = gini(parent)
        best_gain, best_feat, best_thr = 0.0, None, None

        features = np.arange(n_features)
        if self.max_features == "sqrt":
            m = max(1, int(np.sqrt(n_features)))
            features = self.rng.choice(n_features, m, replace=False)

        for j in features:
            order = np.argsort(X[:, j])
            xs, ys = X[order, j], y_idx[order]
            left = np.zeros(len(self.classes_))
            right = parent.copy()
            for i in range(n - 1):
                left[ys[i]] += self.weights[ys[i]]
                right[ys[i]] -= self.weights[ys[i]]
                if xs[i] == xs[i + 1]:
                    continue
                n_left, n_right = i + 1, n - i - 1
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                gain = parent_gini - (n_left * gini(left) + n_right * gini(right)) / n
                if gain > best_gain + 1e-12:
                    best_gain, best_feat, best_thr = gain, j, (xs[i] + xs[i + 1]) / 2
        return best_feat, best_thr

    def _build(self, X, y_idx, depth):
        if (len(np.unique(y_idx)) == 1 or len(y_idx) < 2
                or (self.max_depth is not None and depth >= self.max_depth)):
            return self._make_leaf(y_idx)
        feat, thr = self._best_split(X, y_idx)
        if feat is None:
            return self._make_leaf(y_idx)
        mask = X[:, feat] <= thr
        return {"leaf": False, "feature": feat, "threshold": thr,
                "left": self._build(X[mask], y_idx[mask], depth + 1),
                "right": self._build(X[~mask], y_idx[~mask], depth + 1)}

    def _find_leaf(self, x):
        node = self.tree
        while not node["leaf"]:
            if x[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node

    def predict(self, X):
        """Student: implement prediction traversal using self.tree"""
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return np.array([self._find_leaf(x)["label"] for x in X])

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return np.array([self._find_leaf(x)["proba"] for x in X])


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        """Student: implement bagging + DecisionTree training"""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        n = len(X)
        m = n if self.sample_size is None else int(self.sample_size)
        self.classes_ = np.unique(y)
        rng = np.random.default_rng(self.random_state)

        self.trees = []
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=m)
            tree = DecisionTree(max_depth=self.max_depth)
            tree.max_features = "sqrt"
            tree.min_samples_leaf = 2
            tree.class_weight = "balanced"
            tree.random_state = int(rng.integers(0, 2**31 - 1))
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)
        return self

    def predict(self, X):
        """Student: implement majority-vote across self.trees"""
        X = np.asarray(X, dtype=float)
        all_preds = np.array([tree.predict(X) for tree in self.trees])
        preds = []
        for votes in all_preds.T:
            counts = Counter(votes)
            top = max(counts.values())
            preds.append(next(c for c in self.classes_ if counts.get(c, 0) == top))
        return np.array(preds)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        all_preds = np.array([tree.predict(X) for tree in self.trees])
        return np.column_stack([(all_preds == c).mean(axis=0) for c in self.classes_])