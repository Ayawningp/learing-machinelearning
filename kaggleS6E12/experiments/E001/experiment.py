"""E001 baseline: default LightGBM on the raw columns.

Same model as Baseline_LGBM.ipynb (defaults, metric auc, early stopping after 100 rounds), except that the tree
count is chosen on a 10% stratified holdout of the training folds, never on the scoring fold.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def prepare(X, categories):
    """Bool to int; text columns to pandas categories fixed at fit time (unseen values become missing)."""
    X = X.copy()
    for col in X.columns:
        if X[col].dtype == bool:
            X[col] = X[col].astype(int)
    for col, cats in categories.items():
        X[col] = pd.Categorical(X[col], categories=cats)
    return X


def fit(X, y, seed):
    text_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c]) and X[c].dtype != bool]
    categories = {c: sorted(X[c].dropna().unique()) for c in text_cols}
    X = prepare(X, categories)
    target = (y == "Yes").astype(int).to_numpy()

    X_tr, X_es, y_tr, y_es = train_test_split(X, target, test_size=0.1, stratify=target, random_state=seed)
    model = lgb.LGBMClassifier(n_estimators=10_000, metric="auc", random_state=seed, verbose=-1)
    model.fit(X_tr, y_tr, eval_set=[(X_es, y_es)], callbacks=[lgb.early_stopping(100, verbose=False)])
    print(f"    trees: {model.best_iteration_}")
    return {"model": model, "categories": categories}


def predict(model, X):
    p = model["model"].predict_proba(prepare(X, model["categories"]))[:, 1]
    return np.asarray(p, dtype=float)
