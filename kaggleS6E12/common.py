"""Shared helpers for S6E12 models: load data, attach the fixed folds, save predictions.

Every model notebook uses these so results stay comparable:
- same features (raw, no feature engineering)
- same 5 folds (data/folds.csv, made by make_folds.py)
- same output format: oof/<name>.csv (OOF predictions on train) and
  submissions/<name>.csv (test predictions in Kaggle's format)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OOF_DIR = ROOT / "oof"
SUB_DIR = ROOT / "submissions"

TARGET = "attrition"
N_FOLDS = 5


def load_data():
    """Return train (with a 'fold' column), test, target y (0/1), and feature lists."""
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    folds = pd.read_csv(DATA / "folds.csv")

    train = train.merge(folds, on="id", how="left", validate="one_to_one")
    assert train["fold"].notna().all(), "every train row needs a fold; rerun make_folds.py"

    y = (train[TARGET] == "Yes").astype(int).to_numpy()

    for df in (train, test):
        df["uses_ai_tools_at_work"] = df["uses_ai_tools_at_work"].astype(int)

    features = [c for c in test.columns if c != "id"]
    cat_features = [c for c in features if not pd.api.types.is_numeric_dtype(train[c])]
    return train, test, y, features, cat_features


def to_category(train, test, cat_features):
    """Convert categorical columns to pandas 'category' with identical levels in train and test."""
    train, test = train.copy(), test.copy()
    for c in cat_features:
        levels = sorted(set(train[c]) | set(test[c]))
        train[c] = pd.Categorical(train[c], categories=levels)
        test[c] = pd.Categorical(test[c], categories=levels)
    return train, test


def report(name, y, oof, fold, fold_aucs):
    """Print the mean fold AUC and the overall OOF AUC."""
    overall = roc_auc_score(y, oof)
    print(f"\n{name}: mean fold AUC {np.mean(fold_aucs):.5f} +/- {np.std(fold_aucs):.5f}   overall OOF AUC {overall:.5f}")
    return overall


def save_predictions(name, train, test, oof, test_pred):
    """Save OOF predictions (for blending later) and a Kaggle submission file."""
    OOF_DIR.mkdir(exist_ok=True)
    SUB_DIR.mkdir(exist_ok=True)
    pd.DataFrame({"id": train["id"], TARGET: oof}).to_csv(OOF_DIR / f"{name}.csv", index=False)
    pd.DataFrame({"id": test["id"], TARGET: test_pred}).to_csv(SUB_DIR / f"{name}.csv", index=False)
    print(f"Saved oof/{name}.csv and submissions/{name}.csv")
