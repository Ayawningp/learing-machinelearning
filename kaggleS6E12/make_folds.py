"""Create a fixed 5-fold stratified split for train.csv and save it to data/folds.csv.

Every model in this competition should use these folds, so out-of-fold (OOF)
scores are directly comparable and OOF predictions can be blended later.

Usage (from the kaggleS6E12 folder):
    python make_folds.py

Reusing the folds in a notebook:
    folds = pd.read_csv('data/folds.csv')
    train = train.merge(folds, on='id')           # adds a 'fold' column (0-4)
    for k in range(N_FOLDS):
        tr = train[train.fold != k]
        va = train[train.fold == k]
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

N_FOLDS = 5
SEED = 42
DATA = Path(__file__).parent / "data"

train = pd.read_csv(DATA / "train.csv", usecols=["id", "attrition"])
y = (train["attrition"] == "Yes").astype(int)

folds = pd.DataFrame({"id": train["id"], "fold": -1})
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
for k, (_, va_idx) in enumerate(skf.split(train, y)):
    folds.loc[va_idx, "fold"] = k

assert (folds.fold >= 0).all()
folds.to_csv(DATA / "folds.csv", index=False)

# Sanity check: every fold should have about the same size and attrition rate
check = pd.DataFrame({"fold": folds.fold, "y": y}).groupby("fold").y.agg(rows="size", attrition_rate="mean")
print(check.round(4).to_string())
print(f"\nSaved {DATA / 'folds.csv'}  ({N_FOLDS} folds, StratifiedKFold seed {SEED})")
