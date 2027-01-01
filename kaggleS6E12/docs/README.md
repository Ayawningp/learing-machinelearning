# S6E12 docs

Working notes for Kaggle Playground Series S6E12 (predict employee attrition, scored by ROC AUC).

| file | what's in it |
|---|---|
| [PLAN.md](PLAN.md) | where things stand and what to do next, in priority order |
| [DISCOVERIES.md](DISCOVERIES.md) | what we learned about the data and the models, with the numbers behind it |
| [CLOSED_IDEAS.md](CLOSED_IDEAS.md) | ideas that were tested and didn't help (or were ruled out), so they don't get retried by accident |
| [TAKEAWAYS.md](TAKEAWAYS.md) | what to try in the next competition: top solutions, a checklist of experiments, closed ideas worth another go |

## Ground rules for every experiment

- **Same 5 folds for everything:** `data/folds.csv` (`make_folds.py`, `StratifiedKFold(5, shuffle=True, random_state=42)`).
  These are identical to the folds in megayak's public notebook, so scores compare directly with theirs.
- **Judge a change by OOF AUC *and* how many of the 5 folds improved.** Fold-to-fold spread is about ±0.0005, so a
  gain of +0.0001 that improves 2 of 5 folds is noise; one that improves 5 of 5 is real.
- **Every model saves** `oof/<name>.csv` (OOF predictions) and `submissions/<name>.csv` (test predictions, ready to
  upload) through `common.save_predictions`, so it can join the stack. All submission files live in `submissions/`.

## Notebooks, in the order they were built

| notebook | purpose |
|---|---|
| `EDA.ipynb` | data quality, target balance, feature signal, train/test comparison |
| `Baseline_LGBM.ipynb`, `Baseline_XGB.ipynb`, `Baseline_CatBoost.ipynb` | default-settings baselines on raw features |
| `FeatureEngineering_LGBM.ipynb` | part 1: hand-made feature groups (none helped) and the "target is additive" diagnosis |
| `FeatureEngineering_TE.ipynb` | part 2: per-value target encoding (helped) |
| `Tuning_LGBM_TE.ipynb` | Optuna tuning of LightGBM on the target-encoded features |
| `GLM_Boosted_Trees.ipynb` | logistic regressions on the encodings, and trees started from their logits |
| `NN_Tokens.ipynb` | neural nets on value tokens |
| `Stack.ipynb` | nested-CV comparison of blends; writes `submissions/stack.csv` (public LB 0.83851) |

Shared code: `common.py` (data loading, scoring, saving), `features.py` (keys, target encoding, `TEFeatures`).
