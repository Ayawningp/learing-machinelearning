# Closed ideas

Tested and didn't help, or ruled out without testing (marked). Each entry says why, so it isn't retried by accident.
"Reopen if" says what would change the verdict. Scores are OOF AUC on the shared folds.

## Feature engineering on raw features

All tested by adding the group to the raw features, on both the default LightGBM (31 leaves) and the 4-leaf model
(`FeatureEngineering_LGBM.ipynb`). The underlying reason they fail: the target is nearly additive (see
DISCOVERIES.md), so there are few interactions to capture, and trees already learn each single feature's shape.

| idea | default model | 4-leaf model |
|---|---|---|
| **Ratios / domain features**: burnout - engagement, burnout / engagement, a combined wellbeing score, overtime x burnout, promotion and tenure ratios, starting age, income per job level, salary hike x performance | -0.0005, 0/5 folds | -0.0002, 0/5 |
| **Income vs peers**: income / median income of the same role, level, role + level | -0.0001, 0/5 | -0.0000, 2/5 |
| **Count encoding of raw values** (alone, without target encoding) | -0.0001, 0/5 | -0.0001, 1/5 |
| **Numbers as categories** (each numeric column with <= 100 values, also as a category) | -0.0014, 0/5 | -0.0011, 0/5 |
| **Category combinations**: department x role, role x work mode, department x work mode | -0.0007, 0/5 | -0.0006, 0/5 |

Note: discussion post 763637 reports that a wellbeing composite and ratios helped. Our same-fold tests contradict
that, and that post's CV (0.83516) is below our plain 4-leaf model (0.83577).

Reopen if: a model that can't build interactions itself (a GLM) needs them. That's why the 10 column pairs *are*
used as joint target-encoded keys for the GLMs, but not for plain trees.

## Other feature ideas

- **Decimal digits as plain numeric columns:** +0.00003, 2/5 folds. Their signal only appears once target-encoded
  (kept that way in `TEFeatures`).
- **Logistic-regression score as an extra LightGBM feature:** -0.0001, 2/5 folds. Superseded by passing the GLM's
  logit as the trees' *starting score* (`init_score`), which works (+0.0015 over the GLM).
- **Dropping weak features** (4-leaf model, raw features):
  - the 5 flat categoricals (gender, marital status, education, department, AI-tool use): -0.00002, 1/5
  - the 5 zero-importance features (those 4 minus department, plus business travel days): +0.00004, 4/5
  - those 5 + department + stock options: +0.00003, 4/5

  Safe but not a real gain (inside fold noise). Reopen if: rechecked on the tuned or GLM-boosted models (listed in
  PLAN.md).
- **Rule / extreme-value flags** (*not tested*; from a discussion post whose stack scored 0.835 OOF), e.g.
  engagement = 1.2 or work-life balance = 1.2 → 100% attrition, burnout > 8 and engagement < 3 → 89%. Checked on our
  train: the 100% values cover only 5 and 1 rows; the burnout/engagement rule covers 188 rows. Per-value target
  encoding already gives each exact value its own smoothed rate, and shallow trees find two-threshold regions on
  their own. The post's "top performers with a low hike stay" (8.6% leave) is actually above the 5.6% rate for all
  rating-5 rows.
- **Work mode x tenure band** (from the remote-onboarding research in the day-one reading post). *Not tested by us*:
  the post's author checked it and found Remote has the lowest attrition in every tenure band, with the same gap at
  every tenure, and `work_mode` here is the current mode, not the onboarding mode.

## Models and settings

- **Default-size trees (31 leaves).** 0.83485 vs 0.83577 for 4 leaves; worse on all 5 folds. Shallow trees from
  here on.
- **XGBoost at its default learning rate 0.3.** Stops after 30-40 trees, 0.83337. Use 0.03-0.05.
- **More Optuna trials on the same LightGBM.** The last 7 trials brought no improvement; the top 10 trials sit within
  0.0002 of each other. Reopen if: the feature set changes.
- **Neural nets beyond 1 epoch as the main net.** 2 epochs scored 0.83557 vs 0.83629 for 1, worse on all 5 folds.
  The 2- and 3-epoch nets are still *kept as stack members* because they rank rows differently.
- **TabPFN** (*ruled out, not tested*). It reads training data through a context of roughly 10k-50k rows, but the
  key signal is each exact value's attrition rate learned from 700k rows, which a sample can't recover; and running it
  over ~1M rows on CPU would take many hours. Reopen if: a GPU is available *and* it's fed our target encodings as
  inputs, purely as a diversity member.

## Blending

- **Plain rank average of all members:** 0.83695, no better than the best single member; it gives weak baselines the
  same weight as the strong members. Use the logistic stack.
- **Logistic stack with very strong shrinkage (`C=0.001`):** 0.83705 vs 0.83712 at `C=0.1`.
