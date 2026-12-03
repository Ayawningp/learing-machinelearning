# Plan

*Last updated 2026-12-03.*

## Where we are

| | OOF AUC (shared folds) |
|---|---|
| First baseline (LightGBM, raw features, defaults) | 0.83485 |
| Best single model: `glm_boost_xgb` | 0.83695 |
| **Current stack** (logistic regression on 12 members' logits, `C=0.1`) | **0.83712** (nested CV), **0.83851 public LB** |
| Reference: megayak's public stack, same folds | 0.83716 (public LB 0.83866) |

**CV tracks the leaderboard.** The public score is +0.00139 above nested CV; megayak's gap is +0.00150. So the
remaining 0.00015 public-LB gap to megayak matches the 0.00004 CV gap plus noise, and CV can be trusted for decisions.

Every submission file lives in `submissions/<name>.csv`; the stack is `submissions/stack.csv`.

## Next steps, in priority order

Since the members are already 0.99+ correlated, the stack now gains most from members that rank rows *differently*,
not from making existing members slightly stronger.

1. ~~Submit the stack and record the score~~ Done: 0.83851 (see the leaderboard log).
2. **CatBoost on value tokens (`cb_tok`).** Every key from `features.py` as a categorical feature next to the 20
   numbers; CatBoost's ordered target statistics and its own category pairs (`max_ctr_complexity=2`). megayak's
   settings: depth 6, learning rate 0.08, `l2_leaf_reg` 10, early stopping 300. It was the most heavily weighted
   member in megayak's stack (0.36), and our raw CatBoost baseline already earns weight 0.22 despite scoring only
   0.8355. **Cost: about 4 hours on CPU, run it overnight.**
3. **Staircase GLM (`glm_step`) and trees started from it (`step_boost`, `step_boost_xgb`).** A sparse logistic
   regression with one coefficient per value of every key (about 11k one-hot columns) plus 20 quantile bins per
   number, L2 `C=0.003`. megayak: 0.83621 alone, boosters about 0.8366. The boosters need the GLM's logit on its own
   training rows *cross-fitted* (inner 5-fold), or the trees learn little. Cost: about 30-45 minutes.
4. **Refit every member on all training rows** for its test predictions (encodings from all rows, 1.25x the folds'
   mean number of trees), and blend the refit with the fold average by rank. megayak measured about +0.0004 on the
   public board. Changes test predictions only, so CV won't show it.
5. **The original 5,000-row dataset** (uditjain13, *Employee Attrition and HR Analytics 2026*). Needs a Kaggle API
   token (`~/.kaggle/access_token`) to download. Ideas: a logistic regression trained only on the original rows as an
   extra member (scores 0.816 on our train, per the day-one reading post); appending original rows with a source flag.
6. **Small clean-ups**
   - `glm_cnt`'s solver hits nearly collinear inputs, falls back to lbfgs and stops at its iteration cap. The score
     matches megayak's exactly, so it's harmless, but raising `max_iter` would silence the warning.
   - Recheck dropping the 5 zero-importance features (see CLOSED_IDEAS.md) on the tuned / GLM-boosted models.

After adding any member: save `oof/<name>.csv` and `submissions/<name>.csv` on the shared folds, add the name to
`MEMBERS` in `Stack.ipynb`, rerun it (about 2.5 minutes).

## Leaderboard log

| date | file | nested CV | public LB | notes |
|---|---|---|---|---|
| 2026-12-03 | `submissions/stack.csv` (12-member z-logit stack, `C=0.1`) | 0.83712 | **0.83851** | first submission; LB - CV = +0.00139 (megayak: +0.00150) |
