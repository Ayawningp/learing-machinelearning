# Plan

*Last updated 2026-12-03.*

## Where we are

| | OOF AUC (shared folds) |
|---|---|
| First baseline (LightGBM, raw features, defaults) | 0.83485 |
| Best single models: `glm_boost_xgb` / `gen_tf_e20` | 0.83695 / 0.83694 |
| Submitted stack (12 members, `submissions/stack_12m.csv`) | 0.83712 (nested CV), **0.83851 public LB** |
| **Current stack** (14 members incl. `gen_tf_e10`, `gen_tf_e20`; z-logit, `C=0.1`) | **0.83732** (nested CV), **0.83854 public LB** |
| Reference: megayak's public stack, same folds | 0.83716 (public LB 0.83866) |

**CV tracks the leaderboard.** The public score is +0.00139 above nested CV; megayak's gap is +0.00150. So the
remaining 0.00015 public-LB gap to megayak matches the 0.00004 CV gap plus noise, and CV can be trusted for decisions.

Every submission file lives in `submissions/<name>.csv`; the stack is `submissions/stack.csv`.
The 14-member stack gained only +0.00003 on the public board against +0.0002 in CV; that is public-subset
noise, not a leak (see the leaderboard log). Keep trusting CV: the private board is the other ~80% of test.

## Next steps, in priority order

Since the members are already 0.99+ correlated, the stack now gains most from members that rank rows *differently*,
not from making existing members slightly stronger.

1. ~~Submit the stack and record the score~~ Done: 0.83851 (see the leaderboard log).
2. ~~Set up the Kaggle API~~ Done 2026-12-03: logged in (`~/.kaggle/credentials.json`), `kaggle` 2.2.5 in `venv`
   (`venv/Scripts/kaggle.exe`). Verified by listing the competition's files.
3. ~~Generative transformer members (`gen_tf_e10`, `gen_tf_e20`)~~ Done 2026-12-03: stack 0.83712 → **0.83732**
   nested CV, +0.0002 on all 5 folds; public LB 0.83854 (+0.00003). Details in DISCOVERIES.md.
   - More seeds can be trained on a Kaggle GPU with the author's scripts (`data/gen_tf/gen_member_*.py`, about
     3 h per 20-epoch seed on a T4); the author's later uploads can just be re-downloaded.
4. **CatBoost on value tokens (`cb_tok`).** Every key from `features.py` as a categorical feature next to the 20
   numbers; CatBoost's ordered target statistics and its own category pairs (`max_ctr_complexity=2`). megayak's
   settings: depth 6, learning rate 0.08, `l2_leaf_reg` 10, early stopping 300. It was the most heavily weighted
   member in megayak's stack (0.36), and our raw CatBoost baseline already earns weight 0.22 despite scoring only
   0.8355. **Cost: about 4 hours on CPU, run it overnight.**
5. **Staircase GLM (`glm_step`) and trees started from it (`step_boost`, `step_boost_xgb`).** A sparse logistic
   regression with one coefficient per value of every key (about 11k one-hot columns) plus 20 quantile bins per
   number, L2 `C=0.003`. megayak: 0.83621 alone, boosters about 0.8366. The boosters need the GLM's logit on its own
   training rows *cross-fitted* (inner 5-fold), or the trees learn little. Cost: about 30-45 minutes.
6. **Refit every member on all training rows** for its test predictions (encodings from all rows, 1.25x the folds'
   mean number of trees), and blend the refit with the fold average by rank. megayak measured about +0.0004 on the
   public board. Changes test predictions only, so CV won't show it.
7. **The original 5,000-row dataset** (uditjain13, *Employee Attrition and HR Analytics 2026*). Needs the Kaggle
   API (step 2) to download. Ideas: a logistic regression trained only on the original rows as an
   extra member (scores 0.816 on our train, per the day-one reading post); appending original rows with a source flag.
8. **Small clean-ups**
   - `glm_cnt`'s solver hits nearly collinear inputs, falls back to lbfgs and stops at its iteration cap. The score
     matches megayak's exactly, so it's harmless, but raising `max_iter` would silence the warning.
   - Recheck dropping the 5 zero-importance features (see CLOSED_IDEAS.md) on the tuned / GLM-boosted models.

After adding any member: save `oof/<name>.csv` and `submissions/<name>.csv` on the shared folds, add the name to
`MEMBERS` in `Stack.ipynb`, rerun it (about 2.5 minutes).

## Leaderboard log

| date | file | nested CV | public LB | notes |
|---|---|---|---|---|
| 2026-12-03 | `submissions/stack_12m.csv` (12-member z-logit stack, `C=0.1`) | 0.83712 | 0.83851 | first submission; LB - CV = +0.00139 (megayak: +0.00150) |
| 2026-12-03 | `submissions/stack.csv` (14 members, + `gen_tf_e10` / `gen_tf_e20`) | 0.83732 | **0.83854** | +0.00003 on LB vs +0.0002 in CV. Resampling 60k-row public-sized subsets of OOF: expected gain +0.00019 ± 0.00009, so +0.00003 is a ~6% tail draw. Not leakage: on OOF rows never used for gen_tf's epoch selection the gain is +0.00021 |
