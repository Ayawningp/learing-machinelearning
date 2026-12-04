# Plan

*Last updated 2026-12-03.*

## Where we are

| | OOF AUC (shared folds) |
|---|---|
| First baseline (LightGBM, raw features, defaults) | 0.83485 |
| Best single models: `glm_boost_xgb` / `gen_tf_e20` | 0.83695 / 0.83694 |
| Submitted stack (12 members, `submissions/stack_12m.csv`) | 0.83712 (nested CV), **0.83851 public LB** |
| Submitted stack (14 members incl. `gen_tf_*`, `submissions/stack_14m.csv`) | 0.83732 (nested CV), **0.83854 public LB** |
| **Current stack** (18 members, + `glm_step`, `step_boost`, `step_boost_xgb`, `cb_tok`; z-logit, `C=1.0`) | **0.83736** (nested CV), not submitted |
| **Same stack + refit test predictions** (`submissions/stack_refit.csv`) | 0.83736 (test-only change), **0.83862 public LB** |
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
4. ~~CatBoost on value tokens (`cb_tok`)~~ Done 2026-12-03 (`CatBoost_Tokens.ipynb`, 3.6 h; 33-60 min per fold
   depending on CPU sharing): **0.83640**, +0.0009 over raw CatBoost on every fold. But the stack only moves 0.83735 →
   0.83736, with mixed signs across folds. megayak gave it weight 0.36; ours is 0.23 and dropping it costs 0.00001.
5. ~~Staircase GLM (`glm_step`) and trees started from it (`step_boost`, `step_boost_xgb`)~~ Done 2026-12-03
   (`GLM_Staircase.ipynb`, 73 min while sharing the CPU with `cb_tok`): 0.83621 / 0.83659 / 0.83666, matching
   megayak. Stack 0.83732 → 0.83735 nested CV, +0.00001 to +0.00006 on all 5 folds. Too small to see on the public
   board (noise ≈ ±0.0001), so not worth a submission on its own.

**The stack has plateaued.** Steps 4 and 5 added four members worth +0.00004 together (positive on all 5 folds).
New members now overlap almost fully with what the stack has, so step 6 (refitting for test predictions; megayak
measured about +0.0004 on the public board) is the most promising next step.
6. ~~Refit every member on all training rows~~ Done 2026-12-04 (`Refit.ipynb`, 3 h, of which `cb_tok` took 2 h 40 min).
   16 of 18 members refitted (`submissions/<member>_refit.csv`); `gen_tf_*` keep their fold average. Every refit's test
   predictions correlate 0.993-1.000 with its fold average (lowest: raw `xgb`, 46 trees at learning rate 0.3), and mean
   logits move by at most 0.02. `Stack.ipynb` applies the same weights to them and rank-averages with the fold-average
   stack: **`submissions/stack_refit.csv`**, rank corr 0.9999 with `stack.csv`. **Public LB 0.83862**, +0.00008 over the
   14-member stack (0.83854). That's well short of megayak's +0.0004 but inside public-board noise (±0.0001), and it
   mixes two changes: four new members (+0.00004 CV) and the refit.
   - If `cb_tok` is ever refitted again, give CatBoost an explicit `thread_count=12` and progress output: the refit
     ran on only ~6-9 cores (probably limited by `torch.set_num_threads` earlier in the notebook) and 2.5x slower than
     expected.
7. **The original 5,000-row dataset** (uditjain13, *Employee Attrition and HR Analytics 2026*). Needs the Kaggle
   API (step 2) to download. **Now in `data/employee_attrition_hr_2026.csv`** (5,000 rows, same 27 features plus
   `employee_id`, 17.9% attrition, no missing values or duplicates). Ideas: a logistic regression trained only on the original rows as an
   extra member (scores 0.816 on our train, per the day-one reading post); appending original rows with a source flag.
8. **Small clean-ups**
   - `glm_cnt`'s solver hits nearly collinear inputs, falls back to lbfgs and stops at its iteration cap. The score
     matches megayak's exactly, so it's harmless, but raising `max_iter` would silence the warning.
   - Recheck dropping the 5 zero-importance features (see CLOSED_IDEAS.md) on the tuned / GLM-boosted models.

## Ideas from Chris Deotte's playground solutions

From github.com/cdeotte/kaggle-playground-solutions (2026-12-04; README and the s6e3, s6e9, s6e10 folders). He
stacks with an L2 logistic regression on logits, like ours, and his stacks beat their best single model by
+0.0004 to +0.0007. Ranked by fit with what we have:

1. **Use the original dataset as features** (s6e3, whose synthetic data also came from a small original): snap each
   value to its nearest original value (+ the difference), attrition priors from the original, distances to the
   nearest original rows, and appending original rows to the training folds. This is step 7 above.
2. **RealMLP / TabM** (`pytabkit`): a different net family from our token MLP. s6e3 0.91829 (his 4th-best kind of
   model), s6e10 RealMLP with 8 seeds. Probably feasible on CPU; time it on one fold first.
3. **kNN features:** XGBoost on kNN to the original rows (k=1) + nested kNN within train (k=80). Different
   information from per-value encodings. s6e3 0.91572.
4. **Logistic regression on many pair encodings, expanded to z, z², z³** (s6e3, 171 pairs, 0.91601). Cheap. Ours
   use 10 pairs: try all 351.
5. **GPT-2 target-first classifier:** the strongest single model in s6e9 and s6e10. Same idea as `gen_tf` (which
   already earns the biggest stack weight), but needs a GPU: Kaggle notebook only.
6. **TabPFN fitted on the 5,000 original rows**, its prediction fed to XGBoost (s6e3, 0.91651). Reopens the TabPFN
   entry in CLOSED_IDEAS: with the original as its context it no longer needs 700k rows. Still GPU-only for scoring
   1M rows.
7. **Stack details:** rank-calibrate each member's OOF onto a shared grid fold by fold before the logistic stack,
   and average 10 fits for test. Small, cheap to try.

Lower priority: many-seed bagging of the best booster (s6e9 combo_xgb, 32 seeds: stronger, but no more diverse);
LightGBM DART / GOSS variants; distilling a booster into an MLP.

After adding any member: save `oof/<name>.csv` and `submissions/<name>.csv` on the shared folds, add the name to
`MEMBERS` in `Stack.ipynb`, rerun it (about 2.5 minutes).

## Leaderboard log

| date | file | nested CV | public LB | notes |
|---|---|---|---|---|
| 2026-12-03 | `submissions/stack_12m.csv` (12-member z-logit stack, `C=0.1`) | 0.83712 | 0.83851 | first submission; LB - CV = +0.00139 (megayak: +0.00150) |
| 2026-12-03 | `submissions/stack.csv` (14 members, + `gen_tf_e10` / `gen_tf_e20`) | 0.83732 | 0.83854 | +0.00003 on LB vs +0.0002 in CV. Resampling 60k-row public-sized subsets of OOF: expected gain +0.00019 ± 0.00009, so +0.00003 is a ~6% tail draw. Not leakage: on OOF rows never used for gen_tf's epoch selection the gain is +0.00021 |
| 2026-12-04 | `submissions/stack_refit.csv` (18 members + refit test predictions, rank-averaged with the fold-average stack) | 0.83736 | **0.83862** | +0.00008 over the 14-member stack; LB - CV = +0.00126. Combines 4 new members and the refit, so the two effects can't be separated without also submitting `stack.csv`. megayak: 0.83866 |
