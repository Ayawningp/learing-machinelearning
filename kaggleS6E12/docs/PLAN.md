# Plan

*Last updated 2026-12-27.*

## Where we are

| | OOF AUC (shared folds) |
|---|---|
| First baseline (LightGBM, raw features, defaults) | 0.83485 |
| Best single models: `glm_boost_xgb` / `gen_tf_e20` | 0.83695 / 0.83694 |
| Submitted stack (12 members, `submissions/stack_12m.csv`) | 0.83712 (nested CV), **0.83851 public LB** |
| Submitted stack (14 members incl. `gen_tf_*`, `submissions/stack_14m.csv`) | 0.83732 (nested CV), **0.83854 public LB** |
| 18-member stack (+ `glm_step`, `step_boost`, `step_boost_xgb`, `cb_tok`; z-logit, `C=1.0`) | **0.83736** (nested CV), not submitted |
| Same stack + refit test predictions (`submissions/stack_refit_18m.csv`) | 0.83736 (test-only change), **0.83862 public LB** |
| 19 members (+ `glm_pairs`; refit, `submissions/stack_refit.csv`) | **0.83738** (nested CV), **0.83867 public LB** |
| **Current stack:** 8 members chosen by nested selection from our 19 + 120 public members (`submissions/stack_sel8.csv`) | **0.83753** (nested, selection included), **0.83880 public LB** |
| **Same + `glm_boost_xgb` refit, rank-averaged** (`submissions/stack_sel8_refit.csv`) | test-only change (rank corr 0.99999), **0.83882 public LB** |
| Wide stack: all 341 pool members, `C` chosen inside the folds (`submissions/stack_wide.csv`) | 0.83770 (nested), **0.83886 public LB** |
| Same + 104 newer public members, 445 in all (`submissions/stack_wide_v2.csv`) | **0.83776** (nested), **0.83889 public LB** |
| The 8 members + vedant26s' GPT-2 (`submissions/stack_sel9_refit.csv`) | 0.83771 (about 0.83763 once the selection of the 8 is counted), **0.83893 public LB** |
| **Best CV:** the 445 + our two GPT-2s (`submissions/stack_wide_v5.csv`) | **0.83780** (nested), **0.83893 public LB** |
| **Best public score:** the 8 members + three GPT-2s (`submissions/stack_sel11_refit.csv`) | 0.83775 (slightly high: the 8 were chosen on all rows), **0.83895 public LB** |
| Reference: megayak's public stack, same folds | 0.83716 (public LB 0.83866) |

**Final submissions** (deadline 2026-12-31 23:59 UTC; *selected on Kaggle 2026-12-27*): `stack_wide_v5.csv` (best
CV) and `stack_sel11_refit.csv` (best public score; built differently, so a mild hedge: test rank corr 0.9997).

**Rebuild both:** `gen_gpt2.py repro order2 --fold 0 1 2 3 4 --test` (about 5 h per fold and order on a GPU), `gen_gpt2.py repro order2 --member`,
`pool_ours.py v5 gpt2_local gpt2_order2`, then `stack_wide.py --pool public_pool_v5.npz` and `stack_sel11.py`. The last one
first checks that it reproduces `stack_sel9_refit.csv`. Needs `data/public_pool_v2.npz` (next paragraph).

**Rebuild `stack_wide_v2`:** `pool_add.py --write` (needs `pyarrow`; writes `data/public_pool_v2.npz`), then
`stack_wide.py --pool public_pool_v2.npz --drop amanatar` (about 3 min on the GPU). Why amanatar is left out:
CLOSED_IDEAS.md. The venv has CUDA PyTorch since 2026-12-24 (RTX 5060 Laptop, 8 GB).

**Done 2026-12-24:** our own four-order transformer (`gen_multi.py`, 69 min on the local GPU). Our best single model
(0.83713), but it adds nothing to the 445-member stack, so it is not used. See CLOSED_IDEAS.md.
To test any new member of ours: `pool_ours.py v3 NAME...`, then `stack_wide.py --pool public_pool_v3.npz`.

**Done 2026-12-25:** SmolLM2-135M fine-tuned on fold 0 only (weak, no stack gain) and a search for signal the stack
misses (`feature_probe.py`: nothing usable). Both in CLOSED_IDEAS.md.

**Done 2026-12-25:** a custom transformer (`gen_custom.py`: numeric-aware inputs, a direct Yes/No loss, and both), fold 0
only. The Yes/No loss helps the model alone; no variant helps the stack (CLOSED_IDEAS.md).

**Done 2026-12-25:** all 351 pair effects fitted together (`pair_probe.py`): +1.1e-5, fails (CLOSED_IDEAS.md). The 9-member stack is public as a Kaggle notebook
(`kaggle_notebooks/stack9/`, kaggle.com/code/ashtonpeng/s6e12-9-model-stack).

**Done 2026-12-27:** our own GPT-2 (`gen_gpt2.py`), two column orders, all 5 folds each, split between the laptop and private
Kaggle notebooks. Together they pass the rule on both stacks (+4e-5): the first members of our own to do so on the 445. Why
the recipe works: DISCOVERIES.md, "GPT-2 reading a row as text". dimitriostsiakoulias' tokenization (`gen_r1b.py`) was tested on
fold 0 and fails (CLOSED_IDEAS.md).
**Done 2026-12-27:** both final submissions selected on Kaggle (by the user). SmolLM2 with the GPT-2 recipe (fold 0) and work mode x
tenure both fail (CLOSED_IDEAS.md). **No experiment is open.**

*The rest of this section is the state on 2026-12-07.*

**CV tracks the leaderboard.** The public score is +0.00139 above nested CV; megayak's gap is +0.00150. So the
remaining 0.00015 public-LB gap to megayak matches the 0.00004 CV gap plus noise, and CV can be trusted for decisions.

Every submission file lives in `submissions/<name>.csv`. **The 8-member stack is built by scripts, not `Stack.ipynb`:**
`public_pool.py` (our 19 members + public OOF banks; `public_convert.py` first turns csv/parquet/folder banks into its
layout), `stack_select.py` (nested forward selection), `stack_submit.py 8` (`stack_sel8.csv` and
`stack_sel8_refit.csv`, the one to submit), `stack_try.py NEW...` (test new members against the 8). `Stack.ipynb`
still builds the 19-member stack of our own members.
- The 8 were selected from a 139-member pool (2026-12-05). The pool now holds 341 members from 21 sources
  (2026-12-07); nothing added since beats the 8 (screened one by one), so the selection wasn't rerun (it would take
  about 12 h at this size).
- **Status 2026-12-07 (superseded: the wide stack does gain, see DISCOVERIES.md): the stack looks saturated.** Since the 8 were chosen, more than 270 public members and seven of
  our own attempts added at most +0.00001. Top public LB is 0.83897 (blends of public submissions); ours 0.83882.
The 14-member stack gained only +0.00003 on the public board against +0.0002 in CV; that is public-subset
noise, not a leak (see the leaderboard log). Keep trusting CV: the private board is the other ~80% of test.

## Next steps, in priority order

Since the members are already 0.99+ correlated, the stack now gains most from members that rank rows *differently*,
not from making existing members slightly stronger.

**Done (2026-12-06): fixed-order generative transformer** (`gen_fixed.py`), nothing kept. The nested selection kept
dimitriostsiakoulias' fixed-order causal transformers (`m018`/`m019`/`m021`) in every fold: they rank rows
differently from the random-order `gen_tf` (rank corr 0.992-0.994 with the stack). So we build our own.
- Script: jinusun's CC0 `gen_member.py` with the field order fixed per run (`ORDER=csv` / `rev` / `driver` /
  `random`), one exact scoring pass, last epoch kept (no epoch selection on held-out rows), our folds (rebuilt with
  `StratifiedKFold(5, shuffle=True, random_state=42)` on Kaggle, checked identical to `data/folds.csv`).
- **CPU is out:** about 7.5 s per step, 68 min per epoch on this machine, so 57+ h for one 10-epoch run.
- **Running on Kaggle GPU** (private script kernels on ashtonpeng's account, GPU on, internet off, competition data
  attached; committed runs, so they continue offline, 12 h limit per run):
  - Done: `gen_rev_d192l4_e10_s0` (OOF 0.83595) and `gen_csv_d192l4_e10_s0` (0.83503), 61 min each on the GPU
    (about 70 s per epoch). **Neither helps the 8-member stack** (+0.00000 each; replacing the public r1b members
    costs 0.00004-0.00012). See DISCOVERIES.md.
  - Rare public families and TabPFN tested 2026-12-06: nothing beyond the 8 helps (CLOSED_IDEAS.md).
  - 11 more public OOF banks (2026-12-04 to 12-07, 188 new members) tested 2026-12-07: nothing helps
    (CLOSED_IDEAS.md). **Still open:** fatihcihantaskin's any-order generative transformer (notebook output
    `aoarm_*.npy`): its listed output files are about 0.9 KB each and `kaggle kernels output` returns nothing (tried
    twice), so it can't be tested unless the author publishes the predictions properly.
  - Done 2026-12-06: `gen_rev_d256l6_e10_s0` (D=256, 6 layers, 8 heads; 2 h on the GPU after 8+ h queued): 0.83496,
    +0.00001 on the stack, can't replace `m019`. **Closed:** size isn't the difference either.
  - Dropped: `ORDER=driver` (a third order of the same model; the other two added nothing).
  - `stack_try.py NEW...` tests new members against the 8-member stack (add / replace `m019` / replace all r1b).
- **When done:** `kaggle kernels output ashtonpeng/s6e12-gen-fixed-<order> -p <dir>`, copy the fold `.npz` files
  into `data/gen_fixed/`, run `python gen_fixed.py` with the same `ORDER` locally (all folds cached → writes
  `oof/` and `submissions/`). Then add `gen_<order>_*` to `OURS` in `public_pool.py`, rebuild the pool, and test it
  on top of the 8-member stack (keep only if it helps; it may replace a dimitriostsiakoulias member).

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
7. ~~The original 5,000-row dataset~~ Done 2026-12-04, **nothing helps**: see CLOSED_IDEAS.md ("The original
   dataset"). The file stays in `data/employee_attrition_hr_2026.csv`.
8. **Small clean-ups**
   - `glm_cnt`'s solver hits nearly collinear inputs, falls back to lbfgs and stops at its iteration cap. The score
     matches megayak's exactly, so it's harmless, but raising `max_iter` would silence the warning.
   - ~~Recheck dropping the 5 zero-importance features on the GLM-boosted model~~ Done 2026-12-27 (`weak_ablation.py`): no gain
     (CLOSED_IDEAS.md).

## Ideas from Chris Deotte's playground solutions

From github.com/cdeotte/kaggle-playground-solutions (2026-12-04; README and the s6e3, s6e9, s6e10 folders). He
stacks with an L2 logistic regression on logits, like ours, and his stacks beat their best single model by
+0.0004 to +0.0007. Ranked by fit with what we have:

1. ~~Use the original dataset as features~~ (s6e3: snap values, original priors, kNN to the original, appended
   rows). Tested in step 7: none of it helps here (CLOSED_IDEAS.md).
2. ~~RealMLP / TabM~~ (`pytabkit`). RealMLP tested 2026-12-04 (`RealMLP.ipynb`, 64 min): 0.83105 on raw columns,
   0.83508 with value keys; neither helps the stack (-0.00001 / -0.00002). See CLOSED_IDEAS.md.
3. ~~kNN features~~ (s6e3 0.91572). kNN to the original closed in step 7; kNN within train tested 2026-12-05
   (`knn_explore.py`): best space 0.8290 alone, adds nothing on top of `glm_boost_xgb` on fold 0. See CLOSED_IDEAS.md.
4. ~~Logistic regression on all 351 pair encodings~~ Tested 2026-12-04 (`GLM_Pairs.ipynb`): `glm_pairs` 0.83612,
   a strong GLM; stack +0.00001 CV, public LB 0.83862 → **0.83867**. z² and z³ didn't help with pairs. See
   DISCOVERIES.md.
   - ~~`pairs_boost_lgb` / `pairs_boost_xgb`~~ Tested 2026-12-05 (`Pairs_Boost.ipynb`): trees started from
     `glm_pairs`' logit. OOF 0.83664 / 0.83663, below `glm_boost_*` (0.83691 / 0.83695); rank corr 0.997 with
     `glm_boost_lgb`. Stack -0.00002 / -0.00001. Closed, see CLOSED_IDEAS.md.
5. ~~GPT-2 target-first classifier~~ Done 2026-12-27 (`gen_gpt2.py`), helps: see DISCOVERIES.md. The strongest single model in s6e9 and s6e10. Same idea as `gen_tf` (which
   already earns the biggest stack weight), but needs a GPU: Kaggle notebook only. The fixed-order transformer
   (above) comes first.
6. **TabPFN fitted on the 5,000 original rows**, its prediction fed to XGBoost (s6e3, 0.91651). Unlikely now: in
   step 7, every model fitted on the original rows (logistic regression 0.816, kNN 0.807) added nothing to the stack.
   GPU-only anyway.
7. **Stack details:** rank-calibrate each member's OOF onto a shared grid fold by fold before the logistic stack,
   and average 10 fits for test. Small, cheap to try.

Lower priority: many-seed bagging of the best booster (s6e9 combo_xgb, 32 seeds: stronger, but no more diverse);
LightGBM DART / GOSS variants; distilling a booster into an MLP.

After adding any member: save `oof/<name>.csv` and `submissions/<name>.csv` on the shared folds, add the name to
`OURS` in `public_pool.py`, rebuild the pool, and test it on top of the current 8 (see DISCOVERIES.md, "Public OOF
banks"). Rerun the full nested selection (`stack_select.py`, 4 h 40 min) only if the member set may change a lot.

## Leaderboard log

| date | file | nested CV | public LB | notes |
|---|---|---|---|---|
| 2026-12-03 | `submissions/stack_12m.csv` (12-member z-logit stack, `C=0.1`) | 0.83712 | 0.83851 | first submission; LB - CV = +0.00139 (megayak: +0.00150) |
| 2026-12-03 | `submissions/stack.csv` (14 members, + `gen_tf_e10` / `gen_tf_e20`) | 0.83732 | 0.83854 | +0.00003 on LB vs +0.0002 in CV. Resampling 60k-row public-sized subsets of OOF: expected gain +0.00019 ± 0.00009, so +0.00003 is a ~6% tail draw. Not leakage: on OOF rows never used for gen_tf's epoch selection the gain is +0.00021 |
| 2026-12-04 | `submissions/stack_refit.csv` (18 members + refit test predictions, rank-averaged with the fold-average stack) | 0.83736 | **0.83862** | +0.00008 over the 14-member stack; LB - CV = +0.00126. Combines 4 new members and the refit, so the two effects can't be separated without also submitting `stack.csv`. megayak: 0.83866 |
| 2026-12-04 | `submissions/stack_refit.csv` (19 members, + `glm_pairs`; refit) | 0.83738 | **0.83867** | +0.00005 over the 18-member refit stack (inside public noise); passes megayak's 0.83866 |
| 2026-12-05 | `submissions/stack_sel8.csv` (8 members by nested selection from ours + public OOF banks, `C=0.1`) | 0.83753 | **0.83880** | +0.00013 over the 19-member refit stack; LB - CV = +0.00127 |
| 2026-12-05 | `submissions/stack_sel8_refit.csv` (same + `glm_boost_xgb` refit, rank-averaged) | 0.83753 | **0.83882** | +0.00002, inside public noise (rank corr 0.99999 with `stack_sel8.csv`) |
| 2026-12-24 | `submissions/stack_wide.csv` (341 members, nested `C`) | 0.83770 | **0.83886** | LB - CV = +0.00116 |
| 2026-12-24 | `submissions/stack_wide_v2.csv` (445 members, without amanatar) | 0.83776 | **0.83889** | LB - CV = +0.00113; +0.00003 over `stack_wide` is inside public noise, CV is the reason to prefer it |
| 2026-12-24 | `submissions/stack_wide_v2_with_amanatar.csv` (475 members) | 0.83792 | 0.83881 | LB - CV = +0.00089. Submitted as a test: a real CV gain should have scored about 0.8391. Do not use |
| 2026-12-25 | `submissions/stack_sel9_refit.csv` (the 8 + vedant26s' GPT-2, `C=0.1`, refit) | 0.83771 | **0.83893** | LB - CV = +0.00122. +0.00011 over `stack_sel8_refit`, matching the CV gain (+0.00010); its lead over `stack_wide_v2` is inside public noise |
| 2026-12-27 | `submissions/stack_wide_v5.csv` (447 members: the 445 + our two GPT-2s) | **0.83780** | 0.83893 | LB - CV = +0.00113, the same gap as `stack_wide_v2`; +0.00004 on both CV and LB |
| 2026-12-27 | `submissions/stack_sel11_refit.csv` (the 8 + three GPT-2s, `C=0.1`, refit) | 0.83775 | **0.83895** | LB - CV = +0.00120. +0.00002 over `stack_sel9_refit` (CV +0.00004); inside public noise |
