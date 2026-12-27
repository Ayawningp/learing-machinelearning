# Discoveries

What we learned, with the evidence. All scores are OOF ROC AUC on the shared 5 folds unless noted.

## The data

- **Clean and well-behaved.** 699,689 train rows, 299,867 test rows, 27 features (20 numeric, 7 categorical);
  no missing values, no duplicate rows. (`EDA.ipynb`)
- **Train and test come from the same distribution.** Adversarial validation (a model trying to tell train rows from
  test rows) scores **0.4999**, pure chance; per-feature KS statistics are all below 0.003. So local CV should track
  the leaderboard, and we trust CV over public-LB swings. (`EDA.ipynb`)
- **Confirmed on the leaderboard:** the stack scored 0.83851 public vs 0.83712 nested CV, a +0.00139 offset close to
  megayak's +0.00150. Expect public LB ≈ CV + 0.0014.
- **Target rate 17.79%**, the same in every fold. AUC only cares about ranking, so no resampling is needed.
- **Synthetic, generated from a 5,000-row original** (uditjain13, *Employee Attrition and HR Analytics 2026*; per
  megayak's notebook and the day-one reading post). The generator kept how the columns move together (within-class
  correlations match the original at r = 0.98-0.99) but gave **each exact value its own attrition rate**, more signal
  per value than the original's label rule supports.
- **Some structure is noisy.** 15 job roles appear in more than one department (e.g. Data Engineer in Sales).

## What drives attrition

- **Two features carry most of the model:** `burnout_score` and `engagement_score`. Permutation importance on the
  4-leaf model (AUC lost when the column is shuffled): burnout 0.058, engagement 0.043, manager support 0.012,
  then years since promotion, salary hike, perceived AI job risk and overtime at 0.006-0.007.
- **`work_mode` is the only categorical with a big effect:** Onsite 23.8%, Hybrid 17.1%, Remote 11.3% leave.
- **Correlated features look weaker inside the model than alone.** `work_life_balance_score` and `performance_rating`
  are strong on their own (single-feature AUC 0.68 and 0.62) but add little once burnout, engagement and overtime are
  in the model.
- **Seven features carry no signal:** department, stock option level, AI-tool use, education, gender, marital status,
  business travel days (permutation importance at most 0.00004).

## The target is almost additive (the key finding)

Each feature pushes attrition up or down on its own, with very little interaction:

| model | OOF AUC |
|---|---|
| logistic regression (linear) | 0.83105 |
| logistic regression (splines) | 0.83221 |
| LightGBM, 31 leaves (default) | 0.83485 |
| LightGBM, **2 leaves (stumps: no interactions possible)** | 0.83563 |
| LightGBM, **4 leaves** | **0.83577** |
| LightGBM, 8 leaves | 0.83544 |

Stumps beat the default model, and 4 leaves beats both on all 5 folds. Consequences:
- **Keep trees shallow** (3-4 leaves, XGBoost depth 3).
- **Hand-made interaction features don't help** (see CLOSED_IDEAS.md): there are few real interactions to capture.
- **A GLM gets most of the way there**, which is why starting trees from a GLM's logit works (below).

(`FeatureEngineering_LGBM.ipynb`)

## Per-value target encoding works

Because the generator gave each exact value its own rate, encoding each value by its out-of-fold attrition rate
helps where every other feature idea failed. Keys (`features.py`): the exact value of all 27 columns, the decimal
digit and integer part of the 11 one-decimal columns, and income cut into 3-digit chunks from the left plus hundreds
and thousands (53 keys). Training rows are encoded with an inner 5-fold split so no row sees its own label;
smoothing weight 20.

| 4-leaf LightGBM | OOF AUC | change | folds improved |
|---|---|---|---|
| raw features | 0.83577 | | |
| + decimal digits as plain numbers | 0.83580 | +0.00003 | 2/5 |
| + per-value TE | 0.83611 | +0.00034 | **5/5** |
| + TE + value counts | 0.83618 | +0.00042 | 5/5 |
| **+ digits + TE + counts** (144 columns) | **0.83622** | **+0.00045** | **5/5** |

- The **decimal digit only helps once it's target-encoded**: its *rate* matters, not its size. (burnout's decimal
  digit alone scores about 0.54 AUC, per megayak.)
- **Value counts** (how many rows share the value) add a little: a tree can trust a common value's encoding more.

(`FeatureEngineering_TE.ipynb`)

## Tuning

Optuna on fold 0 at learning rate 0.1, then all 5 folds at 0.03. 37 trials; 4 pruned; the search stopped itself
after 7 trials without a new best.

- **Best settings:** 3 leaves, `min_child_samples` 542, `colsample_bytree` 0.28, `subsample` 0.82, `reg_lambda` 1.7,
  `reg_alpha` 0.21, `max_bin` 127. The top 10 trials all share this shape: **3 leaves, ~30% of columns per tree,
  hundreds of rows per leaf.**
- Result: **0.83651** (untuned on the same features: 0.83622). Lowering the learning rate from 0.1 to 0.03 added
  only +0.00004 on fold 0.
- The pruner was set lenient on purpose (bottom 25%, 500-tree warm-up): the best trials are heavily regularized and
  learn slowly, so they look weak early.

(`Tuning_LGBM_TE.ipynb`, study saved in `optuna_lgbm_te.db`)

## GLM-boosted trees: the best single models

A logistic regression on the encodings (plus 10 column-pair keys, `features.JOINT_PAIRS`) gets the additive part
right; trees then **start from its logit** (`init_score` / `base_margin`) and fit only what it misses.

| member | OOF AUC | megayak's |
|---|---|---|
| `glm_te` (logistic regression) | 0.83546 | 0.83546 |
| `glm_cnt` (+ log value counts) | 0.83583 | 0.83583 |
| `glm_boost_lgb` | 0.83691 | 0.83690 |
| **`glm_boost_xgb`** | **0.83695** | 0.83694 |
| `glm_boost_raw` (raw view + counts, from `glm_cnt`) | 0.83680 | 0.83680 |

- Each booster adds about **+0.0015 on top of its GLM**, and the best is +0.00044 over the tuned LightGBM.
- **Reproduces megayak's numbers to within 0.00001**, which validates our encodings, pair keys, folds and starting
  scores end to end.

(`GLM_Boosted_Trees.ipynb`)

## Neural nets on value tokens

Every key becomes a token with a learned 16-number embedding; a residual MLP (256 wide, 2 blocks) reads the tokens
plus the standardized numbers. 3 seeds per fold, averaged.

| member | epochs | OOF AUC | megayak's closest |
|---|---|---|---|
| **`nn_tok_e1`** | **1** | **0.83629** | 0.83529 |
| `nn_tok` | 2 | 0.83557 | 0.83502 |
| `nn_tok_lite` (no exact-value token for columns with > 200 values) | 3 | 0.83555 | 0.83529 |

- **One epoch is best**, better than 2 epochs on all 5 folds: the net starts memorizing rare tokens quickly.
- **Seed averaging** is worth +0.0003 on a fold (1 seed 0.83600 vs 3 seeds 0.83628 on fold 0), and puts our nets
  0.0005-0.001 above megayak's single-seed nets.
- About 30 s per net per epoch on 6 CPU threads.

(`NN_Tokens.ipynb`)

## Generative transformer (public OOF, jinusun)

A target-first causal transformer over field tokens (one-decimal numbers split into integer + decimal tokens,
income into a 3-digit chunk + tail). It learns P(fields | attrition) with a random field order per row and scores
log P(fields | 1) - log P(fields | 0). Trained by jinusun on a Kaggle T4 on **our exact folds** (same
`StratifiedKFold` seed, checked row for row). We use their published predictions, downloaded to `data/gen_tf/`
(dataset `jinusun/s6e12-generative-field-token-oof`, CC0). All 7 posted AUCs reproduced to 6 decimals.

| member | runs averaged | OOF AUC |
|---|---|---|
| `gen_tf_e10` | 10-epoch seeds 0-3 | 0.83666 |
| **`gen_tf_e20`** | 20-epoch seeds 4, 5 | **0.83694** |

- **As strong as our best model and more different from it:** rank correlation 0.995 with `glm_boost_xgb`, vs
  0.9993 between our two GLM boosters, and 0.991 with raw CatBoost.
- **Biggest stack gain since stacking began:** 0.83712 → 0.83732 nested CV, +0.00018 to +0.00024 on every fold.
  `gen_tf_e20` gets the largest stack weight (0.53) and is the only member whose removal costs more than 0.00005
  (-0.00009). Hill climbing ends up with just `gen_tf_e20` + `glm_boost_xgb`, half each.
- **Its OOF is not inflated**, even though each seed picks its best epoch by AUC on 40k of the fold's held-out rows.
  Those rows can be rebuilt from the scripts' seeds. On rows no seed ever used, the stack gains +0.00021 (vs
  +0.00020 overall), and `gen_tf_e20` is not relatively better on its own selection rows (-0.00008 vs
  `glm_boost_xgb` there, +0.00007 elsewhere).
- **Public LB: 0.83854, only +0.00003 over the 12-member stack.** Resampling public-sized (60k-row) subsets of OOF
  gives an expected gain of +0.00019 ± 0.00009, so this is an unlucky public draw (~6% chance), not a sign the gain
  is fake. Small CV gains (~0.0002) are within public-board noise: judge them by CV.

(`Stack.ipynb`)

## Staircase GLM

A sparse logistic regression with one coefficient per value of every key (53 single-column keys + the 10 pair keys)
and 20 quantile bins per number: 10,905 one-hot columns, L2 `C=0.003`. Trees then start from its logit, like the
`glm_boost_*` members. (`GLM_Staircase.ipynb`)

| member | OOF AUC | megayak's |
|---|---|---|
| **`glm_step`** | **0.83621** | 0.83621 |
| `step_boost` (LightGBM, tuned settings) | 0.83659 | about 0.8366 |
| `step_boost_xgb` (XGBoost, depth 3) | 0.83666 | about 0.8366 |

- **Our best GLM:** +0.00075 over `glm_te` (0.83546), which reads precomputed target encodings. Fitting every
  value's effect jointly beats estimating each key's rate on its own.
- **The pair keys matter:** fold 0 rises from 0.83579 without them to 0.83623 with them. `C=0.003` beat 0.001,
  0.01 and 0.03 on fold 0.
- **Cross-fitting the trees' starting score is necessary.** On its own training rows the GLM scores about 0.839
  in-sample vs 0.836 cross-fitted (inner 5-fold), so an in-sample starting score would be overconfident.
- **The boosters add less on top of it** (+0.0004) than the `glm_boost_*` members add on top of `glm_te` (+0.0015),
  and end up 0.0003 weaker: the staircase GLM leaves less for the trees to find.
- **Small stack gain:** 0.83732 → 0.83735 nested CV, +0.00001 to +0.00006 on every fold. Rank correlation 0.997
  with the `glm_boost_*` members, so they mostly overlap with what the stack already has.

## CatBoost on value tokens

The 53 keys as categorical features next to the 21 raw numbers; CatBoost's ordered target statistics and category
pairs (`max_ctr_complexity=2`), megayak's settings (depth 6, learning rate 0.08, `l2_leaf_reg` 10).
(`CatBoost_Tokens.ipynb`)

- **`cb_tok`: 0.83640**, +0.0009 over raw CatBoost (0.83552) on every fold, from 1,300-2,200 trees per fold.
- Most of its importance is in the keys, above all the integer parts of burnout and engagement (`k_i_*`).
- **Hardly helps the stack:** 0.83735 → 0.83736, mixed signs across folds. Rank correlation 0.994-0.996 with the
  other strong members, and the stack already has the raw CatBoost for whatever CatBoost-specific ranking it adds.

## Logistic regression on all 351 pair encodings (`glm_pairs`)

`GLM_Pairs.ipynb`, tested 2026-12-04 (idea 4 from Chris Deotte's solutions, s6e3). Inputs: logit of the OOF target
encoding of the 53 single keys + every pair of the 27 columns (351 pair keys, coded like `JOINT_PAIRS`), 404
standardized columns; L2 logistic regression with torch L-BFGS (chunked, since sklearn's copies don't fit in RAM).

- Fold-0 AUC: single keys z 0.83389, z/z²/z³ 0.83475; + 351 pairs z **0.83620**, z/z²/z³ 0.83612 (3x slower). `C`
  0.1 vs 1.0: no difference. The cubic terms help single keys, not the pair model.
- Full run (z only, `C=1`, 500 L-BFGS iterations, stops at the cap): **OOF 0.83612** (folds 0.83618 / 0.83641 /
  0.83524 / 0.83683 / 0.83593). That's the second-best GLM, close to `glm_step` (0.83621) and well above `glm_te`
  (0.83546) with its 10 chosen pairs. 13-48 min per fold, 1 h 50 min in all.
- Rank corr 0.995-0.996 with `glm_boost_*`, `glm_te`, `glm_cnt`. **Stack +0.00001** (0.83736 → 0.83738, i.e.
  +0.000014; folds +0.00002 +0.00004 -0.00006 +0.00005 +0.00002). Inside CV noise, but added to the stack anyway
  (zstack weight 0.19): **public LB 0.83867**, +0.00005 over the 18-member refit stack (0.83862), also inside
  public noise (±0.0001). Kept since it costs nothing to keep. Not refitted (the stack uses its fold average).

Trees started from its logit (`pairs_boost_*`) don't help: see CLOSED_IDEAS.md.

## Refitting on all training rows

Every member except `gen_tf_*` retrained once on all 699,689 rows (encodings from all rows; 1.25x the folds' mean
best iteration; same epochs and seeds for the nets). (`Refit.ipynb`)

- **Refits agree closely with the fold averages:** rank correlation 0.9994-1.0000 for the GLM-based members and
  `lgbm_te_tuned`, 0.9986-0.9993 for `cb_tok` and the nets, 0.993-0.998 for the raw baselines. Mean logits shift by
  at most 0.02, so the stack's standardization still fits.
- Raw CatBoost needed its learning rate fixed at 0.151239: the fold models never set one, and CatBoost picks it
  automatically from the data size and whether there is a validation set.
- The refit stack and the fold-average stack rank test rows almost identically (0.9999); `stack_refit.csv` averages
  the two by rank. The public score is the only check.
- **Public LB 0.83862** (`stack_refit.csv`), +0.00008 over the 14-member stack's 0.83854. That's smaller than
  megayak's +0.0004 for refitting, but within the board's noise (±0.0001 for changes this small), and it includes the
  four new members too. We're now 0.00004 behind megayak's public 0.83866.

## Stacking and diversity

| combiner (nested CV) | AUC |
|---|---|
| logistic regression on standardized logits, `C=0.1` (12 members, before `gen_tf`) | 0.83712 (public LB **0.83851**) |
| same, 14 members incl. `gen_tf_e10` / `gen_tf_e20` | 0.83732 (public LB 0.83854) |
| same, 17 members incl. `glm_step` / `step_boost` / `step_boost_xgb` (`C=1.0`) | 0.83735 |
| **same, 18 members incl. `cb_tok` (`C=1.0`)** | **0.83736** |
| hill climbing (Caruana selection) | 0.83708 |
| plain rank average | 0.83695 (= best single member) |

- **Diversity, not strength, now limits the stack.** The three GLM boosters correlate at 0.999 with each other; the
  token nets at about 0.995 with the trees; raw CatBoost at about 0.993.
- **Weak but different members earn real weight.** Raw CatBoost (0.8355 alone) gets stack weight 0.22, and the
  2-epoch net (0.8356) matters more than the stronger 1-epoch net.
- **A plain average gains nothing** because it gives the weak baselines (raw XGBoost 0.833) the same say as the best
  members.
- Drop-one test: no single member costs more than 0.00004 when removed, so most members overlap heavily.
- The submission's first rows nearly match megayak's published submission (0.781 vs 0.784, 0.159 vs 0.161, ...),
  an independent check on the whole pipeline.

(`Stack.ipynb`)

## Public OOF banks

Collected 2026-12-05 (`public_pool.py`). Many competitors publish out-of-fold (OOF) and test predictions as Kaggle
datasets, on **the same split as ours**: `StratifiedKFold(5, shuffle=True, random_state=42)`. That's checked: the
fold files shipped by dimitriostsiakoulias, areebbb and qiuqiuh match `data/folds.csv` row for row. So these
members drop straight into our stack, like `gen_tf` did.

**Sources** (downloaded to `data/public/<owner>__<slug>/`, gitignored, 1.2 GB; all CC0 except lucifer19's
"other", whose own DeepFM member is CC0):

| dataset | members kept | best OOF AUC | what's in it |
|---|---|---|---|
| `goodpjw2008/s6e12-attrition-series-artifacts` | 33 | 0.83694 | his own gen-TF seeds (`gtf_*`), TE trees, RealMLP on tokens |
| `qiuqiuh/s6e12-gentf-surprise-oof-audit-bank` | 25 | 0.83656 | CatBoost, gen-TF v3/v4, TabM, DCNv2, FM on 351 pairs, GAMs, "Bayes" transformer |
| `areebbb/s6e12-screened-ga2m-token-realmlp-oof` | 25 | 0.83655 | screened GA2Ms, GAMs, TE trees, RealMLP |
| `dimitriostsiakoulias/s6e12-attrition-oof-test-predictions` | 17 | 0.83687 | MSTE trees, RealMLP/TabM, fixed-order causal transformers |
| `superduperspacezebra/s6e12-hier-pvte-bpe-pmi-tabm-oof` | 14 | 0.83688 | BPE-PMI GPU trees, TabM-16, PLR-MLP, DCNv2, GA2M |
| `monya1/s6e12-diverse-members-oof-bank` | 3 | 0.83685 | RealMLP variants, pair LightGBM from a GLM start |
| `jinusun/s6e12-pair-token-members-oof` | 2 | 0.83675 | CatBoost and RealMLP on pair tokens |
| `lucifer19/golden-signal-s6e12-members` | 1 | 0.83556 | DeepFM on value tokens |

**Left out on purpose:**
- superduperspacezebra's `our10_*` members: trained on a **10-fold** split, so their OOF isn't on our folds.
- Blends of other people's members: lucifer19's `submission_*.csv`, qiuqiuh's `champion_stack`. A stack member
  should be a model, not another stack.
- 8 near-duplicates (Pearson > 0.9995 on the standardized logit), keeping the stronger one. For example,
  goodpjw2008's `gamb_l4` and `gamb_l4_r` are identical, and several of areebbb's members match goodpjw2008's.

That leaves a pool of **139 members, 19 of them ours**. Their test predictions sit on the same scale as their OOF
(largest mean shift 0.008 OOF standard deviations), so nothing looks leaky or misaligned. The best public single
models are no better than ours: `glm_boost_xgb` at 0.83695 is tied with goodpjw2008's `gtf_big_*` (0.83694).

**What the pool is worth** (nested CV, z-logit logistic stack):

| stack | members | nested AUC |
|---|---|---|
| ours (= `Stack.ipynb`) | 19 | 0.83739 |
| everything, `C=1` | 139 | 0.83758 |
| everything, `C=0.01` | 139 | 0.83765 |
| goodpjw2008's Part 4 (his numbers; 265 members, `C=0.01`) | 265 | 0.83779 |

goodpjw2008's notebook ("S6E12 Part 4 | 265 OOF + GenTF Bag", public LB 0.83891) shows the gain grows with breadth:
6 members 0.83686, 60 0.83738, 216 0.83763, 265 0.83779. A new *kind* of member helped more than another seed:
dimitriostsiakoulias' fixed-order generative members +6e-5, against +0.3e-5 for bagging more gen-TF seeds. His
negative results match ours (original-dataset pair evidence, rank-Gauss inputs, naive Bayes members). His LB
0.83891 is a blend that's 98% another public submission, not his stack.

**Nested forward selection** (`stack_select.py`, 2026-12-05, 4 h 40 min on CPU). For each outer fold, members are
added greedily using only the other 4 folds (inner CV); the chosen sets of size 1-25 are then scored on the held-out
fold. The selection is part of what's scored, so the curve is honest. (Speed-up: every candidate is screened with
one coefficient fitted on top of the current stack's logit; the best 5 get a full inner-CV refit.)

| members | 1 | 2 | 3 | 4 | 5 | 8 | 12 | 15 | 18 | 25 |
|---|---|---|---|---|---|---|---|---|---|---|
| nested AUC | 0.83682 | 0.83720 | 0.83735 | 0.83746 | 0.83749 | **0.83753** | 0.83754 | 0.83755 | 0.83758 | 0.83758 |

- **4 members beat our 19** (0.83746 vs 0.83739). **18 members match the blind 139-member blend** at `C=1` (0.83758).
  8 members keep 0.83753, within 0.00005 of the plateau.
- **The picks are stable across outer folds.** In all 5 folds' first 15: dimitriostsiakoulias' fixed-order causal
  transformers `m019_r1b_causal_rev` and `m021_r1b_causal_csv_order`. In 4 of 5: `glm_boost_xgb`, `glm_te`,
  qiuqiuh's `gentf_v4_swiglu` and `lgb_dual_d3`. One of goodpjw2008's `gtf_big` seeds is picked in every fold.
- **Final order on all rows** (inner-CV AUC, gain): `glm_boost_xgb` 0.83694; goodpjw2008 `gtf_big_s21` 0.83734
  (+0.00039); dimitriostsiakoulias `m019_r1b_causal_rev` 0.83746 (+0.00012); qiuqiuh `gentf_v4_swiglu` 0.83752
  (+0.00006); `m021_r1b_causal_csv_order` 0.83755; `m018_r1b_causal` 0.83757; monya1 `realmlp_short8ep` 0.83760;
  superduperspacezebra `our5_k13_a5f_lgb_sd4_std` 0.83761. Picks 9-25 add +0.00001 or nothing each (0.83766 at 25).
- **What the stack wants:** one strong GLM-boosted tree model (ours), one generative transformer (goodpjw2008's
  `gtf_big` replaces our `gen_tf`), and the *fixed-order* generative transformers, which rank rows differently from
  the random-order ones (rank corr 0.992-0.994 with the stack). Of our other 18 members, only `glm_te`,
  `nn_tok_lite`, `nn_tok` and `glm_pairs` appear at all, from pick 10 on.

**The 8-member stack** (`stack_submit.py 8` → `submissions/stack_sel8.csv`; test = members' fold averages):
- Honest nested AUC **0.83753**; CV of this exact set 0.83761 (slightly optimistic: the set was chosen on all rows).
  `C` from 1 to 0.01 gives the same score; `C=0.1` used.
- Weights: `glm_boost_xgb` 0.41, `gtf_big_s21` 0.38, `gentf_v4_swiglu` 0.26, `m019` 0.22, `lgb_sd4_std` 0.20,
  `m018` 0.16, `m021` 0.15, `realmlp_short8ep` -0.14. The negative weight is a weak but different member being used
  as a correction.
- Test rank corr with our LB-0.83867 submission (`stack_refit.csv`): 0.99938.
- **Public LB 0.83880**, +0.00013 over the 19-member refit stack (0.83867). Our largest LB step since adding `gen_tf`.
- Refit variant (`stack_sel8_refit.csv`): only `glm_boost_xgb` of the 8 has a refit (test rank corr refit vs fold
  average 0.99941), so the rank-averaged submission barely moves (0.99999 vs `stack_sel8.csv`).

**Less correlated isn't the same as useful.** Every pool member outside the 8 was tested on top of the stack (one
coefficient on the stack's OOF logit, 5-fold CV; `logs/pool_vs_stack_sel8.csv`). The least correlated are areebbb's
identity GAMs (rank corr 0.959-0.960, AUC 0.830), `gam_c0.003` (0.971), plain `lr` (0.978), our raw `xgb` (0.986)
and goodpjw2008's `toktf_v1`/`v2` (0.988). **None of the 131 adds anything** (best -0.12e-5, the cost of one fitted
weight). The members that disagree with the stack mostly disagree where they're wrong; the different signal the
stack needs comes from the fixed-order transformers, at 0.992-0.994.

### Wide stack: every member beats picking 8 (2026-12-24)

`stack_wide.py`: L2 logistic regression on all members' standardized logits, `C` chosen inside each outer fold.
Rule fixed beforehand: at least +3e-5 and 4/5 folds up on each of three stacker splits (seeds 42 / 43 / 44).

| comparison | gain on the 3 splits | folds up | verdict |
|---|---|---|---|
| 341 members vs the 8 picked | +8.6e-5 / +9.8e-5 / +8.7e-5 | 4 / 5 / 4 | pass |
| 445 members vs 341 | +6.5e-5 / +5.1e-5 / +5.6e-5 | 5 / 5 / 5 | pass |

- **Screening members one by one against the 8 misled us:** each new member added about nothing alone (CLOSED_IDEAS.md),
  but all of them together, strongly regularized, do help. Judge a new batch with the whole wide stack.
- Not an effect of near-copies: keeping one of each group correlated above 0.999 (293 and 384 members) also passes.
- **Who carries it:** removing dimitriostsiakoulias' 8 members costs 7.2e-5; no other author's removal costs more than
  1.6e-5. Our own 17 add 0.4e-5. Among the new members, vedant26s' fixed-order `gpt2_llr` gets the largest weight.
- **New sources** (`pool_add.py`; 630 candidates): 134 kept (30 of them amanatar's, then dropped), 445 duplicates, 45 on
  other folds (2 found only by measurement), 5 stacks or blends, 1 with an AUC out of range.
- **Public LB is now about CV + 0.0011** for wide stacks, not + 0.0014. A smaller gap suggests inflated CV.

## Fixed-order generative transformer (our own)

`gen_fixed.py`, 2026-12-05/06, on Kaggle GPU (private kernels `ashtonpeng/s6e12-gen-fixed-*`; 70 s per epoch, 61 min
per 10-epoch run; 68 min per epoch on our CPU). jinusun's random-order generative transformer with the field order
fixed for the whole run, scored in one exact pass, last epoch kept. Built because the nested selection kept
dimitriostsiakoulias' fixed-order members (`m018`/`m019`/`m021`) in every fold.

| member | order | OOF AUC | rank corr w/ 8-stack | w/ `m019` / `m021` / `m018` | stack: added | replaces `m019` |
|---|---|---|---|---|---|---|
| `gen_rev_d192l4_e10_s0` | reversed csv | 0.83595 | 0.9939 | 0.9863 / 0.9856 / 0.9882 | +0.00000 | -0.00004 |
| `gen_csv_d192l4_e10_s0` | csv | 0.83503 | 0.9914 | 0.9840 / 0.9848 / 0.9854 | +0.00000 | -0.00005 |
| `gen_rev_d256l6_e10_s0` | reversed, **D=256, 6 layers, 8 heads** | 0.83496 | 0.9906 | 0.9833 / 0.9821 / 0.9850 | +0.00001 | -0.00004 |
| both | | | | | +0.00000 | -0.00011 (replacing all three r1b) |

(Folds for the 9-member stacks move by -0.00002 to +0.00003, i.e. noise.)

- **Stronger alone than the public fixed-order members** (`m018` 0.83582, `m019` 0.83533, `m021` 0.83527), and they
  rank rows differently from them (0.984-0.988), **but add nothing to a stack that already has them**, and can't
  replace them.
- **Neither the fixed order nor the size is what makes the r1b members useful.** The D=256 / 6-layer model (their
  size; 2 h on the GPU, about 122 s per epoch) is *weaker* alone (0.83496; its loss was still falling at epoch 10, so
  likely undertrained) and adds nothing either. What's left is their tokenization (39-40 bijective tokens, income
  split into 3 digits) and training details we can't see. The tokenization was
  tested on 2026-12-27 and isn't it either (`gen_r1b.py`, CLOSED_IDEAS.md).

## GPT-2 reading a row as text (our own)

`gen_gpt2.py`, 2026-12-26/27: a local reproduction of vedant26s' GPT-2, the public member with the largest gain. Each column name
is one new token, values keep GPT-2's tokens, 60 epochs on the 5,000 original rows, then 5 epochs on ours in one fixed column
order with the label first. Score = log P(row | Yes) - log P(row | No).

**What makes it work** (fold 0, one run each, one thing changed at a time):

| variant | AUC | cost against ours |
|---|---|---|
| our reproduction | 0.837076 | |
| public model | 0.836973 | |
| random starting weights instead of GPT-2's | 0.836714 | 0.00036 ± 0.00032 (borderline) |
| label last (predict Yes/No after reading the row) | 0.836157 | **0.00092 ± 0.00038** (clear) |

- **Mostly the recipe, not GPT-2.** Putting the label first, so that every column has to be predicted from it, matters most.
  Pretraining seems to add a little. Column-name tokens and the first stage on the original data were not tested separately.
- Weighting the columns' scores separately doesn't help here, unlike in `gen_multi.py`.
- Run only the output layer in 32 bits: the scores stay close to exact (sd 0.0012) and it is 1.7x faster than all 32-bit.

**All five folds:**

| model | OOF AUC |
|---|---|
| ours, the author's column order (`gpt2_local`) | 0.837045 |
| ours, a second column order (`gpt2_order2`) | 0.836933 |
| public | 0.837029 |
| our two averaged | 0.837315 |
| all three averaged | **0.837374** |

**Stacks** (usual rule: +3e-5 and 4/5 folds up on each of three splits):

| added | gain on the 3 splits (e-5) | folds up | verdict |
|---|---|---|---|
| first order to the 445 | +2.5 / +2.7 / +2.6 | 4 / 5 / 5 | fail, narrowly |
| **both orders to the 445** | +4.0 / +4.1 / +4.2 | 5 / 5 / 5 | **pass**: 0.837764 → 0.837804 |
| same, near-copies removed | +3.8 / +3.8 / +3.5 | 5 / 5 / 5 | pass |
| **both orders to the 9** | +4.1 / +4.2 / +4.5 | 4 / 5 / 5 | **pass**: 0.837711 → 0.837752 |

- **A different column order is what adds something:** it ranks rows less like the public model (corr 0.995) than a rerun of
  the same order does (0.9975). The three GPT-2s get the three largest weights in the 447-member stack.
- **The gain is tiny:** the new files rank the test rows almost like the old ones (rank corr 0.9999). Public LB +0.00004 (wide)
  and +0.00002 (small), as CV suggested, but inside public noise.

## Practical notes

- On this CPU: LightGBM on raw features ~45 s per 5-fold run; CatBoost defaults ~13 min; the 144-column
  target-encoded LightGBM at learning rate 0.03 ~15 min.
- XGBoost's default learning rate (0.3) makes early stopping cut it off at 30-40 trees, which is most of why its
  baseline lagged.
- The generative transformer (D=192, 4 layers, batch 1,024) is GPU-only: about 7.5 s per training step on this
  CPU, 68 min per epoch. Exact kNN with torch (chunked matmul + topk) is about 2.7 ms per query against 560k rows.
- pandas 3 reads text columns with a string dtype, not `object`: select columns with `select_dtypes('number')`.
- When shuffling a `category` column (permutation importance), keep the dtype, or LightGBM refuses to predict.
