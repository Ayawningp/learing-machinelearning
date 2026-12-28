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

  Safe but not a real gain (inside fold noise).
- **Weak inputs of `glm_boost_xgb`** (`weak_ablation.py`, 2026-12-27; 5 folds x 3 seeds, 164 inputs). **Our weak inputs are not
  noise; removing them gains nothing.** Change in mean fold AUC, e-5 (retraining with another seed moves it by about 1):

  | change | inputs | e-5 | folds up |
  |---|---|---|---|
  | 20 columns of pure noise added (control) | 184 | **-10.9** | 0/5 |
  | the 5 zero-importance columns removed, trees only | 149 | +0.9 | 4/5 |
  | the same 5, from the logistic regression too | 149 | -3.1 | 0/5 |
  | those + department + stock options, everywhere | 139 | -10.7 | 1/5 |
  | weakest 25 / 50 / 75 / 90% by gain, trees only | 123 / 82 / 41 / 17 | -1.5 / -7.1 / -15.5 / -49.2 | 2 / 0 / 0 / 0 |
  | a random half, trees only | 82 | -22.2 | 0/5 |
  | all value counts / all digit inputs, trees only | 101 / 131 | -1.9 / -1.8 | 2/5, 1/5 |

  - Useless inputs do hurt this model (the noise columns take 15% of the trees' gain), so test new features against that cost.
  - In the 11-member stack, no version beats the saved member (-0.2 to -1.3e-5 on all three splits).
  - XGBoost slows down with every tree when it starts from another model's score (`base_margin`); training in blocks of 100
    trees is about 7x faster (`boost` in the script).
- **Rule / extreme-value flags** (*not tested*; from a discussion post whose stack scored 0.835 OOF), e.g.
  engagement = 1.2 or work-life balance = 1.2 → 100% attrition, burnout > 8 and engagement < 3 → 89%. Checked on our
  train: the 100% values cover only 5 and 1 rows; the burnout/engagement rule covers 188 rows. Per-value target
  encoding already gives each exact value its own smoothed rate, and shallow trees find two-threshold regions on
  their own. The post's "top performers with a low hike stay" (8.6% leave) is actually above the 5.6% rate for all
  rating-5 rows.
- **Work mode x tenure** (`work_mode_probe.py`, 2026-12-27; idea from the remote-onboarding research in the day-one reading
  post). Remote lowers the odds of leaving equally at every tenure: Remote/Onsite odds ratio 0.40 / 0.41 / 0.43 / 0.40 / 0.39
  for 0-1 / 1-2 / 2-5 / 5-10 / 10+ years. Work mode x tenure bands, x years at company and x years since promotion (there is no
  "years in current role" column) add -0.0 / +0.0 / +0.3e-5 to the 447-member stack at best (rule: +3e-5; likelihood-ratio
  p = 0.68 / 0.32 / 0.60) and cost LightGBM 11 / 41 / 47e-5, where shuffled tenure costs 51e-5.

## Smoothing of the target encodings (`smoothing_test.py`)

Tested 2026-12-27/28, 5 folds, 3 seeds for the trees. Every encoding used one fixed weight, 20. Weights tuned on each fold's
training rows only. **Clearly better for the logistic regression, no gain for the boosted trees or the stacks.**

| change against weight 20 (e-5, folds up) | `glm_te` (0.83547) | `glm_boost_xgb` (0.83693) |
|---|---|---|
| one tuned weight (10) | +4.3, 5/5 | -1.3, 2/5 |
| one per family | +10.0, 5/5 | -2.1, 1/5 |
| one per feature | +15.7, 5/5 | -2.1, 1/5 |
| empirical Bayes (beta-binomial), one per feature | **+16.8**, 5/5 | -3.1, 2/5 |
| three encodings each: empirical Bayes, 10, 100 (udaken10's S6E9 idea) | +17.9, 5/5 | -10.5, 0/5 |
| weight 100 / 500 / 2000 for everything | -24 / -76 / -143, 0/5 | |

- **Best weights by key:** burnout, engagement and manager support about 1-5, salary hike 5-10, monthly income 100-150 (32 rows per
  value). Stable across folds. One weight per family is a poor compromise: exact numbers need anything from 1 to 150.
- **Why the trees don't gain:** they also see the raw values and counts, so they probably already correct badly smoothed rates.
- **Stacks:** swapping in the empirical-Bayes `glm_boost_xgb`, or adding the better `glm_te`, changes the 447 members by -0.0 to
  -0.2e-5 and the 11 by -0.6 to +0.1e-5 (rule: +3e-5).
- Use empirical Bayes (`tune` in the script) if a logistic regression on encodings is ever used on its own.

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

## The original dataset

`data/employee_attrition_hr_2026.csv` (uditjain13, 5,000 rows, same 27 features, 17.9% attrition). Tested
2026-12-04. Reopen if: a model needs a small clean sample of the label rule (e.g. TabPFN context), but expect little.

- **How the synthetic data relates to it:** 98-100% of every column's train values occur exactly in the original
  (income 98%, the rest 99.9-100%), but no train row is a copy of an original row. So Chris Deotte's "snap to the
  nearest original value" features (s6e3) would be almost all zeros here. *Not built.*
- **The original's per-value rates are weaker than train's own:** e.g. burnout 0.757 vs 0.779 single-feature AUC
  (train's in-sample). 5k rows can't estimate per-value rates as well as 700k.
- **Members built only from the original**, added to the 18-member nested stack (0.83736). None helped, each
  -0.00001 to -0.00002:

  | candidate | AUC on train | stack change |
  |---|---|---|
  | logistic regression fitted on the original | 0.81598 | -0.00001 |
  | kNN to the original rows (attrition share of the k nearest; k = 10 / 30 / 100) | 0.724 / 0.778 / 0.807 | -0.00002 / -0.00002 / -0.00001 |
  | GLM on train folds, inputs = the original's per-value rates of the 53 keys | 0.83302 | -0.00001 |

- **Appending the original rows to each training fold** (4-leaf LightGBM, raw features, 0.83577 without):

  | | weight 1 | weight 5 | weight 20 |
  |---|---|---|---|
  | no source flag | +0.00001 (2/5 folds) | -0.00030 (0/5) | -0.00205 (0/5) |
  | with `is_orig` flag | +0.00001 (2/5) | -0.00021 (1/5) | -0.00166 (0/5) |

  The more weight the original gets, the worse: the generator gave each value its own rate, so the synthetic label
  rule differs from the original's.

## RealMLP (`pytabkit`)

`RealMLP.ipynb`, tested 2026-12-04 (idea 2 from Chris Deotte's solutions). `RealMLP_TD_Classifier` on CPU, 16 epochs,
batch 2,048, no early stopping, otherwise defaults; 5-8 min per fold. Fold-0 AUC barely moves from 4 to 16 epochs
(raw 0.83209 → 0.83293, keys 0.83508 → 0.83546), so more epochs won't change the verdict.

| member | inputs | OOF AUC | closest member (rank corr) | stack change |
|---|---|---|---|---|
| `realmlp_raw` | 27 raw columns | 0.83105 (folds 0.830-0.833) | `catboost` 0.982 | -0.00002 |
| `realmlp_keys` | raw + 47 value keys as categoricals | 0.83508 | `lgbm_te_tuned` 0.992 | -0.00001 |
| both | | | | -0.00001 |

Weaker than our token net (`nn_tok_e1` 0.8363) and no new ranking. The OOF/predictions stay in `oof/` and
`submissions/`, not in `MEMBERS`. TabM (same package) is *not tested*; expect the same. Reopen if: a GPU allows
many seeds and the tuned (HPO) RealMLP.

## Trees started from the pair GLM (`pairs_boost_lgb`, `pairs_boost_xgb`)

`Pairs_Boost.ipynb`, tested 2026-12-05. The `glm_boost_*` recipe (same tree inputs and LightGBM / XGBoost settings)
started from `glm_pairs`' logit (OOF 0.83612) instead of `glm_te`'s (0.83546). Stage 1 caches the pair GLM per fold
(300 L-BFGS iterations, 7-9 min per fold); stage 2 (trees) takes 18 min.

| member | OOF AUC | folds | trees per fold | stack change (base 0.83738) |
|---|---|---|---|---|
| `pairs_boost_lgb` | 0.83664 | 0.83683 / 0.83694 / 0.83565 / 0.83740 / 0.83642 | 1,616-3,120 | -0.00002 |
| `pairs_boost_xgb` | 0.83663 | 0.83687 / 0.83698 / 0.83563 / 0.83729 / 0.83643 | 429-1,500 | -0.00001 |
| both | | | | -0.00002 |

A stronger start leaves the trees less to add: +0.0005 over `glm_pairs` vs +0.0015 for `glm_boost_*` over `glm_te`,
ending 0.0003 *below* `glm_boost_*` (0.83691 / 0.83695). Rank corr 0.997 with `glm_boost_lgb` and 0.998 with
`glm_pairs`, so nothing new for the stack. The OOF/predictions stay in `oof/` and `submissions/`, not in `MEMBERS`.
The trees and the pair GLM seem to find the same pair interactions; a GLM start that leaves interactions for the
trees (like `glm_te`) works better than one that already has them.

## kNN features within train

Tested 2026-12-05 (idea 3 from Chris Deotte's solutions: nested kNN target means as XGBoost inputs, s6e3).
`knn_explore.py` + `knn_lib.py` (exact kNN with torch: chunked matmul + topk, about 2.7 ms per query against 560k
rows on this CPU; faiss isn't installed). Fold 0: the held-out rows' k nearest training rows; feature = logit of
the attrition share among the first k, plus the mean distance to the first 200.

| distance space | dims | k=10 | k=30 | k=80 | k=200 | mean distance |
|---|---|---|---|---|---|---|
| raw numerics standardized + one-hot categoricals | 68 | 0.7654 | 0.8041 | 0.8185 | 0.8245 | 0.6004 |
| percentile ranks + one-hot | 68 | 0.7684 | 0.8041 | 0.8178 | 0.8227 | 0.5166 |
| per-column target-encoding logits, standardized | 27 | 0.7693 | 0.8065 | 0.8205 | 0.8260 | 0.5307 |
| same, each column weighted by its single-column AUC | 27 | 0.7819 | 0.8135 | 0.8245 | **0.8290** | 0.5424 |

The AUC still rises at k=200, so the neighbour share behaves like a smoothed sum of per-value rates; it doesn't find
local structure. **On top of `glm_boost_xgb`** (fold 0, 5-fold CV logistic regression on its logit + the 5 kNN
columns): 0.83711 alone → 0.83706 (raw space) / 0.83710 (weighted TE space). Nothing to add.

*Not run:* the full version (out-of-fold kNN features for every training row, as tree inputs in the
`glm_boost_xgb` recipe; about 2.2M queries, ~1.7 h). A tree could still use the kNN columns in interactions, but
with no linear gain and a weaker signal than the encodings the trees already have, not worth the run. Reopen if:
faiss is available (then the full run costs minutes) or a distance space captures something the per-value rates
don't (e.g. learned embeddings from the token nets).

## markbarney's "feather test" walk-ledger GLM

Tested 2026-12-06. Notebook: markbarney, "Hens Count in Whole Numbers: The Feather Test" (Kaggle, version 2; no
license stated, so run privately only: `ashtonpeng/s6e12-feather-test-oof-run`, CPU, about 2 h 20 min, with
`S6E12_SAVE_DIR` set to keep its OOF). Same folds as ours (`StratifiedKFold(5, shuffle=True, random_state=42)`).

The idea: the 11 one-decimal columns behave like whole-number steps ("decimals are mostly feathers": shuffling them
costs 0.00043, deleting them 0.00031; single seed). His model is a logistic "ledger" on one-hot whole numbers + income
bands, with a **random-walk prior** (neighbouring whole numbers' effects pulled together), 15 screened smooth **pair
surfaces** and decimal-digit one-hots; then LightGBM / CatBoost started from its margin. Several settings were tuned
on fold 0, so his fold gains are slightly optimistic. His AUCs reproduce exactly on our labels.

| member (`oof/mb_*.csv`) | OOF AUC | rank corr w/ 8-stack | 8-stack (0.83761) + it |
|---|---|---|---|
| `mb_plain_ledger` (no walk prior, no pairs) | 0.83559 | | not tested |
| `mb_walk_ledger` | **0.83672** | 0.9968 | 0.83761 (±0.00000; folds -0.00002..+0.00001) |
| `mb_walk_ledger_lgb_head` | 0.83678 | 0.9971 | 0.83761 |
| `mb_walk_ledger_cb_head` | 0.83678 | 0.9971 | 0.83761 |
| `mb_tiny_trees` | 0.83610 | 0.9953 | 0.83761 |

- **The strongest GLM we've seen** (`glm_step` 0.83621, `glm_pairs` 0.83612), but rank corr 0.996 with `glm_step` and
  `glm_boost_xgb`: a better additive model of the same per-value signal. **Adds nothing to the stack**, like
  `pairs_boost` and `glm_pairs` before it.
- Reopen if: our own tree members need a stronger starting score (it's 0.0005 above `glm_te`), though `pairs_boost`
  showed a stronger start leaves the trees less to add.

## Rare model families in the public blends; tabular foundation models

Tested 2026-12-06. **Which families are rare and used:** lucifer19's public blend (`members_v5_fixed_order.csv`,
241 members, 18 authors; `logs/lucifer_v5_families.csv`), by blend weight per member: fixed-order generative
transformer (3 members, 1 author, 0.161), hierarchical PVTE trees (41 members, all superduperspacezebra, 2.55 total
weight but its 10-fold members), discriminative token transformer "tokformer" (sadamtorres, -0.10), TabPFN (8, all
sadamtorres, 0.023). **In our pool, only the generative families can't be replaced** (nested AUC of the 139-member
stack, `C=0.01`, with a whole family removed; `logs/pool_families.csv`): fixed-order -0.00009 (3 members), random-order
generative -0.00006, GLM-boosted trees -0.00002, every other family -0.00001 to 0.

**Two more public sources** (same folds: asteriospanoras' fold file matches, sadamtorres' recorded fold AUCs reproduce
exactly): `sadamtorres/s6e12-attrition-v2-artifacts` (license "unknown") and `asteriospanoras/s6e12-starter-assets`
("other"); private use in our stack only. 85 members after removing duplicates. Screened on top of the 8-member stack
(one coefficient, CV; `logs/new_sources_vs_stack_sel8.csv`): **none adds anything** (best -0.13e-5). Full nested
refits of the rare ones: masayakawamata `gpt2_small` (0.8348 alone), sadamtorres `tabpfn_tok_full_x5` (0.8354),
`generative_perm_x4c` (0.8366), `tokformer_tuned` (0.8357): 0.83761 → 0.83761-0.83762 each, and with all four.

**Tabular foundation models (TabPFN, Kumo):** the S6E11 7th-place trick (all positives + 1/10 of negatives as
context, 10 subsets averaged) fixes a 1.67% positive rate; ours is 17.8%, so it would only discard data. TabPFN here
is 0.8318-0.8354 alone (sadamtorres, raw and token inputs, 200k and full context, bagged x5), below our GBDTs, and
adds nothing to the stack. Kumo is a hosted commercial service (sends the data out); not tried. Reopen if: a
foundation model is fed our target encodings as inputs, purely as a diversity member.

## Public OOF banks published 2026-12-04 to 12-07

Checked 2026-12-07 (`kaggle datasets list -s s6e12 --sort-by updated`). 11 new datasets downloaded to `data/public/`;
table layouts converted by `public_convert.py` (folds checked against ours wherever a fold column ships: all identical):
georgymamarin (55 members incl. his "lab"), dariushafshar's super-bank (191 re-hosted members from 24 banks, incl.
abulrob and shahriarahmedseam, whom we didn't have), zhurunda (7), aphoristicartist (7), sanikamal (6 per-model
logits), monya1 HPVTE v4 (7), sametsssx (8), dhananjayk2609 (5), noir1112 (2), sirrajnish (2). Left out: najiama
(all blends), blend columns (sanikamal `oof_prob`, sirrajnish `oof_blend`), georgymamarin's shuffled-label controls,
dariushafshar's `other_folds/` and `stack/`, monya1's `ref_*` submissions, superduperspacezebra's k34 (10-fold).

Pool: 341 members after removing near-duplicates, 188 of them new. Screened on top of the 8-member stack (one
coefficient, CV; `logs/new_sources2_vs_stack_sel8.csv`): **none adds anything** (best -0.08e-5, the cost of one fitted
weight). The least correlated (abulrob's MLPs, zhurunda's ResNet-MLP, rank corr 0.977-0.980) are weak (0.831-0.833);
the strongest new ones (glm-boost variants, georgymamarin's `gen_tf_d256_e20`, 0.8369) are 0.997 correlated with the
stack. fatihcihantaskin's any-order transformer: see its own section below.

Notebooks checked: evgendvorkin's "5M OOF 0.837117" is a 5-model blend (best single 0.83680), no predictions
published. Top public LB on 2026-12-07: 0.83897 (blends of public submissions).

## amanatar's OOF bank (`amanatar__s6e12-5fold-canonical-oof-bank`)

Tested 2026-12-24. **Its CV gain does not carry over to the leaderboard; leave it out** (`--drop amanatar`).

| stack | members | nested AUC | public LB | LB - CV |
|---|---|---|---|---|
| `stack_wide` | 341 | 0.83770 | 0.83886 | +0.00116 |
| `stack_wide_v2` | 445 | 0.83776 | **0.83889** | +0.00113 |
| `stack_wide_v2_with_amanatar` | 475 | **0.83792** | 0.83881 | +0.00089 |

- On CV it passed our rule easily (+0.00021 over the 341, 5/5 folds on all 3 stacker splits), with most of that from
  amanatar's 30 weak, similar members, which got large weights that cancel each other.
- If the gain were real, the file should have scored about 0.8391. It scored below both other wide stacks.
- The cause is unknown: the folds are declared as ours, and our leak check on the test predictions was inconclusive.
  One public score is strong evidence, not proof.
- **Lesson:** a CV gain carried by many weak look-alike members with cancelling weights is a warning sign, even at
  5/5 folds. Check any such source on its own before trusting it.

## fatihcihantaskin's any-order generative transformer

Tested 2026-12-27; the notebook's output downloads properly now (`data/public/fatihcihantaskin__*`). One transformer (192 wide, 4
layers, 16 epochs) trained on a new random column order per batch, scores averaged over 16 orders. Same folds as ours; the author
picks the best epoch on 40k held-out rows, so its AUC is slightly flattering. **Weak alone, adds nothing.**

| | OOF AUC |
|---|---|
| csv order only / best single order | 0.83149 / 0.83333 |
| 16 orders averaged | 0.83456 |
| GPT-2 with one fixed order (`gpt2_local`), for comparison | 0.83705 |

| added | 447 members (e-5, splits 42 / 43 / 44) | 11 members |
|---|---|---|
| average of the 16 orders | -0.1 / -0.0 / -0.1 | +0.0 / -0.3 / -0.3 |
| csv and reversed, as two members | +0.2 / +0.6 / +0.3 | +0.1 / +0.1 / -0.3 |

- The rule needs +3e-5. Matches the author's own finding (+2e-5 on about 190 public members).
- Averaging orders does help one model a lot (+0.003), but learning every order at once costs more than that: models trained on one
  or a few fixed orders are stronger (`gen_multi.py` with four: 0.83683).

## Our own four-order transformer (`gen_multi.py`)

Tested 2026-12-24. One generative transformer (192 wide, 4 layers, 20 epochs, last epoch kept, 1 seed) trained on four
fixed column orders, with every column's score kept. **Strong alone, adds nothing to the wide stack.**

| member | OOF AUC |
|---|---|
| single orders: csv / csv reversed / strongest columns first / strongest last | 0.83503 / 0.83616 / 0.83616 / 0.83575 |
| `gen4_d192l4_e20_s0` (mean of the 4 orders) | 0.83683 |
| `gen4_d192l4_e20_s0_field` (logistic regression on the 39 token scores + 4 order scores) | **0.83713** |

- **Best single model we have trained** (`glm_boost_xgb` is 0.83695). Weighting the token scores gains +0.00024 to
  +0.00038 on all 5 folds, as sametsssx reported for the same kind of model (discussion 767071).
- **Stack:** both members added to the 445 change CV by -0.0e-5 / +0.0e-5 / -0.1e-5 on the three splits (3 / 2 / 1 folds
  up). The rule needs +3e-5. The pool already holds this model type, e.g. next2060's `gentf_fixed_bag4` (0.83735).
- `stack_wide_v3.csv` is that 447-member stack; there is no reason to submit it.
- Reopen if: we need a strong stack without public predictions. More seeds or a larger network of this type are not
  worth the GPU time for the wide stack.

**On the 8-member stack** (same rule) it also fails: +0.9 to +1.1e-5 for the mean, +1.4 to +1.8e-5 for `_field`.
vedant26s' `gpt2_llr` adds +10e-5 to the same 8, 5/5 folds on all splits (now `stack_sel9_refit.csv`).

## SmolLM2-135M as a second language model (`gen_smol.py`)

Tested 2026-12-25 on **fold 0 only**. Pretrained SmolLM2-135M, row written as text (label first, strongest columns first),
3 epochs, 2.5 h per fold on the local GPU (batch 48; 64 does not fit in 8 GB).

| fold 0 | AUC | rank corr with the 445-stack |
|---|---|---|
| SmolLM2 | 0.83206 | 0.982 |
| SmolLM2, columns weighted | 0.83418 | |
| vedant26s GPT-2 | 0.83697 | |
| `gen4_d192l4_e20_s0` | 0.83669 | |

- **Change when added** (fold-0 rows, mean of 5 inner splits): -0.5e-5 to the 445, -0.1e-5 to the 8. With the same check
  GPT-2 adds +3.5e-5 to the 445 without it, so a similar gain would have been seen.
- Not overfitting: the loss on training rows set aside was still falling slightly. Whether the model or the recipe is to
  blame is unknown (vedant26s used 5 epochs and first tuned on the original 5,000 rows).
- Watch out: with the `kernels` package installed, `transformers` downloads and runs extra GPU code from the hub.
  `gen_smol.py` turns that off and works offline.
- **Update 2026-12-27: vedant26s' recipe helps SmolLM2 only a little** (`gen_gpt2.py smol`, fold 0, 4.6 h): 0.83206 → **0.83295**,
  still 0.0041 behind GPT-2 (0.83708) with the same recipe. So our old recipe was not the main problem.
  - **What goes wrong: it sees differences that aren't there** in `monthly_income`, `total_working_years`, `age` and
    `years_at_company`. Its scores for those vary about twice as much as GPT-2's and deserve weights of only 0.1-0.4. Swapping in
    GPT-2's income score alone gains 0.0014. Weighting the columns gives 0.83545. Likely causes, not separated: it writes
    numbers digit by digit, and it has no dropout.
  - **Gate failed:** +0.9e-5 on the 447 members, +1.6e-5 on the 11; weighted +1.8 / +1.2e-5 (needs +3e-5). Folds 1-4 not trained.
- Reopen if: there are about 20 GPU hours to spare. The weighted version was positive on every stack we tried, but small.

## dimitriostsiakoulias' tokenization (`gen_r1b.py`)

Tested 2026-12-27 on **fold 0**, one seed. `gen_multi.py`'s network with one fixed order (csv reversed) and tokens rebuilt from his
member descriptions: 39-40 tokens that give back the exact value, decimal before whole number, income in chunks. His exact
income split isn't published, so two readings of it were tried. AUC with averaged weights:

| scheme | tokens | fold-0 AUC |
|---|---|---|
| `lead` (our old tokens, for comparison) | 39 | 0.835979 |
| `dec` (decimal first) | 39 | 0.835749 |
| `dec1000` (income: thousands, then three digits) | 39 | 0.835926 |
| `dec40` (income in three tokens) | 40 | 0.835775 |
| `hybrid` (`dec40` + a Yes/No loss in the last 2 epochs) | 40 | **0.836099** |
| all five averaged | | 0.836928 |

- **Gate failed:** every version lowers both stacks (-0.4 to -1.3e-5 on the 445). Folds 1-4 were not trained.
- **The tokenization makes no visible difference:** the schemes are within 0.0004 of each other, and our old one is second best.
- Reopen if: the author publishes the code.

## Custom transformer (`gen_custom.py`)

Tested 2026-12-25 on **fold 0**, one seed. `gen_multi.py` plus (num) a smooth encoding of each number's size, (cls) a second
loss predicting Yes/No directly from the whole row (weight 0.2), or both. About 65 min for the three.

| variant | row-writing AUC | direct Yes/No AUC | average of the two | change to the 445-stack (e-5) |
|---|---|---|---|---|
| plain (`gen4_d192l4_e20_s0`) | 0.83669 | | | -0.8 |
| num | 0.83665 | | | -1.1 |
| cls | 0.83686 | 0.83556 | 0.83699 | -1.3 (row score alone -0.4) |
| both | 0.83672 | 0.83593 | **0.83702** | -1.4 (Yes/No alone -0.5) |

- **Gate failed:** needed +3e-5; all 12 ways of adding them are negative (-0.4 to -1.4e-5), and none adds to the 9-member
  stack either (best +0.0e-5). GPT-2 scores +3.5e-5 in the same check. Folds 1-4 were not trained.
- **The Yes/No loss is worth keeping for a stand-alone model:** +0.0003 over plain on fold 0 (one run). The two scores
  differ (rank corr 0.990 with plain) but the stack already has what the second one adds.
- **Knowing number sizes doesn't help:** each value has its own attrition rate here and 560k rows are enough to learn it.
- Reopen if: we need a strong single model or a stack without public predictions.

## New features on top of the stack (`feature_probe.py`)

Tested 2026-12-24. Shallow trees started from `stack_wide_v2`'s out-of-fold logit, trained and scored inside each fold.

| group | best gain (e-5 AUC) | folds up |
|---|---|---|
| raw columns | +0.3 | 2/5 |
| decimal digits, whole parts, income tail | +1.4 | 3/5 |
| value counts | -0.1 | 3/5 |
| row-level and domain (rarity, ratios, income vs level, id) | -0.5 | 1/5 |
| everything | -0.5 | 1/5 |
| *control: planted signal worth 10* | *+5.5* | *5/5* |
| *control: planted signal worth 3* | *+0.5 to +1.6* | *4/5* |

- A missed feature worth 10e-5 or more is very unlikely; one worth about 3e-5 could still hide.
- All 351 pairs as cell corrections: best +2.0e-5, picked as the best of 351. 202 pairs show a tiny log-loss gain against
  106 with permuted residuals, so there may be faint signal, too thin to use.
- **Method lesson:** training the probe on the other 4 folds' stack predictions is biased against real features (raw
  columns -19e-5, shuffled ones -7e-5), because the models behind them saw the scored fold's labels.
- **Weighting GPT-2's columns** (vedant26s' per-column scores; training rows only): +0.2e-5 alone, about +0.5e-5 in the
  stack. Not worth it. Removing `gpt2_llr` from the 445 costs 4.5e-5, 0/5 folds up on all splits.

## All 351 pair effects fitted together (`pair_probe.py`)

Tested 2026-12-25, following the 202-against-106 hint above. One ridge-shrunk effect per pair cell, all pairs jointly, fitted
to what `stack_wide_v2` gets wrong, trained and scored inside each fold (112k training rows). Compared with labels simulated
from the stack's own probabilities. Best of 10 settings, e-5 AUC:

| labels | gain |
|---|---|
| **real** | **+1.1** (3/5 folds up) |
| simulated, no pair effects (6 runs) | -0.3 to +0.1 |
| simulated, effects worth 3 if known exactly (3 runs) | -0.4 to +0.5 |
| simulated, effects worth 10 (3 runs) | -0.1 to +1.1 |
| simulated, effects worth 30 (3 runs) | +0.1 to +1.2 |

- **Fails the rule** (+3e-5, 4/5 folds).
- **A faint hint remains:** the real labels beat all six no-effect runs at every setting. That could be real pair effects, or
  the stack's probabilities being slightly off, which the simulations assume away.
- **Upside if it is real:** with 560k training rows the simulations gain about 0 / +0.5 to +3 / +7 for effects worth 3 / 10 /
  30. CV can't check this on the real labels: training on other folds is biased (see `feature_probe.py`), and the public
  board is too noisy for gains this small. So it is not used in any submission.
- Reopen if: we have a stack whose base models we can retrain inside each fold, which would make the 560k-row test honest.

## Inferring hidden labels from public scores

*Ruled out, not tested by us* (discussion threads read 2026-12-24). The 0.84+ public scores (top 0.84610) come from
inferring the public rows' labels from hundreds of submission scores. vedant26s replayed the method on training data:
public +0.0040 but private -0.0026, in 10 of 10 splits. It should hurt the final (private) ranking.

## Blending

- **Plain rank average of all members:** 0.83695, no better than the best single member; it gives weak baselines the
  same weight as the strong members. Use the logistic stack.
- **Logistic stack with very strong shrinkage (`C=0.001`):** 0.83705 vs 0.83712 at `C=0.1`.
