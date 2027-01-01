# Takeaways for the next competition

*Written 2026-12-31, after S6E12 closed.* What to try next time, from our own results and from other people's solutions.
Scores are ROC AUC. "e-5" means 0.00001, so +7e-5 is +0.00007.

**How sure each item is:**
- **[ours]** we measured it in S6E12 (details in DISCOVERIES.md or CLOSED_IDEAS.md)
- **[reported]** someone else measured it; we haven't reproduced it
- **[guess]** our explanation, not tested

## How we finished

**189th of about 3,524, private score 0.83891**, from `stack_wide_v5.csv`. It had our best CV. `stack_sel11_refit.csv` had our
best public score but came second on private: 0.83887.

What each big step was worth on the private board:

| step | nested CV | private | gain |
|---|---|---|---|
| tuned LightGBM on target encodings | 0.83651 | 0.83779 | |
| stack of 12 of our own models | 0.83712 | 0.83829 | **+50e-5** |
| + generative transformer (`gen_tf`) | 0.83732 | 0.83844 | **+15e-5** |
| + 5 more of our own models, refit on all rows | 0.83738 | 0.83849 | +5e-5 |
| 8 models picked from ours + public ones | 0.83753 | 0.83874 | **+25e-5** |
| all 341 models, strongly regularized | 0.83770 | 0.83880 | +6e-5 |
| 445 models | 0.83776 | 0.83886 | +6e-5 |
| + our two GPT-2s | 0.83780 | 0.83891 | +5e-5 |

**Most of the gain came from stacking, a new kind of model, and public predictions.** Tuning came nowhere close.

## What the top 100 have in common

From the ten top-100 solutions posted by 2027-01-01 05:00 UTC, plus 273rd (ranks are preliminary). 1st to 3rd had not posted.

| place | private | public predictions? | what set it apart |
|---|---|---|---|
| 4th | 0.83923 | none | copied the generator, wrote 40 million extra rows, pretrained on them |
| 6th | 0.83921 | yes | copied the generator, used it as the prior of a Gaussian process |
| 9th | 0.83913 | yes | copied the generator, learned a correction from its gradients |
| 19th | 0.83908 | yes, but worth only +8e-5 CV | four long GPT-2 runs with dropout, averaged |
| 22nd | 0.83908 | yes | blended two separate stacks |
| 26th | 0.83907 | yes | blended separate stacks, then corrected by risk level |
| 36th | 0.83906 | yes | blended two separate stacks |
| 47th | 0.83904 | yes | submitted someone else's file unchanged |
| 76th | 0.83898 | yes | GPT-2s that read the strongest columns last |
| 91st | 0.83896 | none | token models and a transformer pretrained without labels |
| *189th (us)* | *0.83891* | *yes* | |

1. **Every top-10 solution posted so far copied the generator** (4th, 6th, 9th). All three name the same program:
   distilgpt2, temperature 0.7, top 50 tokens. This is the clearest difference between the top 10 and us.
   **Having the copy isn't enough, though; what they did with it mattered.** 91st also scored rows with a copy (0.83018 alone) and gained
   only about 3e-5 CV by adding it as one more stack column. The top 10 used theirs to write more training data (4th) or corrected
   it with the labels (6th, 9th).
2. **Models that read a row as text mattered most** in nearly all of them. More trees added almost nothing (76th's own tree and linear
   models even lowered CV).
3. **Blending two separate stacks was the cheap route to about 0.83906.** 22nd, 26th and 36th all did it, all with the *same* public files
   by anshumansingh001. So this is one good source used three times, not three independent confirmations.
4. **Nobody here won by chasing the public score.** Files tuned to the public score reached 0.846 public and fell to 0.832-0.833 private (9th, 47th).

## 6th place: what was different and why it worked

[Michael Jan's writeup](https://www.kaggle.com/competitions/playground-series-s6e12/writeups/my-first-top-10-6th-place-s6e12) and
[notebook](https://www.kaggle.com/code/michaeljan/s6e12-how-i-found-the-generator), private 0.83921, 30e-5 above us. Solo, on free
Kaggle GPU/TPU hours and a MacBook.

**The idea: work out which program made the data, then train a copy of it.** The rows look like text written by distilgpt2 (a small
GPT-2) after fine-tuning on the 5,000 original rows, the recipe of the [GReaT](https://github.com/tabularis-ai/be_great) library.

| step | nested CV | private | gain |
|---|---|---|---|
| 231 public and own models, ridge stack | 0.83788 | 0.83881 | |
| + a public GPT-2 with a fixed column order | 0.83792 | 0.83885 | +4e-5 |
| + 19 GPT-2 / distilgpt2 models of their own | 0.83799 | 0.83895 | +10e-5 |
| **+ Gaussian process built on the copied generator** | 0.83825 | **0.83915** | **+20e-5** |
| + 18 new public models, mean of two builds | 0.83832 | 0.83920 | +5e-5 |

(Their other final, a simpler build, scored 0.83921 and counted.) Before the generator step their stack was only 4e-5 above ours.

**The clues.** We reran all three on our data on 2026-12-31 and they hold [ours]:

| clue | what we measured | what it means |
|---|---|---|
| Common values became more common | slope of log share (synthetic) on log share (original): median **1.427** over 25 columns | sampling at temperature 0.7 gives 1/0.7 = 1.429; 0.7 is GReaT's default |
| The share of leavers did *not* change | 17.9% and 17.8% | the label was given first and the rest written after it |
| New incomes depend on how GPT-2 cuts the number | cut 2+2 digits: **70%** of the possible ones appear; cut 1+3: **3%** | only a program reading GPT-2 tokens would do that |
| Single incomes carry their own label signal | spread in log-odds: 1+3 cuts **0.22**, 2+2 cuts 0.00 | only the 50 likeliest tokens are sampled, and the label shifts which rare ones make the cut |

**How they used it** [reported]:
1. Trained copies of distilgpt2 on the 5,000 original rows only, each row as text in a random column order (100 epochs, batch 16,
   learning rate 5e-5; 1-2 hours on a T4).
2. Scored every competition row: log P(row | leaves) - log P(row | stays), averaged over 80 random column orders. This reaches
   **0.8330 without using one competition label**.
3. Used that score as the starting point (prior mean) of a Gaussian process over values and pairs of values. The labels only had
   to teach it where the real generator differs from the copies.
4. Corrected the stack with the result. Incomes cut 1+3 got their own term.

**Why it worked** [guess]:
- Every other model learns from the same 700k labels, so their mistakes are alike. The copy's score comes from somewhere else, so it
  brought new information just when everyone's stacks had stopped improving.
- Knowing *where* a signal can exist lets you ignore the rest. Target encoding has to guess which odd income rates are real.

**How close we were:**
- Our GPT-2 is also trained on the original rows first, label first, with the same score. But we then fine-tuned it on the
  competition labels, which makes it more like all the other models. We never scored rows with the first stage alone.
- We closed "the original dataset adds nothing" after testing value rates, neighbours and extra rows. The useful part was the
  *generator*, which none of those tests could show.
- We saw that each value had its own rate and that decimal digits mattered, but never asked what would cause that.

**Two traps they found:**
- **Public models boosted on out-of-fold scores leak the label.** CV goes up, the leaderboard goes down. The scores they start from were
  made by models that had seen the held-out labels. We met the same bias in `feature_probe.py`; it might also explain amanatar's
  bank [guess].
- **Averaging out-of-fold predictions over rows of the same fold** gave a fake gain of 20 to 40e-5.

**What failed for them:** self-supervised transformers (S6E11's 2nd place gained from them), a second level of trees, more copies of
the generator, weights tuned for the test set, and searching for the host's exact training run.

## 4th place: the generator as a source of training data

[Donald Galliano III's short version](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/775199) (comment; a full notebook is promised). Private 0.83923, **without any public
predictions**. Spent hundreds of dollars on rented compute.

- *What* [reported]: trained copies of the generator and had them write about **40 million extra rows**. Small transformers trained on
  those first, then on the competition data. Also fine-tuned the copies on the competition data and scored rows as leaves / stays.
  Everything went into a logistic regression with about 40 tabular models.
- *Why it worked* [guess]: 700k rows are few for a transformer. Rows from a near-identical generator are almost like more real data.
- No gains per step were given, so we can't tell which part mattered most.

## 9th place: correcting the generator through its gradients

[dsif2012's writeup](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/775403), private 0.83913.

- *What* [reported]: score rows with the copied generator, then ask how each score would move if the copy's weights changed a
  little (its gradient, compressed by random projections). A regularized linear model on those gradients learns from the labels how
  the real generator differs from the copy. Gain: **+6.2e-5 CV** on top of the rest of the stack.
- *Why it worked* [guess]: same aim as 6th place's Gaussian process. Small corrections to a nearly right model need far less data
  than learning from scratch.
- *Checking which generator it was:* count how often a real value falls outside the copy's 50 likeliest tokens. distilgpt2 missed 0.202
  per row, GPT-2 small 0.232-0.234. On rows they generated with GPT-2 small themselves, the order flipped, so the test works.
- *Penalty by spread:* each public model's penalty was 700 / variance of its logits.
- *10-fold leak:* 10-fold predictions whose folds sit inside our 5 folds have seen labels from the other half of the held-out fold.
- *Their two finals:* the one with the lower public score won all 5 folds, and won on private.

## 19th place: GPT-2 trained longer, with dropout

[Masaya Kawamata's writeup](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/775389), private 0.83908, up from 616th on public.

- *What* [reported]: GPT-2 small, label first, **a new random column order for every row in every epoch**, 16 epochs, dropout 0.1, scores
  averaged over 8-16 orders. One run: 0.83741-0.83749. **Four runs averaged: 0.83772**, as good as their whole earlier stack.
- *Why it worked* [reported]: without dropout, fold 0 stopped improving after 8 epochs and a 64-epoch run fell to 0.743. With it, AUC
  was still not falling at 16. They didn't use the original data.
- *Compared with ours:* our GPT-2s (0.83705 and 0.83693; dropout was on) trained 5 epochs in one fixed order. Theirs cost about
  70 T4 hours for five folds.
- *GPT-2's edge is better simple effects, not complex ones:* a model with only one- and two-column effects, fitted to copy GPT-2's
  predictions, scores 0.83761. The same kind of model fitted to the labels scores 0.83714.
- *Add only the new part of a model:* predict it from the columns already in the stack and keep what is left over. Two public nets gained
  6e-5 this way, 4e-5 as a plain blend.
- **A leak without labels:** fit that prediction on the *scored* rows, not the other folds. The other folds' stack columns have seen
  the scored fold's labels. Fitted the wrong way, one model showed +5e-5 that was really 0.
- *Final choice:* private rose with CV at every step while public hardly moved.

## 26th, 36th, 47th, 76th and 91st place

**26th** ([FU JUNHAO](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/775406), 0.83907): 50% own ensemble, 50% two groups of anshumansingh001's stacks, averaged by rank. Then small
corrections from how much four model groups disagree, allowed to differ by risk level: CV +3.1e-5. They turned down a bigger blend
that won only 2 of 5 folds. [reported]

**36th** ([ARAVINDAN T R](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/775409), 0.83906): three submissions, all on the last day. Stack of 400 mostly public models 0.83891 (the same
as our final) → + two nets started from an additive model 0.83896 → **+ 50/50 with a second stack 0.83906**. Only 2 of 12 new public models
passed their rule: 4 of 5 folds up, and a mean gain above twice its standard error. **From our score, two public downloads were
worth 153 places.** [reported]

**47th** ([Akhil Vydyula](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/775394), 0.83904): an unchanged file from Sameer Shaikh's notebook, so there is no method to copy. Useful
comparison of stackers on 264 models: logistic regression on logits won (0.83780), every rank-based version was worse. [reported]

**76th** ([Alex Towell](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/775412), 0.83898): joined with 39 hours left. Same GPT-2 recipe as ours, several column orders compared. What one
GPT-2 adds to a stack of 216 public models:

| column order | AUC alone | added to the stack |
|---|---|---|
| strongest columns first | 0.83674 | +0.1e-5 |
| random | 0.83687 | +1.0e-5 |
| strongest last, shuffled | 0.83683 | +2.2e-5 |
| **strongest last, fixed** | 0.83687 | **+3.4e-5** |

- *Why it worked* [reported]: the strong columns are read with the whole rest of the row as context. The public GPT-2s in their stack
  all used random orders, so it was also a new view.
- *We missed this* [ours]: our two orders were random. Burnout, our strongest column, came 22nd of 27 in one and first in the other.
- Other small language models (GPT-2 Medium, OPT, Pythia, GPT-Neo) added under 0.1e-5 after ten GPT-2 Smalls.

**91st** ([Subodh Dahal's notebook](https://www.kaggle.com/code/subodhdahal/s6e12-only-my-own-models-lb-0-83905), private 0.83896, CV 0.83791):
**all own models, one RTX 3060 Ti.** Their stack of own models beat ours of 447. [reported]
- What the stack loses without each family: GPT-2 10.1e-5, **transformer pretrained without labels 7.0e-5**, small generative
  transformers 5.9e-5, XGBoost started from a linear model 2.4e-5, all other trees and RealMLP about 0.
- The pretrained transformer: 100 epochs filling in hidden values and spotting swapped ones on train and test, then 4 epochs on the
  label. Adding test rows labelled with other models' averaged predictions: 0.83707 → 0.83729.
- Splitting income where GPT-2 splits it gave XGBoost +9e-5.
- Averaging a stack of 21 chosen models with one of all 134: public +8e-5.

## 22nd place: what was different and why it worked

[Alen Sheriyazdanov's writeup](https://www.kaggle.com/competitions/playground-series-s6e12/writeups/22nd-3524-place-solution-pure-5-fold-cv-zero),
private 0.83908, 17e-5 above us. Same folds, same public predictions, GPT-2s and a logistic stack, like ours.

| step | private | gain |
|---|---|---|
| our final, for comparison | 0.83891 | |
| their stack with their own GPT-2 Medium and a GPT-2 Small in another column order | 0.83894 | +3e-5 |
| better stacking method, more public models | 0.83896 | +2e-5 |
| two neural nets that start from a GAM | 0.83899 | +3e-5 |
| **50/50 blend with someone else's stacks** | **0.83908** | **+9e-5** |

Steps of 2-3e-5 are small enough to be partly luck.

1. **Blending two separately built stacks** (about half the gap).
   - *What:* the average ranking of their own stack and five public stacks by anshumansingh001, which contained model types
     they lacked (graph networks, nearest-neighbour metrics, TabICL, TabPFN). CV +6.8e-5 over their own stack.
   - *Why* [guess]: two strong stacks with different models make different mistakes, and averaging cancels some of them.
   - *Blending alone isn't enough* [ours]: averaging our two final stacks gains only +1.6e-5 CV. They share the same
     models (rank correlation 0.9994).
2. **Neural nets that start from a GAM** (TabM and a PLR/SwiGLU residual MLP).
   - *What:* a GAM (one smooth curve per feature) predicts first; the net learns only what it missed. The two nets added
     +4.2e-5 CV to the stack.
   - *Why* [guess]: the target is almost additive, so the GAM gets the easy part right and the net spends its capacity on the
     rest. Same idea as our `glm_boost_xgb`, which we never tried with a net.
3. **Stacking on what is left over.**
   - *What:* start from a strong public stack and fit corrections on top: half logistic regression, half XGBoost with depth 2
     and very strong regularization.
   - *Why* [guess]: the starting stack is already close, so small, heavily penalized corrections overfit less.
4. **Averaging near-copies into one column per family** before stacking (for example 11 tree models into one).
   - *Why* [guess]: it cuts noise and stops a big family from dominating.

**Not an advantage over us:** negative stack weights and converting probabilities to logits before standardizing. We already did both.

**Read their CV with care.** Their CV lead over us was 28e-5, but the private lead only 17e-5. They picked the best 5 of 62 outside
stacks on the same rows they scored, which probably flatters CV.

## Experiments to try, in this order

### Start of a competition
- [ ] **Fix one split on day one:** `StratifiedKFold(5, shuffle=True, random_state=42)`. Public predictions on the same split can
      then go straight into the stack. [ours]
- [ ] **Measure how additive the target is:** compare LightGBM with 2, 4, 8 and 31 leaves. If 2-4 leaves win, use shallow trees
      and skip hand-made interactions. If bigger trees win, do the opposite. [ours]
- [ ] **Check train against test** with adversarial validation. Near 0.50 means CV can be trusted. [ours]

### If the data is synthetic and the original is available
- [ ] **Look for the generator's fingerprints** (about a minute to run) [ours]:
      1. Slope of log share (synthetic) on log share (original). Near 1.43 points to GReaT at temperature 0.7.
      2. Is the label share unchanged? Then the label was probably written first.
      3. Does the chance that a new number appears depend on how GPT-2 cuts it into tokens?
- [ ] **If they match, train a copy of the generator** on the original rows only, and score each row with log P(row | Yes) -
      log P(row | No), averaged over many column orders. Needs no labels. +20e-5 private for 6th place, the biggest late gain in any
      solution read so far. 4th and 9th place built copies too. **Try this first.** [reported]
- [ ] **Use the copy's score as a starting point, not just one more column:** as the prior of a Gaussian process (6th place), or
      as the starting score of boosted trees or a regression (our variant, untested). As a plain stack column it gave 91st place only about 3e-5. [reported + guess]
- [ ] **Check which base model it was:** count how often real values fall outside the copy's 50 likeliest tokens, for each
      candidate, and test the method on rows you generated yourself (9th place). [reported]
- [ ] **Let the copy write millions of extra rows** and pretrain small transformers on them (4th place). Needs a lot of GPU time. [reported]
- [ ] **Split numbers where GPT-2 splits them** for target encoding: +9e-5 for 91st place's XGBoost. Cheap. [reported]

### Single models
- [ ] **Per-value target encoding**, including decimal digits and value counts: +45e-5, 5/5 folds. Works when a synthetic
      dataset gives each exact value its own rate. [ours]
- [ ] **Several smoothing strengths for each encoding.** Helped our logistic regression (+18e-5), not our boosted trees [ours]. A
      clear gain as extra stack members in S6E11 [reported].
- [ ] **Trees that start from a logistic regression's logit** (`glm_boost_xgb`): +150e-5 over the regression. Best or nearly best
      single model in both S6E11 and S6E12. Compute the starting score out of fold. Start from a *simple* regression: starting
      from a stronger one ended about 30e-5 lower. [ours]
- [ ] **Neural net that starts from a GAM or GLM.** Not tried by us; the most promising new single model. [reported]
- [ ] **Generative transformer:** learn to write the row given the label, score = log P(row | Yes) - log P(row | No). +20e-5 to
      our stack, the biggest gain from any one model type. [ours]
- [ ] **GPT-2 reading the row as text** (`gen_gpt2.py`): label first, pretrain on the original data, one fixed column order.
      Putting the label first matters most (+92e-5). [ours]
- [ ] **The same model in a second column order.** Adds more than another seed. [ours]
- [ ] **Strongest columns last, in a fixed order:** 3.4 times the stack gain of a random order (76th place). Costs nothing extra; the
      first change to make to `gen_gpt2.py`. [reported]
- [ ] **Train GPT-2 longer with dropout and a new random column order per row,** average 8+ orders and several runs (19th place).
      Shorten the column names to one token first; it cuts the text by about two thirds. [reported]
- [ ] **A larger GPT-2** (Medium, 355M). Low priority: under 0.1e-5 once 76th place had ten GPT-2 Smalls. [reported]
- [ ] **Self-supervised transformer:** learn to fill in hidden values on train *and* test rows, then train on the label. The
      biggest single stack gain for S6E11's 2nd place (+7e-5), and useless without the first step. **Mixed results in S6E12:** worth 7e-5 to
      91st place, nothing for 6th, +1.5e-5 at most for 273rd. 91st trained 15 runs and added test rows with soft labels. Test on one
      fold first. Not tried by us. [reported]
- [ ] **Token neural net with very few epochs and 3 seeds averaged:** 1 epoch beat 2; averaging gave +30e-5. [ours]

### Stacking
- [ ] **Logistic regression on standardized logits, negative weights allowed.** Convert probabilities to logits *first*. [ours]
- [ ] **Use every model with strong regularization** instead of picking a few, with `C` chosen inside the folds: +9e-5 over our 8
      picked models. [ours]
- [ ] **Group-average columns:** average each family of near-copies. +2.1e-5 in S6E11 when added next to the single models. [reported]
- [ ] **A stronger penalty for groups of similar models.** [reported]
- [ ] **Shallow XGBoost (depth 2) on top of the stack's logit**, averaged with the logistic stack. [reported]
- [ ] **Build two stacks from different models, then blend them.** Check their rank correlation first: at 0.9994 there was little
      to gain. Worth about +10e-5 private for 22nd and 36th place. [ours + reported]
- [ ] **Add only the new part of a late model** (19th place), fitted on the scored rows themselves to avoid the leak. [reported]
- [ ] **A second kind of stacker:** forward selection repeated over 16 seeds, blended 35/65 with the logistic stack (S6E11 2nd
      place). [reported]

### Last week
- [ ] **Leave out 10-fold public predictions** from a 5-fold stack: they have seen some held-out labels (9th place). vedant26s
      published a [test for spotting them](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/767798). [ours + reported]
- [ ] **Search for new public predictions every day until the end.** We stopped on December 27; the files behind 22nd place's
      biggest gain were last updated on December 30. Probably our most fixable miss.
- [ ] **Check each source on its own before trusting it.** amanatar's bank raised CV by 16e-5 and *lowered* the private score by 4e-5.
      Warning sign: many weak, similar models with large weights that cancel out. [ours]
- [ ] **Leave out public models boosted on other models' out-of-fold scores,** unless those scores were remade inside each training
      fold. They leak the label: CV up, leaderboard down. [reported]
- [ ] **Submit the best CV and the best public score** as the two finals. This time the best CV won.

## Closed here, worth another try elsewhere

These failed or added nothing in S6E12, mostly for reasons specific to this data. Full results in CLOSED_IDEAS.md.

| idea | what happened here | try it when |
|---|---|---|
| Ratios, domain features, category combinations | made trees worse | bigger trees beat 2-4 leaves, so interactions exist |
| Original dataset as extra rows or features | no gain, worse with more weight (it also hurt in S6E11) | train is small, or its labels follow the same rule as the original's. It helped Chris Deotte in S6E3. **First use it to copy the generator (6th place)** |
| Pretraining on the original dataset | part of the GPT-2 recipe that worked, not tested separately | any language or generative model |
| Nearest-neighbour features | 0.829 alone, nothing on top of boosting | rows cluster, or learned embeddings give a better distance |
| RealMLP / TabM on raw inputs | weaker than our token net, no stack gain | started from a GAM or GLM, as 22nd place did with TabM |
| TabPFN and similar | public versions 0.832-0.835, no stack gain | small data, or with a GLM prediction as an extra feature (a tiny gain in S6E11) |
| TabPFN on all positives + a tenth of the negatives, 10 subsets averaged | pointless at 17.8% positives | positives are rare (S6E11 had 1.67%) |
| Logistic regression on all feature pairs | strong alone (0.83612), +1e-5 to the stack | there are real pair effects |
| Random-walk GLM (neighbouring values share strength) | strongest GLM we saw (0.83672), nothing new for the stack | you need a good single model, or values are ordered with few rows each |
| Transformer trained on four column orders | our best transformer alone (0.83713), no gain on 445 models | there are few public predictions to stack |
| Weighting each column's score in a generative model | +24 to +38e-5 alone, no stack gain | same; cheap to do |
| Yes/No loss next to the generative loss | +17e-5 alone, +30e-5 with its second score averaged in (one fold) | same |
| Empirical-Bayes smoothing | +17e-5 for the logistic regression, no gain for trees | the final model is a regression on encodings |
| Dropping weak features | no gain, but 20 pure-noise columns cost 11e-5 | there are many junk columns |
| Refitting on all rows | tiny, inside public noise | train is small, so 25% more rows matter |

**Don't bother again:** inferring test labels from public scores (public up, private down in all 10 replays by vedant26s), plain
averages of all models, and long tuning runs on one LightGBM.

## Testing habits that paid off

- **Write the pass rule before running.** Ours: +3e-5 and 4/5 folds up on each of three splits.
- **Judge a model by what it adds to the stack,** not by its own score.
- **Test new models as a batch too.** One at a time, each looked useless; together they gained. [ours]
- **Compare with a near-copy** of a model already in the stack. A copy alone can read about +0.7e-5 in S6E11. [reported]
- **Add controls:** pure-noise columns and planted signals show what a test can and can't detect. [ours]
- **Test on one fold first** for expensive models, and stop there if it fails. [ours]
- **Watch the gap between public score and CV.** 6th place's stayed between 99 and 107e-5 for seven files, so CV could be trusted; a
  file whose gap suddenly shrinks (amanatar's: 89e-5 against our usual 113) probably has inflated CV. [ours + reported]
- **When everything stops helping, ask how the data was made** instead of adding more models of the same kind.
- **Only trust the public score for big differences.** An outside stack scored 0.83923 public and 0.83903 private. [reported]
- **Compare CV only with your own CV.** Other teams' numbers can include selection on the scored rows.

## Solutions to learn from

- [x] [S6E12 6th place](https://www.kaggle.com/competitions/playground-series-s6e12/writeups/my-first-top-10-6th-place-s6e12) (above)
- [x] [S6E12 22nd place](https://www.kaggle.com/competitions/playground-series-s6e12/writeups/22nd-3524-place-solution-pure-5-fold-cv-zero) (above)
- [x] [S6E11 2nd place](https://www.kaggle.com/competitions/playground-series-s6e11/discussion/763609) (self-supervised transformer,
      two stackers, copy control)
- [x] [S6E12 9th](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/775403), [19th](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/775389), [26th](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/775406), [36th](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/775409), [47th](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/775394), [76th](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/775412),
      [91st](https://www.kaggle.com/code/subodhdahal/s6e12-only-my-own-models-lb-0-83905) (above)
- [x] [S6E12 273rd](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/775364): honest checks, and a strong model (0.83693) that added nothing
- [ ] [S6E12 4th](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/775199): short version read, full notebook promised
- [ ] S6E12 1st (Ian Tomb), 2nd (Sigma), 3rd (Disciples of Fisher): nothing posted as of 2027-01-01 05:00 UTC
- [ ] [Chris Deotte's playground solutions](https://github.com/cdeotte/kaggle-playground-solutions): see also PLAN.md
