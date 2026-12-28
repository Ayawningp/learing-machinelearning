"""Does the effect of work mode depend on tenure? A direct test of three interactions.

  work mode x tenure band              years_at_company in 0-1, 1-2, 2-5, 5-10, 10+
  work mode x years at company         20 equal-sized groups of the same column
  work mode x years since promotion    20 groups; stands in for "years in current role", which the data does not have

1. table    attrition per band and mode
2. LR test  logistic regression with both main effects, with and without the interaction; once on the columns alone and
            once on top of the stack's out-of-fold logit (is there anything the stack misses?)
3. stack    correction per cell on top of the stack, learned and scored inside each fold as in feature_probe.py, against
            the same procedure on labels simulated from the stack's own probabilities. `ceiling` fits and scores on the
            same rows, so it flatters the interaction: a rough upper limit on what it could be worth
4. model    LightGBM on the raw columns with and without the interaction as extra columns, on the shared folds;
            `shuffled` permutes the tenure used in the extra columns (chance)

Usage: python work_mode_probe.py [STACK]     default stack_wide_v5; CPU only, a few minutes
"""
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import chi2, rankdata
from sklearn.model_selection import StratifiedKFold

from common import DATA, OOF_DIR, TARGET

T0 = time.time()
tr = pd.read_csv(DATA / 'train.csv')
y, n = (tr[TARGET] == 'Yes').to_numpy().astype(float), len(tr)
fold = tr[['id']].merge(pd.read_csv(DATA / 'folds.csv'), on='id', how='left', validate='1:1').fold.to_numpy()
start = pd.read_csv(OOF_DIR / f"{sys.argv[1] if len(sys.argv) > 1 else 'stack_wide_v5'}.csv").set_index('id')[TARGET].reindex(tr.id).to_numpy()
assert np.isfinite(start).all()
if start.min() >= 0 and start.max() <= 1:
    start = np.log(start / (1 - start))
p = 1 / (1 + np.exp(-start)); w = p * (1 - p)
MODES = ['Onsite', 'Hybrid', 'Remote']
mode = tr.work_mode.map({m: i for i, m in enumerate(MODES)}).to_numpy()
BAND = ['0-1', '1-2', '2-5', '5-10', '10+']
band = lambda c: np.digitize(tr[c], [1, 2, 5, 10])
groups = lambda c: pd.qcut(tr[c], 20, labels=False, duplicates='drop').to_numpy()
TESTS = {'tenure bands': band('years_at_company'), 'years at company': groups('years_at_company'),
         'years since promotion': groups('years_since_promotion')}


def auc(t, s):
    r, m = rankdata(s), t.sum()
    return (r[t > 0].sum() - m * (m + 1) / 2) / (m * (len(t) - m))


fold_aucs = lambda t, s: np.array([auc(t[fold == k], s[fold == k]) for k in range(5)])
print(f"{n} rows, stack AUC {auc(y, start):.6f}\n\n1. attrition in % (standard error), by years at company")
b = TESTS['tenure bands']
for i, name in enumerate(BAND):
    cell = [y[(b == i) & (mode == m)] for m in range(3)]; q = [c.mean() for c in cell]; odds = [v / (1 - v) for v in q]
    print(f"{name:>5s}: " + '  '.join(f"{m} {100 * v:5.2f} ({100 * np.sqrt(v * (1 - v) / len(c)):.2f}, n={len(c)})" for m, v, c in zip(MODES, q, cell))
          + f"  odds ratio Remote/Onsite {odds[2] / odds[0]:.3f}, Hybrid/Onsite {odds[1] / odds[0]:.3f}")


def fit(X, offset):
    """logistic regression by Newton steps -> maximum log-likelihood, fitted logit"""
    B = np.zeros(X.shape[1])
    for _ in range(30):
        s = offset + X @ B; q = 1 / (1 + np.exp(-s)); g = X.T @ (y - q)
        d = np.linalg.solve((X * (q * (1 - q))[:, None]).T @ X, g); B += d
        if np.abs(d).max() < 1e-8:
            s = offset + X @ B
            return (y * s - np.logaddexp(0, s)).sum(), s
    raise RuntimeError('not converged')


print("\n2. likelihood-ratio test of the interaction")
for name, t in TESTS.items():
    k = t.max() + 1; one = np.ones((n, 1))
    main = np.hstack([one, np.eye(3)[mode][:, 1:], np.eye(k)[t][:, 1:]])
    cross = (np.eye(3)[mode][:, 1:, None] * np.eye(k)[t][:, None, 1:]).reshape(n, -1)
    for label, off in (('columns alone', np.zeros(n)), ('on top of the stack', start)):
        (l0, s0), (l1, s1) = fit(main, off), fit(np.hstack([main, cross]), off); x, df = 2 * (l1 - l0), cross.shape[1]
        print(f"{name:22s} {label:20s} chi2 {x:6.1f} on {df} df, p = {chi2.sf(x, df):.3f}"
              + (f"; ceiling {1e5 * (auc(y, s1) - auc(y, s0)):+.2f}e-5 AUC" if off is start else ''), flush=True)

part = np.empty(n, int)
for k in range(5):
    rows = np.flatnonzero(fold == k)
    for i, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=1).split(rows, y[rows])):
        part[rows[v]] = k * 5 + i


def cells(key, lam, res):
    m = key.max() + 1; f25 = key * 25 + part
    R, W = np.bincount(f25, res, m * 25).reshape(m, 5, 5), np.bincount(f25, w, m * 25).reshape(m, 5, 5)
    return ((R.sum(2, keepdims=True) - R) / (W.sum(2, keepdims=True) - W + lam)).reshape(m, 25)[key, part]


print("\n3. gain on the stack in e-5 AUC, mean of the 5 folds (our rule needs +3.0)")
rng = np.random.default_rng(0); SIMS = [(rng.random(n) < p).astype(float) for _ in range(10)]
base = [fold_aucs(t, start) for t in [y] + SIMS]
for name, t in TESTS.items():
    key = (t * 3 + mode).astype(np.int64)
    for lam in (300, 3000):
        G = [1e5 * (fold_aucs(lab, start + cells(key, lam, lab - p)) - b0) for lab, b0 in zip([y] + SIMS, base)]
        null = [g.mean() for g in G[1:]]
        print(f"{name:22s} shrink {lam:4d}: real {G[0].mean():+.2f} ({(G[0] > 0).sum()}/5 up); "
              f"chance {np.mean(null):+.2f} ({min(null):+.2f}..{max(null):+.2f})  [{time.time() - T0:.0f}s]", flush=True)

print("\n4. LightGBM on the raw columns, 5 shared folds")
F = [c for c in tr.columns if c not in ('id', TARGET)]
raw = pd.DataFrame({c: tr[c] if tr[c].dtype.kind in 'fi' else pd.factorize(tr[c], sort=True)[0] for c in F}).astype(np.float32)
CATS = [c for c in F if tr[c].dtype.kind not in 'fib']


def extra(t, value):
    """the cell as a category, plus the years in one column per work mode (missing for the others)"""
    d = pd.DataFrame({'cell': (t * 3 + mode).astype(np.float32)})
    for m, name in enumerate(MODES):
        d[f'years_{name}'] = np.where(mode == m, value, np.nan).astype(np.float32)
    return d


def model(X):
    o = np.empty(n); cats = CATS + (['cell'] if 'cell' in X else [])
    prm = dict(objective='binary', learning_rate=0.05, num_leaves=8, min_data_in_leaf=100, feature_fraction=0.6, bagging_fraction=0.8,
               bagging_freq=1, lambda_l2=5, cat_smooth=50, verbose=-1, seed=0, num_threads=8)
    for k in range(5):
        a, v = fold != k, fold == k
        o[v] = lgb.train(prm, lgb.Dataset(X[a], y[a], categorical_feature=cats), 800).predict(X[v], raw_score=True)
    return fold_aucs(y, o)


A0 = model(raw); print(f"raw columns: mean fold AUC {A0.mean():.6f}  [{time.time() - T0:.0f}s]", flush=True)
s = rng.permutation(n)
for name, t, c in (('tenure bands', TESTS['tenure bands'], 'years_at_company'), ('years at company', TESTS['years at company'], 'years_at_company'),
                   ('years since promotion', TESTS['years since promotion'], 'years_since_promotion'), ('shuffled', TESTS['years at company'][s], None)):
    v = tr[c].to_numpy() if c else tr.years_at_company.to_numpy()[s]
    e = 1e5 * (model(pd.concat([raw, extra(t, v)], axis=1)) - A0)
    print(f"+ {name:22s}: {e.mean():+6.1f}e-5, {(e > 0).sum()}/5 folds up ({' '.join(f'{x:+.1f}' for x in e)})  [{time.time() - T0:.0f}s]", flush=True)
