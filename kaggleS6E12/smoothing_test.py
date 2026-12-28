"""Does tuning the smoothing of the target encodings help? glm_te and glm_boost_xgb with different smoothing weights.

encoding of a value = (leavers + weight * average rate) / (rows + weight); so far the weight was 20 for all 63 keys

  fixed20      as in GLM_Boosted_Trees.ipynb
  global       one tuned weight for all keys
  family       one per family: exact numbers, exact categories, decimal digits, integer parts, income chunks, column pairs
  feature      one per key
  bayes        one per key by empirical Bayes: the weight that makes the counts most likely if the values' true rates follow a
               beta distribution around the average (beta-binomial maximum likelihood)
  multi        three encodings per key (bayes, 10 and 100), as in udaken10's S6E9 notebook; the model picks
Tuned weights minimize the log loss of the encodings on held-out inner parts of the fold's training rows (another split than the
one used for encoding). Validation rows are never used, except for the number of trees, as in the original model.

Usage: python smoothing_test.py [--folds 0] [--seeds 42]     cached in data/smoothing/, prints the tables at the end
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize_scalar
from scipy.special import betaln
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from common import DATA, load_data
from features import JOINT_PAIRS, TEFeatures
from xgb_blocks import boost

warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser()
ap.add_argument('--folds', type=int, nargs='+', default=list(range(5))); ap.add_argument('--seeds', type=int, nargs='+', default=[42, 1, 2])
args = ap.parse_args()
OUT = DATA / 'smoothing'; OUT.mkdir(exist_ok=True)
T0 = time.time(); log = lambda *m: print(f"[{time.time() - T0:5.0f}s]", *m, flush=True)
GRID = np.array([0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000])
VARIANTS = ['fixed20', 'global', 'family', 'feature', 'bayes', 'multi']
SWEEP = [1, 5, 100, 500, 2000]                                       # one fixed weight for all keys, glm_te only
train, test, y, features, cats = load_data(); folds = train.fold.to_numpy()
fe = TEFeatures(train, test, features, cats, y, pairs=JOINT_PAIRS); KEYS = fe.key_names
onehot = pd.get_dummies(train[cats].astype(str), dtype=np.float32).to_numpy()
FAMILY = np.array([{'v': 'category' if k[2:] in cats else 'number', 'd': 'digit', 'i': 'integer', 'j': 'pair'}.get(k.split('_')[0], 'income') for k in KEYS])


def tune(a):
    """held-out log loss, keys x GRID, and the empirical-Bayes weights; both from the training rows `a` only"""
    ya, loss, eb = y[a].astype(float), np.zeros((len(KEYS), len(GRID))), []
    inner = list(StratifiedKFold(5, shuffle=True, random_state=7).split(a, ya))
    part = np.empty(len(a), int)
    for i, (_, o) in enumerate(inner):
        part[o] = i
    for j in range(len(KEYS)):
        m = fe.ncat[j]; q = fe.codes[a, j].astype(np.int64) * 5 + part
        S, N = np.bincount(q, ya, m * 5).reshape(m, 5), np.bincount(q, minlength=m * 5).reshape(m, 5).astype(float); s, n = S.sum(1), N.sum(1)
        for g, w in enumerate(GRID):
            Sa, Na = s[:, None] - S, n[:, None] - N; r = np.clip((Sa + w * Sa.sum(0) / Na.sum(0)) / (Na + w), 1e-6, 1 - 1e-6)
            loss[j, g] = -(S * np.log(r) + (N - S) * np.log(1 - r)).sum()
        p = ya.mean(); like = lambda t: -(betaln(s + np.exp(t) * p, n - s + np.exp(t) * (1 - p)) - betaln(np.exp(t) * p, np.exp(t) * (1 - p))).sum()
        eb.append(np.exp(minimize_scalar(like, bounds=(np.log(0.5), np.log(1e5)), method='bounded').x))
    return loss, np.array(eb)


def matrices(k, weights):
    """training and validation inputs for a list of weights (one number or one per key); more than one: extra encodings"""
    out = None
    for i, w in enumerate(weights):
        fe.smooth = w; A, V, _ = fe.fold(k, folds, digits=i == 0, counts=i == 0)
        if i:
            te = [c for c in A if c.startswith('te_')]; A, V = (X[te].add_suffix(f'__{i}') for X in (A, V))
        out = [A, V] if out is None else [pd.concat([p, q], axis=1) for p, q in zip(out, (A, V))]
    return out


def glm(A, V, a, b):
    te = [c for c in A if c.startswith('te_')]
    lo = lambda X: np.log((q := np.clip(X[te].to_numpy(), 1e-6, 1 - 1e-6)) / (1 - q))
    sc = StandardScaler().fit(lo(A)); G = [np.hstack([sc.transform(lo(X)), onehot[i]]).astype(np.float32) for X, i in ((A, a), (V, b))]
    m = LogisticRegression(C=0.3, solver='newton-cholesky', max_iter=200, tol=1e-7).fit(G[0], y[a])
    return m.decision_function(G[0]), m.decision_function(G[1])


for k in args.folds:
    path = lambda v, s: OUT / f'{v}_{s}_fold{k}.npz'
    if all(path(v, s).exists() for v in VARIANTS for s in ['glm'] + args.seeds) and all(path(f'w{w}', 'glm').exists() for w in SWEEP):
        continue
    a, b = np.flatnonzero(folds != k), np.flatnonzero(folds == k); loss, eb = tune(a)
    fam = np.empty(len(KEYS))
    for f in np.unique(FAMILY):
        fam[FAMILY == f] = GRID[loss[FAMILY == f].sum(0).argmin()]
    W = {'fixed20': [20.0], 'global': [GRID[loss.sum(0).argmin()]], 'family': [fam], 'feature': [GRID[loss.argmin(1)]], 'bayes': [eb], 'multi': [eb, 10.0, 100.0]}
    np.savez(OUT / f'weights_fold{k}.npz', loss=loss, bayes=eb, family=fam, feature=W['feature'][0], globl=W['global'][0])
    log(f"fold {k}: global {W['global'][0]:g}; families {({f: float(fam[FAMILY == f][0]) for f in np.unique(FAMILY)})}")
    for w in SWEEP:
        A, V = matrices(k, [float(w)]); z = glm(A, V, a, b)[1]; np.savez(path(f'w{w}', 'glm'), idx=b, oof=z)
    for v in VARIANTS:
        t = time.time(); A, V = matrices(k, W[v]); za, zv = glm(A, V, a, b); np.savez(path(v, 'glm'), idx=b, oof=zv); r = []
        D = xgb.QuantileDMatrix(A, y[a], enable_categorical=True); E = xgb.QuantileDMatrix(V, y[b], enable_categorical=True, ref=D)
        for s in args.seeds:
            if not path(v, s).exists():
                o, trees, _ = boost(D, E, za, zv, y[b], s); np.savez(path(v, s), idx=b, oof=o, trees=trees)
            r.append(roc_auc_score(y[b], np.load(path(v, s))['oof']))
        log(f"  {v:8s} glm {roc_auc_score(y[b], zv):.6f}, xgb {' '.join(f'{q:.6f}' for q in r)}  ({time.time() - t:.0f}s)")

print("\nchosen weights over the folds (rows per value: median over the key's values)")
Q = [np.load(OUT / f'weights_fold{k}.npz') for k in args.folds]
for j in sorted(range(len(KEYS)), key=lambda j: -np.ptp(Q[0]['loss'][j]))[:16]:
    print(f"{KEYS[j]:45s} {FAMILY[j]:8s} {fe.ncat[j]:5d} values, {np.median(np.bincount(fe.codes[:fe.n, j])):7.0f} rows; feature {[float(q['feature'][j]) for q in Q]}; bayes {[round(float(q['bayes'][j])) for q in Q]}")
auc = lambda v, s: np.array([roc_auc_score(y[(q := np.load(OUT / f'{v}_{s}_fold{k}.npz'))['idx']], q['oof']) for k in args.folds])
show = lambda e: f"{e.mean():+5.1f} ({(e > 0).sum()}/{len(e)} folds up: {' '.join(f'{x:+.1f}' for x in e)})"
g0 = auc('fixed20', 'glm'); x0 = np.array([auc('fixed20', s) for s in args.seeds])
print(f"\nchange against fixed20 in e-5 AUC; fixed20: glm_te {g0.mean():.6f}, glm_boost_xgb {x0.mean():.6f}")
for w in SWEEP:
    print(f"all keys {w:5d}: glm {show(1e5 * (auc(f'w{w}', 'glm') - g0))}")
for v in VARIANTS[1:]:
    x = 1e5 * (np.array([auc(v, s) for s in args.seeds]) - x0)
    print(f"{v:8s}: glm {show(1e5 * (auc(v, 'glm') - g0))} | xgb {show(x.mean(0))}, by seed {' '.join(f'{q:+.1f}' for q in x.mean(1))}")
