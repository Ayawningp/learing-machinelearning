"""Do many tiny column-pair effects add up to something the stack misses? All 351 pairs fitted jointly.

Correction = sum over pairs of one effect per cell, ridge-shrunk together, fitted to what stack_wide_v2 gets wrong (one
Newton step of a logistic regression with the stack's logit as offset; conjugate gradients on the GPU). Trained and
scored inside each fold, as in feature_probe.py, because no base model saw that fold's labels.

The same fit runs on simulated labels drawn from the stack's own probabilities: `none` has no pair effects (chance), and
`planted` adds small random effects on all pairs, sized so that knowing them exactly would be worth 3, 10 or 30e-5 AUC.

`within` is the honest test for the real labels, but it learns from only 112k rows. `4 folds` learns from 560k rows, close to
what a submission could use. It is shown for the simulated labels only: for the real ones it is biased (the base models
behind the training rows saw the scored fold's labels).

Usage: python pair_probe.py     about 3 minutes on the GPU
"""
import time
from itertools import combinations

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold

from common import DATA, OOF_DIR, TARGET

T0, DEV = time.time(), 'cuda'
RIDGE, BINS = [16000, 64000, 128000, 256000, 512000], [8, 30]
tr = pd.read_csv(DATA / 'train.csv')
F = [c for c in tr.columns if c not in ('id', TARGET)]
y, n = (tr[TARGET] == 'Yes').to_numpy().astype(float), len(tr)
fold = tr[['id']].merge(pd.read_csv(DATA / 'folds.csv'), on='id', how='left', validate='1:1').fold.to_numpy()
start = pd.read_csv(OOF_DIR / 'stack_wide_v2.csv').set_index('id')[TARGET].reindex(tr.id).to_numpy()
p = 1 / (1 + np.exp(-start)); w = p * (1 - p)
part = np.empty(n, int)
for k in range(5):
    rows = np.flatnonzero(fold == k)
    for i, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=1).split(rows, y[rows])):
        part[rows[v]] = k * 5 + i


def auc(t, s):
    r, m = rankdata(s), t.sum()
    return (r[t > 0].sum() - m * (m + 1) / 2) / (m * (len(t) - m))


def cells(bins):
    """rows x 351 cell numbers, and how many cells there are"""
    col = {}
    for c in F:
        v = pd.factorize(tr[c], sort=True)[0]
        col[c] = v if v.max() < bins or tr[c].dtype.kind not in 'if' else pd.qcut(tr[c], bins, labels=False, duplicates='drop').to_numpy()
    out, at = np.empty((n, len(F) * (len(F) - 1) // 2), np.int32), 0
    for j, (a, b) in enumerate(combinations(F, 2)):
        u = np.unique(col[a].astype(np.int64) * 1000 + col[b], return_inverse=True)[1]
        out[:, j] = u + at; at += u.max() + 1
    return torch.tensor(out, device=DEV), at


grid = {b: cells(b) for b in BINS}
rng = np.random.default_rng(0)
labels, kind, oracle = [y], ['real'], [np.nan]
for _ in range(6):
    labels.append((rng.random(n) < p).astype(float)); kind.append('none'); oracle.append(0.0)
g, size = grid[8]
for target in (3e-5, 10e-5, 30e-5):
    for _ in range(3):
        d = torch.tensor(rng.standard_normal(size), device=DEV, dtype=torch.float32)[g].sum(1).cpu().numpy().astype(float)
        d = (d - d.mean()) / d.std(); u = rng.random(n); lo, hi = 0.0, 0.3
        for _ in range(12):
            m = (lo + hi) / 2; t = (u < 1 / (1 + np.exp(-start - m * d))).astype(float)
            lo, hi = (m, hi) if auc(t, start + m * d) - auc(t, start) < target else (lo, m)
        labels.append(t); kind.append(f'planted {target * 1e5:.0f}'); oracle.append(auc(t, start + m * d) - auc(t, start))
Y = np.column_stack(labels); R = Y.shape[1]
res, W = torch.tensor(Y - p[:, None], device=DEV, dtype=torch.float32), torch.tensor(w, device=DEV, dtype=torch.float32)
print(f"{R} label sets ready, cells {[grid[b][1] for b in BINS]}  [{time.time() - T0:.0f}s]", flush=True)


def fwd(ix, B):
    return torch.cat([B[c.long()].sum(1) for c in ix.split(8192)])


def back(ix, V, size):
    out = torch.zeros(size, V.shape[1], device=DEV)
    for c, v in zip(ix.split(8192), V.split(8192)):
        out.index_add_(0, c.long().ravel(), v[:, None].expand(-1, c.shape[1], -1).reshape(-1, V.shape[1]))
    return out


def ridge(ix, r, wt, lam, size, tol=1e-3):
    b, q = torch.zeros(size, R, device=DEV), back(ix, r, size); s, rs = q.clone(), (q * q).sum(0); first = rs.clone()
    for it in range(60):
        h = back(ix, fwd(ix, s) * wt[:, None], size) + lam * s
        a = rs / (s * h).sum(0); b += a * s; q -= a * h; new = (q * q).sum(0)
        if (new / first).max().sqrt() < tol:
            return b
        s = q + new / rs * s; rs = new
    raise RuntimeError('not converged')


base = np.array([[auc(Y[fold == k, j], start[fold == k]) for k in range(5)] for j in range(R)])
gains = {}
for scheme, parts in (('within', 25), ('4 folds', 5)):
    print(f"\n{scheme}: mean gain in e-5 AUC (range over label sets)")
    for bins in BINS:
        ix, size = grid[bins]
        for lam in RIDGE:
            P = torch.zeros(n, R, device=DEV)
            for q in range(parts):
                train, test = ((fold == q // 5) & (part != q), part == q) if parts == 25 else (fold != q, fold == q)
                a, v = (torch.tensor(np.flatnonzero(m), device=DEV) for m in (train, test))
                P[v] = fwd(ix[v], ridge(ix[a], res[a], W[a], lam, size))
            P = P.cpu().numpy().astype(float)
            G = np.array([[auc(Y[fold == k, j], start[fold == k] + P[fold == k, j]) for k in range(5)] for j in range(R)]) - base
            gains[scheme, bins, lam] = G * 1e5
            m = pd.Series(G.mean(1) * 1e5).groupby(kind, sort=False).agg(['mean', 'min', 'max'])
            real = f"real {m.loc['real', 'mean']:+6.2f} ({(G[0] > 0).sum()}/5 up) | " if parts == 25 else ''
            print(f"{bins:2d} bins, ridge {lam:6d}: {real}"
                  + ' | '.join(f"{i} {r['mean']:+.1f} ({r['min']:+.1f}..{r['max']:+.1f})" for i, r in m.iloc[1:].iterrows())
                  + f"  [{time.time() - T0:.0f}s]", flush=True)
    best = np.stack([g.mean(1) for k, g in gains.items() if k[0] == scheme]).max(0)
    print("best setting of each label set (flattering in the same way for all):")
    for k in dict.fromkeys(kind):
        if k != 'real' or parts == 25:
            print(f"  {k:12s} {np.round(best[[i for i, c in enumerate(kind) if c == k]], 2).tolist()}")
