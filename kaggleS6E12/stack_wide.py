"""Wide stack: strongly regularized logistic regression on every 5-fold member of the pool, against the 8-member stack.

Why: all 139 members at C=0.01 scored 0.83765 vs 0.83753 for the 8 picked ones, and discussion 770507 found the same
(everything beats picking, once C is re-tuned inside the folds).

Candidates (columns of data/public_pool.npz; all are standardized logits):
  sel8      the submitted stack's 8 members, C=0.1. They were picked on all rows, so this score flatters sel8.
  wide      every member (10-fold ones left out: they inflate CV, see NOT_5FOLD)
  wide999   same, keeping only the strongest of any group correlated above 0.999 (are near-copies faking the gain?)
C for the wide stacks is chosen inside each outer fold, so it is part of what is scored. Everything is repeated on two
more splits of the stacker's rows (seeds 43, 44).

Rule, fixed before the first real run: submit a wide stack only if it beats sel8 by at least 3e-5 with 4 of 5 folds up
on every split. wide999 is a robustness check; `wide` is the file to submit.

Speed: every (training folds, C) fit is solved in one batch. The Hessian is computed once per fold, near the solution,
and reused as the Newton matrix for all fits; only the gradient is recomputed, exactly, so the fits converge to the
true optimum.

With --pool public_pool_v2.npz (from pool_add.py: old members first, then new ones) the comparison is instead the old
wide stack against old + new, with the same rule, and the output is named after the pool (stack_wide_v2.csv).
pool_ours.py builds later pools (v3, ...) that add our own new members in the same way.

Runs on the GPU when there is one, else on the CPU; float64 either way.

Usage: python stack_wide.py             compare the candidates, write submissions/stack_wide.csv and oof/stack_wide.csv
       python stack_wide.py --pool public_pool_v2.npz --drop amanatar     what we submit, see docs/PLAN.md
       python stack_wide.py --sources   also drop each source in turn (split 42): who carries the stack?
"""
import argparse
import re
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import DATA, OOF_DIR, SUB_DIR, TARGET

CS = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]
NOT_5FOLD = re.compile(r'our10_|fo10_|fieldllr_lr|k34|_10f\b|10fold', re.I)
MIN_GAIN, MIN_FOLDS = 3e-5, 4
CHUNK = 50_000
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
DTYPE = torch.float64          # float32 stalls around 4e-5 on the real, 0.99+ correlated members


def on_dev(a, dtype=None):
    return a if torch.is_tensor(a) else torch.as_tensor(a, dtype=dtype, device=DEV)


def chunks(n):
    return [slice(i, min(i + CHUNK, n)) for i in range(0, n, CHUNK)]


def design(X, s, cols):
    """Rows s of the chosen columns plus an intercept."""
    A = torch.ones((s.stop - s.start, len(cols) + 1), dtype=DTYPE, device=DEV)
    A[:, :-1] = X[s][:, cols]
    return A


def hessians(X, cols, f, beta):
    """Logistic Hessian of each fold's rows at beta."""
    H = torch.zeros((5, len(beta), len(beta)), dtype=torch.float64, device=DEV)
    beta = on_dev(beta, DTYPE)
    for s in chunks(len(X)):
        A = design(X, s, cols); p = torch.sigmoid(A @ beta); A *= torch.sqrt(p * (1 - p))[:, None]
        for k in range(5):
            B = A[f[s] == k]
            H[k] += B.T @ B
    return H.cpu().numpy()


def gradient(X, y, cols, B, use=None):
    """Gradient of the log loss for every column of B; use (rows x columns, 0/1) picks each fit's training rows."""
    G = torch.zeros(B.shape, dtype=torch.float64, device=DEV); B = on_dev(B, DTYPE)
    for s in chunks(len(X)):
        A = design(X, s, cols); R = torch.sigmoid(A @ B) - y[s][:, None]
        G += A.T @ (R if use is None else R * use(s))
    return G.cpu().numpy()


def solve(X, y, cols, f, jobs, tol=1e-6, max_iter=60):
    """Fit one L2 logistic regression per job (training folds, C). Same objective as scikit-learn, free intercept.
    Returns the coefficients (columns = jobs, last row = intercept)."""
    q, base = len(cols) + 1, float(np.mean(y))
    X, y, f, cols = on_dev(X), on_dev(y, DTYPE), on_dev(f), on_dev(cols)
    pen = np.r_[np.ones(q - 1), 0.0]
    start = np.r_[np.zeros(q - 1), np.log(base / (1 - base))]
    for _ in range(3):                                       # full Newton steps on all rows: a good common start
        g = gradient(X, y, cols, start[:, None])[:, 0] + pen * start / 0.01
        start = start - np.linalg.solve(hessians(X, cols, f, start).sum(0) + np.diag(pen / 0.01), g)
    H = hessians(X, cols, f, start)
    fac = [cho_factor(H[list(S)].sum(0) + np.diag(pen / C)) for S, C in jobs]
    use = on_dev(np.array([[k in S for S, _ in jobs] for k in range(5)], float), DTYPE)      # fold x job: trained on?
    invC = np.array([1 / C for _, C in jobs])
    B = np.repeat(start[:, None], len(jobs), 1)
    for it in range(max_iter):
        G = gradient(X, y, cols, B, lambda s: use[f[s]]) + pen[:, None] * B * invC
        step = np.column_stack([cho_solve(c, G[:, j]) for j, c in enumerate(fac)])
        B -= step
        if np.abs(step).max() < tol:
            return B
    raise RuntimeError(f"not converged after {max_iter} steps (last step {np.abs(step).max():.1e})")


def predict(X, cols, B):
    X, cols, B = on_dev(X), on_dev(cols), on_dev(B, DTYPE)
    return np.concatenate([(design(X, s, cols) @ B).cpu().numpy() for s in chunks(len(X))]).astype(np.float64)


def nested(X, y, cols, f, Cs):
    """OOF logit with C chosen inside each outer fold, from fits that leave out that fold and one more."""
    everyone = set(range(5))
    pairs = list(combinations(range(5), 2)) if len(Cs) > 1 else []
    jobs = [(tuple(everyone - {k}), C) for k in range(5) for C in Cs]
    jobs += [(tuple(everyone - set(p)), C) for p in pairs for C in Cs]
    P = predict(X, cols, solve(X, y, cols, f, jobs))
    oof, picked = np.zeros(len(y)), []
    for k in range(5):
        best = 0
        if pairs:
            inner = np.zeros((len(y), len(Cs)))
            for j in everyone - {k}:
                a = 5 * len(Cs) + pairs.index((min(j, k), max(j, k))) * len(Cs)
                inner[f == j] = P[f == j, a:a + len(Cs)]
            rows = f != k
            best = int(np.argmax([roc_auc_score(y[rows], inner[rows, c]) for c in range(len(Cs))]))
        oof[f == k] = P[f == k, k * len(Cs) + best]
        picked.append(Cs[best])
    return oof, picked


def fold_aucs(y, o, f):
    return np.array([roc_auc_score(y[f == k], o[f == k]) for k in range(5)])


def drop_copies(Z, cols, auc, limit=0.999):
    """Walk from the strongest member down; drop any that correlates above limit with a kept one."""
    corr = np.corrcoef(Z[::7][:, cols].T)
    keep = []
    for j in np.argsort(-auc[cols], kind='stable'):
        if not keep or corr[j, keep].max() <= limit:
            keep.append(j)
    return [cols[j] for j in sorted(keep)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sources', action='store_true')
    ap.add_argument('--pool', default='public_pool.npz')
    ap.add_argument('--drop', help='regex: leave out members whose name matches')
    ap.add_argument('--data', type=Path, default=DATA)
    ap.add_argument('--oof', type=Path, default=OOF_DIR)
    ap.add_argument('--sub', type=Path, default=SUB_DIR)
    a = ap.parse_args()
    pool, picks = a.data / a.pool, a.data / 'public_selection.npy'
    missing = [str(p) for p in (pool, picks, a.data / 'train.csv', a.data / 'test.csv') if not p.exists()]
    if missing:
        raise SystemExit("missing: " + ', '.join(missing) + "\n(public_pool.py rebuilds the pool from oof/, "
                         "submissions/ and data/public/; stack_select.py makes the selection, 4 h 40 min)")
    T0 = time.time()
    d = np.load(pool, allow_pickle=True)
    Z, y, f42, auc = d['Z'], d['y'].astype(float), d['folds'].astype(int), d['auc']
    names = [str(n) for n in d['names']]
    tr_id = pd.read_csv(a.data / 'train.csv', usecols=['id']).id
    te_id = pd.read_csv(a.data / 'test.csv', usecols=['id']).id
    assert len(tr_id) == len(Z) and set(np.unique(f42)) == set(range(5))

    n_old = int(d['n_old']) if 'n_old' in d.files else None
    ref, out = ('sel8', 'stack_wide') if n_old is None else ('old', a.pool.replace('public_pool', 'stack_wide').removesuffix('.npz'))
    Zg = on_dev(Z)
    left_out = [n for n in names if NOT_5FOLD.search(n)]
    dropped = [n for n in names if a.drop and re.search(a.drop, n)]
    wide = [j for j, n in enumerate(names) if n not in left_out and n not in dropped]
    if dropped:
        print(f"dropped by --drop {a.drop}: {len(dropped)}")
    print(f"pool: {len(names)} members; left out as 10-fold: {left_out or 'none'}")
    if n_old is None:
        first = ([names.index(str(s)) for s in np.load(picks)[:8]], [0.1])
    else:
        first = ([j for j in wide if j < n_old], CS)
    stacks = {ref: first, 'wide': (wide, CS), 'wide999': (drop_copies(Z, wide, auc), CS)}

    splits = {42: f42}
    for seed in (43, 44):
        splits[seed] = np.empty(len(y), int)
        for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(Z[:, :1], y)):
            splits[seed][va] = k

    passed, kept = {'wide': True, 'wide999': True}, {}
    for seed, f in splits.items():
        print(f"\nstacker split {seed}")
        for name, (cols, Cs) in stacks.items():
            o, picked = nested(Zg, y, cols, f, Cs)
            score, fa = roc_auc_score(y, o), fold_aucs(y, o, f)
            if name == ref:
                base, base_fa, note = score, fa, ''
            else:
                gain, up = score - base, int((fa > base_fa).sum())
                passed[name] &= gain >= MIN_GAIN and up >= MIN_FOLDS
                note = f"  {gain * 1e5:+.1f}e-5, {up}/5 folds up, C per fold {picked}"
            if seed == 42:
                kept[name] = (o, picked, score, fa)
            print(f"  {name:8s} {len(cols):3d} members  {score:.6f}{note}  [{time.time() - T0:.0f}s]", flush=True)

    print(f"\nrule (>= {MIN_GAIN * 1e5:.0f}e-5 and >= {MIN_FOLDS}/5 folds on all 3 splits): "
          + ', '.join(f"{n} {'PASS' if ok else 'FAIL'}" for n, ok in passed.items()))

    # final fit on all rows, at the (geometric) median of the C values picked in the outer folds
    o, picked, score, fa = kept['wide']
    C = float(np.median(picked))
    B = solve(Zg, y, wide, f42, [(tuple(range(5)), C)])
    Zt = d['Zt']
    assert len(te_id) == len(Zt)
    pred = predict(Zt, wide, B)[:, 0]
    a.oof.mkdir(exist_ok=True); a.sub.mkdir(exist_ok=True)
    pd.DataFrame({'id': tr_id, TARGET: o}).to_csv(a.oof / f'{out}.csv', index=False)
    pd.DataFrame({'id': te_id, TARGET: rankdata(pred) / len(pred)}).to_csv(a.sub / f'{out}.csv', index=False)
    print(f"\nwrote {out}.csv (C={C}) to {a.sub} and {a.oof}")
    for prev in ('stack_sel8_refit.csv', 'stack_sel8.csv') if n_old is None else ('stack_wide.csv',):
        if (a.sub / prev).exists():
            r = pd.read_csv(a.sub / prev).set_index('id')[TARGET].reindex(te_id).to_numpy()
            print(f"test rank corr with {prev}: {np.corrcoef(rankdata(r), rankdata(pred))[0, 1]:.5f}")
    print("largest weights:")
    for j in np.argsort(-np.abs(B[:-1, 0]))[:15]:
        print(f"  {B[j, 0]:+.3f}  {names[wide[j]]}")

    if a.sources:
        print("\nwithout each source (split 42, C as above; negative = the source helps)")
        full = nested(Zg, y, wide, f42, [C])[0]
        full, full_fa = roc_auc_score(y, full), fold_aucs(y, full, f42)
        test = [j for j in wide if n_old is None or j >= n_old]             # with a v2 pool: only the new members
        src = pd.Series([re.split(r'[/_]', names[j].replace('superbank/', ''))[0] for j in test], index=test)
        for s_, g in src.groupby(src):
            if len(g) < len(wide):
                o = nested(Zg, y, [j for j in wide if j not in set(g.index)], f42, [C])[0]
                down = int((fold_aucs(y, o, f42) < full_fa).sum())
                print(f"  {(roc_auc_score(y, o) - full) * 1e5:+6.1f}e-5  {down}/5 folds down  {s_} ({len(g)})", flush=True)
    print(f"done in {time.time() - T0:.0f}s")


if __name__ == '__main__':
    main()
