"""Nested forward selection of stack members.

Every candidate's out-of-fold (OOF) prediction is turned into a standardized logit (the z-logit stack in
Stack.ipynb). For each outer fold k, members are picked greedily using only the other 4 folds (inner CV over
those folds), and the chosen sets of size 1..MAX are scored on fold k. The selection is part of what's scored, so
the nested AUC per size is honest. Then the selection is rerun on all rows to get the final, ordered member list.

Greedy step: every candidate is screened cheaply (one coefficient fitted on top of the current stack's logit, scored
by inner CV), the best TOP of those get a full inner-CV refit of the stack, and the best of those is added.

Usage: python stack_select.py [MAX_MEMBERS]   (reads data/public_pool.npz, written by public_pool.py)
"""
import sys, time
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

C, TOP = 1.0, 5
MAX = int(sys.argv[1]) if len(sys.argv) > 1 else 30


def fast_auc(s, y):
    r = rankdata(s); n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def fit_lr(X, y):
    return LogisticRegression(C=C, max_iter=2000, tol=1e-8, solver='newton-cholesky').fit(X, y)


def one_coef(x, off, y, it=8):
    """Logistic regression of y on x with a fixed offset: fitted (b0, b1) by Newton's method."""
    b = np.zeros(2)
    for _ in range(it):
        m = off + b[0] + b[1] * x
        p = 1 / (1 + np.exp(-m)); w = p * (1 - p)
        g = np.array([(y - p).sum(), ((y - p) * x).sum()])
        H = np.array([[w.sum(), (w * x).sum()], [(w * x).sum(), (w * x * x).sum()]]) + 1e-6 * np.eye(2)
        b += np.linalg.solve(H, g)
    return b


def inner_margin(Z, y, f, cols):
    """Inner-CV stack logit on these rows: fold j scored by a stack fitted on the other inner folds."""
    out = np.zeros(len(y))
    if not cols:
        return out
    for j in np.unique(f):
        tr, va = f != j, f == j
        out[va] = fit_lr(Z[np.ix_(tr, cols)], y[tr]).decision_function(Z[np.ix_(va, cols)])
    return out


def select(Z, y, f, max_n, log=None):
    """Greedy forward selection on these rows with inner folds f. Returns the ordered list of picked columns."""
    chosen, cur = [], np.zeros(len(y))
    folds = np.unique(f)
    best_auc = 0.5
    for step in range(max_n):
        # cheap screen: one coefficient on top of the current inner-CV logit, fitted per inner fold
        screen = {}
        for c in range(Z.shape[1]):
            if c in chosen:
                continue
            s = np.zeros(len(y))
            for j in folds:
                tr, va = f != j, f == j
                b = one_coef(Z[tr, c], cur[tr], y[tr])
                s[va] = cur[va] + b[0] + b[1] * Z[va, c]
            screen[c] = fast_auc(s, y)
        top = sorted(screen, key=screen.get, reverse=True)[:TOP]
        full = {c: inner_margin(Z, y, f, chosen + [c]) for c in top}
        aucs = {c: fast_auc(m, y) for c, m in full.items()}
        c = max(aucs, key=aucs.get)
        chosen.append(c); cur = full[c]
        if log:
            log(step + 1, c, aucs[c], aucs[c] - best_auc)
        best_auc = aucs[c]
    return chosen


if __name__ == '__main__':
    d = np.load('data/public_pool.npz', allow_pickle=True)
    Z, y, folds, names = d['Z'], d['y'], d['folds'], list(d['names'])
    print(f"{Z.shape[1]} candidates, selecting up to {MAX}", flush=True)
    T0 = time.time()
    nested = np.zeros((MAX, len(y)))
    picks = []
    for k in range(5):
        tr, va = folds != k, folds == k
        chosen = select(Z[tr], y[tr], folds[tr], MAX)
        picks.append([names[c] for c in chosen])
        for n in range(1, MAX + 1):
            cols = chosen[:n]
            nested[n - 1, va] = fit_lr(Z[np.ix_(tr, cols)], y[tr]).decision_function(Z[np.ix_(va, cols)])
        print(f"outer fold {k} done ({time.time() - T0:.0f}s): first 10 picks {picks[-1][:10]}", flush=True)

    print("\nnested AUC by number of members (selection inside each outer fold):")
    for n in range(1, MAX + 1):
        print(f"  {n:2d}: {roc_auc_score(y, nested[n - 1]):.5f}")

    print("\nfinal selection on all rows (inner folds = the 5 folds):")
    final = select(Z, y, folds, MAX, log=lambda s, c, a, g: print(f"  {s:2d} {names[c]:60s} {a:.5f} {g:+.5f}", flush=True))
    np.save('data/public_selection.npy', np.array([names[c] for c in final]))
    from collections import Counter
    cnt = Counter(m for p in picks for m in p[:15])
    print("\nhow often each member was in an outer fold's first 15 picks:")
    for m, n in cnt.most_common(40):
        print(f"  {n}/5 {m}")
