"""Test new members against the current 8-member stack (data/public_selection.npy[:8]), nested CV, C=0.1.

Usage: python stack_try.py NEW1 [NEW2 ...]   (names of oof/<name>.csv files)
Prints each new member's AUC and rank correlations, then the stack with each new member added, with all of them
added, and with each replacing m019 / all three dimitriostsiakoulias r1b members.
"""
import sys
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

NEW = sys.argv[1:]
d = np.load('data/public_pool.npz', allow_pickle=True)
Z, y, f, names = d['Z'], d['y'], d['folds'], list(d['names'])
sel = [str(s) for s in np.load('data/public_selection.npy')[:8]]
cols = {n: Z[:, names.index(n)] for n in names}
for m in NEW:
    p = np.clip(pd.read_csv(f'oof/{m}.csv').attrition.to_numpy(), 1e-7, 1 - 1e-7)
    g = np.log(p / (1 - p)); cols[m] = ((g - g.mean()) / g.std()).astype(np.float32)


def nested(ms, C=0.1):
    X = np.column_stack([cols[m] for m in ms]); o = np.zeros(len(y))
    for k in range(5):
        tr, va = f != k, f == k
        o[va] = LogisticRegression(C=C, max_iter=3000, tol=1e-8, solver='newton-cholesky').fit(X[tr], y[tr]).decision_function(X[va])
    return roc_auc_score(y, o), [roc_auc_score(y[f == k], o[f == k]) for k in range(5)]


rc = lambda a, b: np.corrcoef(rankdata(a), rankdata(b))[0, 1]
st = pd.read_csv('oof/stack_sel8.csv').attrition.to_numpy()
for m in NEW:
    print(f"{m}: OOF AUC {roc_auc_score(y, cols[m]):.5f}; rank corr with 8-stack {rc(cols[m], st):.4f}; "
          + ', '.join(f"{n.split('/')[1][:8]} {rc(cols[m], cols[n]):.4f}" for n in sel if 'r1b' in n or 'gtf' in n))
base, bf = nested(sel)
print(f"\n{'8-member stack':40s} {base:.5f}")
tests = [(f'+ {m}', sel + [m]) for m in NEW]
if len(NEW) > 1:
    tests.append(('+ all new', sel + NEW))
tests += [(f'{m} replaces m019', [x if 'm019' not in x else m for x in sel]) for m in NEW]
tests.append(('all new replace the three r1b', [x for x in sel if 'r1b' not in x] + NEW))
for label, ms in tests:
    a, af = nested(ms)
    print(f"{label:40s} {a:.5f} ({a - base:+.5f}; folds {' '.join(f'{x - b:+.5f}' for x, b in zip(af, bf))})")
