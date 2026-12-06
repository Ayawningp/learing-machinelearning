"""Stack the first N members of the final selection (data/public_selection.npy, from stack_select.py) and write a
submission. Chooses C by CV on this set (slightly optimistic: the set itself was chosen on all rows; the honest
number for N members is stack_select.py's nested curve), fits on all OOF rows and applies to the members'
fold-average test predictions.

Usage: python stack_submit.py N   -> submissions/stack_sel<N>.csv, oof/stack_sel<N>.csv
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import load_data, OOF_DIR, SUB_DIR, TARGET

N = int(sys.argv[1])
d = np.load('data/public_pool.npz', allow_pickle=True)
Z, Zt, y, folds, names = d['Z'], d['Zt'], d['y'], d['folds'], list(d['names'])
sel = [str(s) for s in np.load('data/public_selection.npy')[:N]]
cols = [names.index(s) for s in sel]
X, Xt = Z[:, cols], Zt[:, cols]
train, test, _, _, _ = load_data()

fit = lambda C, A, b: LogisticRegression(C=C, max_iter=3000, tol=1e-8, solver='newton-cholesky').fit(A, b)
cv = {}
for C in (1.0, 0.1, 0.01, 0.001):
    o = np.zeros(len(y))
    for k in range(5):
        tr, va = folds != k, folds == k
        o[va] = fit(C, X[tr], y[tr]).decision_function(X[va])
    cv[C] = (roc_auc_score(y, o), o)
    print(f"C={C}: CV AUC {cv[C][0]:.5f}  (folds {' '.join(f'{roc_auc_score(y[folds == k], o[folds == k]):.5f}' for k in range(5))})")
C = max(cv, key=lambda c: cv[c][0])

m = fit(C, X, y)
print(f"\nchosen C={C}; weights:")
for s, w in sorted(zip(sel, m.coef_[0]), key=lambda t: -abs(t[1])):
    print(f"  {w:+.3f}  {s}")

pred = m.decision_function(Xt)
sub = pd.DataFrame({'id': test['id'], TARGET: rankdata(pred) / len(pred)})
sub.to_csv(SUB_DIR / f'stack_sel{N}.csv', index=False)
pd.DataFrame({'id': train['id'], TARGET: cv[C][1]}).to_csv(OOF_DIR / f'stack_sel{N}.csv', index=False)
print(f"\nwrote submissions/stack_sel{N}.csv ({len(sub):,} rows) and oof/stack_sel{N}.csv")

# sanity: agreement with our current submitted stack and with each member on test
ref = pd.read_csv(SUB_DIR / 'stack_refit.csv')
assert (ref['id'].to_numpy() == sub['id'].to_numpy()).all()
print(f"rank corr with submissions/stack_refit.csv (LB 0.83867): "
      f"{pd.Series(sub[TARGET]).corr(ref[TARGET], method='spearman'):.5f}")
print("rank corr with each member's test prediction:")
for j, s in enumerate(sel):
    print(f"  {pd.Series(pred).corr(pd.Series(Xt[:, j]), method='spearman'):.4f}  {s}")
