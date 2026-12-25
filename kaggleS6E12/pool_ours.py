"""Add our own new members to the pool behind the current best stack, to test them with stack_wide.py.

Usage: python pool_ours.py v3 MEMBER...      reads oof/ and submissions/<MEMBER>.csv, writes data/public_pool_v3.npz
       python stack_wide.py --pool public_pool_v3.npz        old (445 members) against old + new, usual rule
amanatar's members are left out for good (docs/CLOSED_IDEAS.md).
"""
import sys

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score

from common import DATA, OOF_DIR, SUB_DIR, TARGET

tag, new = sys.argv[1], sys.argv[2:]
assert new and tag not in ('v2', ''), "give a new tag and at least one member"
d = np.load(DATA / 'public_pool_v2.npz', allow_pickle=True)
names = [str(n) for n in d['names']]
keep = [j for j, n in enumerate(names) if 'amanatar' not in n]
y, Z, Zt, auc = d['y'], d['Z'][:, keep], d['Zt'][:, keep], list(d['auc'][keep])
ids = [pd.read_csv(DATA / f'{s}.csv', usecols=['id']).id for s in ('train', 'test')]
cols, colst = [], []
for m in new:
    o, t = (logit(pd.read_csv(p / f'{m}.csv').set_index('id')[TARGET].reindex(i).to_numpy().clip(1e-7, 1 - 1e-7))
            for p, i in zip((OOF_DIR, SUB_DIR), ids))
    assert np.isfinite(o).all() and np.isfinite(t).all(), m
    mu, sd = o.mean(), o.std(); z = (o - mu) / sd; cols.append(z); colst.append((t - mu) / sd); auc.append(roc_auc_score(y, z))
    c = Z[::7].T @ z[::7] / len(z[::7]); top = np.argsort(-c)[:3]
    print(f"{m}: AUC {auc[-1]:.5f}, test shift {colst[-1].mean():+.3f}, sd {colst[-1].std():.3f}; closest "
          + ', '.join(f"{names[keep[j]]} {c[j]:.4f}" for j in top))
np.savez(DATA / f'public_pool_{tag}.npz', Z=np.column_stack([Z, np.float32(cols).T]), y=y, folds=d['folds'], auc=np.array(auc),
         Zt=np.column_stack([Zt, np.float32(colst).T]), names=np.array([names[j] for j in keep] + [f'ours/{m}' for m in new]),
         n_old=len(keep))
print(f"wrote public_pool_{tag}.npz: {len(keep)} old + {len(new)} new")
