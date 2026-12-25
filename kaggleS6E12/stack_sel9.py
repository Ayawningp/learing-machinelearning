"""The 8 selected members (stack_submit.py 8) + vedant26s' GPT-2, as a hedge to the wide stack.

Same recipe as stack_sel8_refit: logistic regression on standardized logits (C=0.1), then the test ranks are averaged
with those of the same stack using the refit of glm_boost_xgb. The recipe is first run on the 8 alone and must reproduce
submissions/stack_sel8_refit.csv.

Usage: python stack_sel9.py      writes oof/ and submissions/stack_sel9_refit.csv
"""
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import stack_wide as sw
from common import DATA, OOF_DIR, SUB_DIR, TARGET

GLM, GPT2, C = 'ours/glm_boost_xgb', 'vedant26s/gpt2_llr', 0.1
d = np.load(DATA / 'public_pool_v2.npz', allow_pickle=True)
names, y, f42 = [str(n) for n in d['names']], d['y'].astype(float), d['folds'].astype(int)
use = [str(s) for s in np.load(DATA / 'public_selection.npy')[:8]] + [GPT2]
cols = [names.index(s) for s in use]
X, Xt = d['Z'][:, cols], d['Zt'][:, cols]
tr_id, te_id = (pd.read_csv(DATA / f'{s}.csv', usecols=['id']).id for s in ('train', 'test'))


def read(path, ids):
    return logit(pd.read_csv(path).set_index('id')[TARGET].reindex(ids).to_numpy().clip(1e-7, 1 - 1e-7))


o = read(OOF_DIR / 'glm_boost_xgb.csv', tr_id)
Xr = Xt.copy(); Xr[:, use.index(GLM)] = (read(SUB_DIR / 'glm_boost_xgb_refit.csv', te_id) - o.mean()) / o.std()


def build(k):
    c = list(range(k)); B = sw.solve(X, y, c, f42, [(tuple(range(5)), C)])
    a, b = (rankdata(sw.predict(M, c, B)[:, 0]) for M in (Xt, Xr))
    return B[:-1, 0], (a + b) / (2 * len(a))


old = pd.read_csv(SUB_DIR / 'stack_sel8_refit.csv'); assert (old.id.to_numpy() == te_id.to_numpy()).all()
corr = np.corrcoef(rankdata(build(8)[1]), rankdata(old[TARGET]))[0, 1]
print(f"8 members rebuilt: rank corr with stack_sel8_refit.csv {corr:.8f}"); assert corr > 0.999999

for seed in (42, 43, 44):
    f = f42
    if seed != 42:
        f = np.empty(len(y), int)
        for k, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X[:, :1], y)):
            f[v] = k
    a, b = (sw.nested(X, y, list(range(k)), f, [C])[0] for k in (8, 9))
    s, t = roc_auc_score(y, a), roc_auc_score(y, b)
    print(f"split {seed}: 8 members {s:.6f}, 9 members {t:.6f} ({(t - s) * 1e5:+.1f}e-5, "
          f"{(sw.fold_aucs(y, b, f) > sw.fold_aucs(y, a, f)).sum()}/5 folds up)")
    if seed == 42:
        pd.DataFrame({'id': tr_id, TARGET: b}).to_csv(OOF_DIR / 'stack_sel9_refit.csv', index=False)

w, p = build(9)
pd.DataFrame({'id': te_id, TARGET: p}).to_csv(SUB_DIR / 'stack_sel9_refit.csv', index=False)
print("weights:", {n: round(float(v), 3) for n, v in sorted(zip(use, w), key=lambda t: -abs(t[1]))})
print("GPT-2 test column: mean %.3f, sd %.3f (OOF 0, 1)" % (Xt[:, 8].mean(), Xt[:, 8].std()))
