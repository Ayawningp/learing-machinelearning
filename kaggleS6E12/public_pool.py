"""Build the candidate pool for stack_select.py: our members + public members on the same 5 folds.

Public members come from Kaggle datasets in data/public/<owner>__<slug>/ (all on StratifiedKFold(5, shuffle=True,
random_state=42), checked against data/folds.csv). Only members with both OOF and fold-average test predictions are
kept; 10-fold members (superduperspacezebra's our10_*) and blended submissions are left out. Every prediction becomes
a logit (probabilities are converted; files already in logits are kept), standardized with the OOF mean/std.
Near-duplicates (Pearson > 0.9995 on the standardized logit) keep the stronger member.

Writes data/public_pool.npz: Z (OOF), Zt (test), y, folds, names, auc.
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import load_data, OOF_DIR, SUB_DIR, TARGET

PUB = Path('data/public')
OURS = ['lgbm', 'xgb', 'catboost', 'cb_tok', 'lgbm_te_tuned', 'glm_te', 'glm_cnt', 'glm_pairs',
        'glm_boost_lgb', 'glm_boost_xgb', 'glm_boost_raw', 'glm_step', 'step_boost', 'step_boost_xgb',
        'nn_tok_e1', 'nn_tok', 'nn_tok_lite', 'gen_tf_e10', 'gen_tf_e20']
DUP_CORR, MIN_AUC, MAX_AUC = 0.9995, 0.80, 0.8385

train, test, y, _, _ = load_data()
folds = train.fold.to_numpy()
NTR, NTE = len(train), len(test)


def to_logit(a):
    a = np.asarray(a, np.float64).ravel()
    if a.min() >= 0 and a.max() <= 1:
        a = np.clip(a, 1e-7, 1 - 1e-7)
        a = np.log(a / (1 - a))
    return a


cands = {}   # name -> (oof logit, test logit)
for m in OURS:
    cands[f'ours/{m}'] = (to_logit(pd.read_csv(OOF_DIR / f'{m}.csv')[TARGET]),
                          to_logit(pd.read_csv(SUB_DIR / f'{m}.csv')[TARGET]))

for d in sorted(PUB.iterdir()):
    src = d.name.split('__')[0]
    for f in sorted(d.glob('*.npy')):
        n = f.name
        if n.startswith('our10_') or 'folds' in n:
            continue
        m = re.fullmatch(r'(.+)_oof\.npy', n) or re.fullmatch(r'(hyp_)?oof_(.+)\.npy', n)
        if not m:
            continue
        if n.endswith('_oof.npy'):
            base = m.group(1); t = d / f'{base}_test.npy'
        else:
            base = (m.group(1) or '') + m.group(2); t = d / n.replace('oof_', 'test_')
        if t.exists():
            cands[f'{src}/{base}'] = (to_logit(np.load(f)), to_logit(np.load(t)))
    for f in sorted(d.glob('oof_predictions.npz')):
        o, t = np.load(f, allow_pickle=True), np.load(d / 'test_predictions.npz', allow_pickle=True)
        assert (o['id'] == train['id'].to_numpy()).all() and (t['id'] == test['id'].to_numpy()).all(), d
        for c in o.files:
            if c in ('id', 'fold', 'attrition', 'target', 'champion_stack') or c not in t.files:   # champion_stack is a stack, not a model
                continue
            cands[f'{src}/{c}'] = (to_logit(o[c]), to_logit(t[c]))

print(f"{len(cands)} candidates with OOF + test")
rows = []
for name, (o, t) in list(cands.items()):
    if len(o) != NTR or len(t) != NTE or not np.isfinite(o).all() or not np.isfinite(t).all():
        print(f"  drop {name}: shape/NaN"); del cands[name]; continue
    auc = roc_auc_score(y, o)
    fa = [roc_auc_score(y[folds == k], o[folds == k]) for k in range(5)]
    rows.append((name, auc, min(fa), max(fa)))
info = pd.DataFrame(rows, columns=['name', 'auc', 'fold_min', 'fold_max']).set_index('name')
bad = info[(info.auc < MIN_AUC) | (info.auc > MAX_AUC)]
if len(bad):
    print("dropped for AUC outside [%.3f, %.4f]:" % (MIN_AUC, MAX_AUC)); print(bad.round(5).to_string())
info = info.drop(bad.index).sort_values('auc', ascending=False)

names = list(info.index)
Z = np.empty((NTR, len(names)), np.float32); Zt = np.empty((NTE, len(names)), np.float32)
for j, n in enumerate(names):
    o, t = cands[n]; mu, sd = o.mean(), o.std()
    Z[:, j], Zt[:, j] = (o - mu) / sd, (t - mu) / sd

# near-duplicates: walk from strongest to weakest, drop anything too close to a kept member
C = np.corrcoef(Z[::7].T)
keep = []
for j in range(len(names)):
    close = [i for i in keep if C[i, j] > DUP_CORR]
    if close:
        print(f"  duplicate: {names[j]} ~ {names[close[0]]} ({C[close[0], j]:.5f})")
    else:
        keep.append(j)
names = [names[j] for j in keep]; Z, Zt = Z[:, keep], Zt[:, keep]
info = info.loc[names]

# test predictions should look like the OOF ones (same scale after standardization)
shift = pd.Series(Zt.mean(0), index=names)
print("largest test mean shifts (OOF-standardized units):"); print(shift.abs().sort_values().tail(5).round(3).to_string())

np.savez('data/public_pool.npz', Z=Z, Zt=Zt, y=y, folds=folds, names=np.array(names), auc=info.auc.to_numpy())
print(f"\npool: {len(names)} members ({sum(n.startswith('ours/') for n in names)} ours)")
print(info.head(25).round(5).to_string())
print(info.groupby(info.index.str.split('/').str[0]).auc.agg(['size', 'max']).round(5).to_string())
