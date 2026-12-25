"""Is there signal left that the stack does not have? Test feature groups against the stack's own prediction.

Shallow LightGBM trees start from the stack's out-of-fold logit (init_score). They are trained and scored INSIDE each
fold (5 inner parts, so 112k training rows): no base model saw any label of that fold. Training on the other 4 folds
instead is biased against real features, because their stack predictions come from models that saw the scored fold's
labels (real columns then lose more AUC than shuffled ones: -19e-5 against -7e-5 after 300 trees, 2026-12-24).

Controls: a weaker model's logit as the start and planted features (sized to be worth 3, 10 and 30e-5) show how small a
signal the probe can find; `shuffled` (rows of the raw columns permuted) shows its noise. Judge real groups against them.
Cells: every column and all 351 pairs get a shrunken correction per cell, compared with the same search on permuted
residuals.

Usage: python feature_probe.py [STACK]       default stack_wide_v2 (reads oof/<STACK>.csv)
"""
import sys
import time
from itertools import combinations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import DATA, OOF_DIR, TARGET

T0 = time.time()
TREES = [10, 25, 50, 100]
PARAMS = dict(objective='binary', learning_rate=0.03, num_leaves=6, min_data_in_leaf=200, lambda_l2=20,
              feature_fraction=0.6, bagging_fraction=0.7, bagging_freq=1, max_bin=255, verbose=-1, seed=0, num_threads=8)
tr, te = pd.read_csv(DATA / 'train.csv'), pd.read_csv(DATA / 'test.csv')
y = (tr[TARGET] == 'Yes').to_numpy().astype(int)
fold = tr[['id']].merge(pd.read_csv(DATA / 'folds.csv'), on='id', how='left', validate='1:1').fold.to_numpy()
F = [c for c in te.columns if c != 'id']
part = np.empty(len(tr), int)                   # 25 parts: outer fold * 5 + inner part
for k in range(5):
    rows = np.flatnonzero(fold == k)
    for i, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=1).split(rows, y[rows])):
        part[rows[v]] = k * 5 + i


def load(name):
    o = pd.read_csv(OOF_DIR / f'{name}.csv').set_index('id')[TARGET].reindex(tr.id).to_numpy()
    assert np.isfinite(o).all()
    return np.log(o.clip(1e-7, 1 - 1e-7) / (1 - o.clip(1e-7, 1 - 1e-7))) if o.min() >= 0 and o.max() <= 1 else o


def aucs(s):
    return np.r_[roc_auc_score(y, s), [roc_auc_score(y[fold == k], s[fold == k]) for k in range(5)]]


start = load(sys.argv[1] if len(sys.argv) > 1 else 'stack_wide_v2')
base = aucs(start)
p = 1 / (1 + np.exp(-start))
print(f"start: AUC {base[0]:.6f}; mean prediction {p.mean():.4f} vs attrition rate {y.mean():.4f}", flush=True)

both = pd.concat([tr[F], te[F]], ignore_index=True)
codes = {c: pd.factorize(both[c], sort=True)[0] for c in F}
floats = [c for c in F if both[c].dtype.kind == 'f']
num = [c for c in F if both[c].dtype.kind in 'fi']
n = len(tr)
raw = pd.DataFrame({c: (tr[c] if c in num else codes[c][:n]) for c in F}).astype(np.float32)
digits = pd.DataFrame({c + '_dec': np.round(tr[c] * 10) % 10 for c in floats} | {c + '_int': np.floor(tr[c] + 1e-6) for c in floats})
digits['income_last2'], digits['income_last3'] = tr.monthly_income % 100, tr.monthly_income % 1000
counts = pd.DataFrame({c + '_cnt': np.bincount(codes[c])[codes[c][:n]] for c in F})
r = raw.rank(pct=True)
row = pd.DataFrame({'dec_sum': digits.filter(like='_dec').sum(axis=1), 'n_whole': (digits.filter(like='_dec') == 0).sum(axis=1),
                    'rarest': np.log(counts).min(axis=1), 'rarity': np.log(counts).sum(axis=1),
                    'rank_spread': r[num].std(axis=1), 'n_extreme': ((r[num] < .02) | (r[num] > .98)).sum(axis=1), 'id': tr.id})
row['burnout_minus_engagement'] = tr.burnout_score - tr.engagement_score
row['burnout_x_overtime'] = tr.burnout_score * tr.overtime_hours_per_week
row['support_minus_burnout'] = tr.manager_support_score - tr.burnout_score
row['income_vs_level'] = tr.monthly_income / tr.groupby('job_level').monthly_income.transform('median')
rng = np.random.RandomState(0)


def planted(gain):
    """Noise + a shift for leavers, sized so that using it perfectly raises the stack's AUC by about `gain`."""
    e, lo, hi = rng.randn(n), 0.0, 0.5
    for _ in range(14):
        d = (lo + hi) / 2
        lo, hi = (d, hi) if roc_auc_score(y, start + d * (e + d * y)) - base[0] < gain else (lo, d)
    return e + d * y


def probe(name, X, s0=start):
    X = X.astype(np.float32); b0 = base if s0 is start else aucs(s0); P = np.zeros((n, len(TREES))); imp = 0
    for q in range(25):
        a, b = np.flatnonzero((fold == q // 5) & (part != q)), np.flatnonzero(part == q)
        m = lgb.train(PARAMS, lgb.Dataset(X.iloc[a], y[a], init_score=s0[a], free_raw_data=True), TREES[-1])
        P[b] = np.column_stack([s0[b] + m.predict(X.iloc[b], raw_score=True, num_iteration=t) for t in TREES])
        imp = imp + m.feature_importance('gain')
    g = np.array([aucs(P[:, j]) for j in range(len(TREES))]) - b0; j = int(g[:, 0].argmax())
    top = ', '.join(np.array(X.columns)[np.argsort(-imp)[:3]])
    print(f"{name:30s}{X.shape[1]:4d} | " + ' '.join(f"{v * 1e5:+7.1f}" for v in g[:, 0])
          + f" | best {(g[j, 1:] > 0).sum()}/5 up | {top}  [{time.time() - T0:.0f}s]", flush=True)


print(f"\ngain in 1e-5 AUC after {TREES} trees")
probe('control: weaker start (glm_te)', raw, load('glm_te'))
shuf = raw.iloc[rng.permutation(n)].reset_index(drop=True)
probe('control: shuffled', shuf)
for g in (3e-5, 10e-5, 30e-5):
    v = planted(g)
    probe(f'control: planted {g * 1e5:.0f}e-5 alone', pd.DataFrame({'planted': v}))
    probe(f'control: planted {g * 1e5:.0f}e-5 + raw', raw.assign(planted=v))
probe('raw columns', raw)
probe('digits', digits)
probe('value counts', counts)
probe('row-level and domain', row)
probe('everything', pd.concat([raw, digits, counts, row], axis=1))

print("\ncell corrections (shrunken residual per cell, learned on the rest of the same fold)")
res, w = y - p, p * (1 - p)
small = {}
for c in F:                                     # at most 60 groups per column
    v = codes[c][:n]
    small[c] = v if v.max() < 60 else pd.qcut(tr[c], 50, labels=False, duplicates='drop').to_numpy()


def cells(key, lam, res):
    m = key.max() + 1; f25 = key * 25 + part
    R, W = np.bincount(f25, res, m * 25).reshape(m, 5, 5), np.bincount(f25, w, m * 25).reshape(m, 5, 5)
    c = (R.sum(2, keepdims=True) - R) / (W.sum(2, keepdims=True) - W + lam)
    return c.reshape(m, 25)[key, part]


# rank by held-out log-loss gain (fast); AUC for the best, whose choice is optimistic over so many tries
def quick(d, res):
    return float((res * d - w * d * d / 2).sum())


for label, keys in (('single columns, every value', {c: codes[c][:n].astype(np.int64) for c in F}),
                    ('pairs', {f'{a} x {b}': small[a].astype(np.int64) * 60 + small[b] for a, b in combinations(F, 2)})):
    fake = np.empty(n)
    for k in range(5):
        rows = np.flatnonzero(fold == k); fake[rows] = res[rng.permutation(rows)]
    def search(e):
        return sorted(((max((quick(cells(k, l, e), e), l) for l in (300, 3000)), nme) for nme, k in keys.items()), reverse=True)
    out, null = search(res), search(fake)
    print(f"{label}: {len(out)} tried; held-out log-loss gain > 0: {sum(o[0][0] > 0 for o in out)} real, "
          f"{sum(o[0][0] > 0 for o in null)} permuted; best {out[0][0][0]:+.2f} real, {null[0][0][0]:+.2f} permuted  [{time.time() - T0:.0f}s]", flush=True)
    for (q, l), nme in out[:6]:
        g = aucs(start + cells(keys[nme], l, res)) - base
        print(f"   {g[0] * 1e5:+6.1f}e-5, {(g[1:] > 0).sum()}/5 up  {nme}")
