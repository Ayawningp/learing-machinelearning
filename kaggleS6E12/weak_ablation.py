"""Do weak inputs add noise to glm_boost_xgb? Remove them, or add pure noise, and compare over 3 seeds.

Same model as GLM_Boosted_Trees.ipynb (logistic regression on the encodings, then depth-3 XGBoost from its logit), on the
GPU. "Everywhere" removes a column and everything made from it (digits, encodings, counts, pairs, one-hot) from both parts;
the other variants change the trees only.

  base                nothing removed
  noise20             20 columns of pure noise added: do useless inputs hurt this model at all?
  weak5 / weak7       the 5 zero-importance columns of docs/CLOSED_IDEAS.md / those + department + stock options, everywhere
  weak5_trees         the same 5, trees only
  low25 .. low90      the trees' inputs with the lowest 25-90% of gain. Ranked per fold by the base model, i.e. on that fold's
                      training rows; validation rows only set its number of trees
  random50            a random half removed (is choosing by gain better than chance?)
  no_counts, no_digits   all value counts / all digit inputs removed
Early stopping uses the validation fold, as in the original; every variant has that same advantage.

Usage: python weak_ablation.py [--folds 0] [--seeds 42]      cached in data/weak_ablation/, prints the table at the end
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from common import DATA, OOF_DIR, TARGET, load_data
from features import JOINT_PAIRS, TEFeatures

warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser()
ap.add_argument('--folds', type=int, nargs='+', default=list(range(5))); ap.add_argument('--seeds', type=int, nargs='+', default=[42, 1, 2])
args = ap.parse_args()
OUT = DATA / 'weak_ablation'; OUT.mkdir(exist_ok=True)
T0 = time.time()
WEAK5 = ['gender', 'marital_status', 'education_level', 'uses_ai_tools_at_work', 'business_travel_days_per_year']
WEAK7 = WEAK5 + ['department', 'stock_option_level']
VARIANTS = ['base', 'noise20', 'weak5', 'weak7', 'weak5_trees', 'low25', 'low50', 'low75', 'low90', 'random50', 'no_counts', 'no_digits']
PARAMS = dict(objective='binary:logistic', learning_rate=0.03, max_depth=3, subsample=0.8, colsample_bytree=0.5, min_child_weight=5,
              reg_lambda=1.0, max_bin=256, tree_method='hist', device='cuda', eval_metric='auc')
train, test, y, features, cats = load_data(); folds = train.fold.to_numpy()
fe = TEFeatures(train, test, features, cats, y, pairs=JOINT_PAIRS)
onehot = pd.get_dummies(train[cats].astype(str), dtype=np.float32)
NOISE = pd.DataFrame(np.random.default_rng(0).standard_normal((len(y), 20)), columns=[f'noise{i}' for i in range(20)], dtype=np.float32)


def made_from(col, gone):
    """is this input one of the removed columns, or computed from one?"""
    core = col.split('_', 1)[1] if col.startswith(('te_', 'cnt_', 'dig_')) else col
    if core.startswith(('v_', 'd_', 'i_', 'j_')):
        core = core[2:]
    return any(c in gone for c in core.split('__'))


def glm(Xa, Xv, a, v, gone):
    te = [c for c in Xa if c.startswith('te_') and not made_from(c, gone)]
    hot = [c for c in onehot if not any(c.startswith(g + '_') for g in gone)]
    lo = lambda X: np.log((q := np.clip(X[te].to_numpy(), 1e-6, 1 - 1e-6)) / (1 - q))
    sc = StandardScaler().fit(lo(Xa)); G = [np.hstack([sc.transform(lo(X)), onehot[hot].to_numpy()[i]]).astype(np.float32) for X, i in ((Xa, a), (Xv, v))]
    m = LogisticRegression(C=0.3, solver='newton-cholesky', max_iter=200, tol=1e-7).fit(G[0], y[a])
    return m.decision_function(G[0]), m.decision_function(G[1])


def boost(D, E, za, zv, target, s, block=100, patience=200):
    """XGBoost with early stopping from a starting score, in blocks of trees that each start from the previous block's score. The
    same model as one long run except for the random draws: with a starting score, xgboost slows down with every tree added."""
    best, best_at, done, gain, history = -1.0, -1, 0, {}, []
    while done - 1 - best_at < patience:
        D.set_info(base_margin=za); E.set_info(base_margin=zv); r = {}
        m = xgb.train({**PARAMS, 'seed': 100_000 * s + done}, D, block, evals=[(E, 'v')], evals_result=r, verbose_eval=False)
        new = r['v']['auc']; stop = False
        for i, v in enumerate(new):
            if v > best:
                best, best_at, stop = v, done + i, True
            elif done + i - best_at >= patience:
                break
        if stop:
            o = m.predict(E, output_margin=True, iteration_range=(0, best_at - done + 1))
        for c, q in m.get_score(importance_type='total_gain').items():
            gain[c] = gain.get(c, 0.0) + q
        za, zv = m.predict(D, output_margin=True), m.predict(E, output_margin=True); done += block
    assert abs(roc_auc_score(target, o) - best) < 2e-6, (roc_auc_score(target, o), best)
    return o, best_at + 1, gain


def run(k):
    path = lambda v, s: OUT / f'{v}_s{s}_fold{k}.npz'
    if all(path(v, s).exists() for v in VARIANTS for s in args.seeds):
        return
    a, b = np.flatnonzero(folds != k), np.flatnonzero(folds == k); Xa, Xv, _ = fe.fold(k, folds); full = list(Xa.columns); z = {}
    for tag, gone in (('all', []), ('weak5', WEAK5), ('weak7', WEAK7)):
        z[tag] = glm(Xa, Xv, a, b, gone)
    print(f"[{time.time() - T0:.0f}s] fold {k}: {len(full)} inputs; GLM AUC " + ', '.join(f"{t} {roc_auc_score(y[b], q[1]):.6f}" for t, q in z.items()), flush=True)
    rank = None
    for v in VARIANTS:                                              # base comes first: its first seed gives the ranking
        t = time.time(); cols = full; Za, Zv = z.get(v, z['all']); A, V = Xa, Xv
        if v.startswith('weak'):
            cols = [c for c in full if not made_from(c, WEAK7 if v == 'weak7' else WEAK5)]
        elif v.startswith('low'):
            cols = rank[int(len(full) * int(v[3:]) / 100):]
        elif v == 'random50':
            cols = list(np.random.default_rng(k).permutation(full)[:len(full) // 2])
        elif v == 'no_counts':
            cols = [c for c in full if not c.startswith('cnt_')]
        elif v == 'no_digits':
            cols = [c for c in full if not c.startswith(('dig_', 'te_d_', 'cnt_d_'))]
        elif v == 'noise20':
            A, V = (pd.concat([X, NOISE.iloc[i].reset_index(drop=True)], axis=1) for X, i in ((Xa, a), (Xv, b))); cols = list(A.columns)
        cols = [c for c in A.columns if c in set(cols)]; res = []
        todo = [s for s in args.seeds if not path(v, s).exists() or (v == 'base' and s == args.seeds[0])]
        if not todo:
            continue
        D = xgb.QuantileDMatrix(A[cols], y[a], enable_categorical=True)
        E = xgb.QuantileDMatrix(V[cols], y[b], enable_categorical=True, ref=D)
        for s in todo:
            o, trees, g = boost(D, E, Za, Zv, y[b], s)
            np.savez(path(v, s), idx=b, oof=o, trees=trees, n_cols=len(cols), noise_gain=sum(q for c, q in g.items() if c.startswith('noise')) / sum(g.values()))
            res.append(roc_auc_score(y[b], o))
            if v == 'base' and s == args.seeds[0]:
                rank = sorted(full, key=lambda c: g.get(c, 0.0))
                if k == 0:
                    tot = sum(g.values()); print('  weakest inputs:', ', '.join(rank[:12]), '\n  strongest:', ', '.join(f'{c} {g[c] / tot:.1%}' for c in rank[:-9:-1]),
                                                 f"\n  share of gain in the weakest 25/50/75/90%: {[round(100 * sum(g.get(c, 0) for c in rank[:int(len(full) * q)]) / tot, 1) for q in (.25, .5, .75, .9)]}")
        print(f"[{time.time() - T0:.0f}s]   {v:12s} {len(cols):3d} inputs: {' '.join(f'{r:.6f}' for r in res)}  ({(time.time() - t) / len(todo):.0f}s per run)", flush=True)


for k in args.folds:
    run(k)

z = lambda v, s, k: np.load(OUT / f'{v}_s{s}_fold{k}.npz')
print("\nAUC per fold, mean over the seeds; change against base in e-5")
A = {v: np.array([[roc_auc_score(y[(q := z(v, s, k))['idx']], q['oof']) for k in args.folds] for s in args.seeds]) for v in VARIANTS}
old = pd.read_csv(OOF_DIR / 'glm_boost_xgb.csv').set_index('id')[TARGET].reindex(train.id).to_numpy()
print(f"saved glm_boost_xgb on the same folds: {np.mean([roc_auc_score(y[folds == k], old[folds == k]) for k in args.folds]):.6f}")
B = A['base']; noise = 1e5 * (B.mean(1) - B.mean())
print(f"base, one seed at a time: {np.round(noise, 1).tolist()} around its mean")
for v in VARIANTS:
    d = 1e5 * (A[v] - B); e = d.mean(0); t = np.mean([z(v, s, k)['trees'] for s in args.seeds for k in args.folds])
    bag = np.mean([roc_auc_score(y[z(v, 42, k)['idx']], sum(z(v, s, k)['oof'] for s in args.seeds)) for k in args.folds])
    print(f"{v:12s} {int(z(v, args.seeds[0], args.folds[0])['n_cols']):3d} inputs, {t:5.0f} trees: {A[v].mean():.6f}  {e.mean():+6.1f} (by seed {' '.join(f'{x:+.1f}' for x in d.mean(1))}; "
          f"{(e > 0).sum()}/{len(e)} folds up)  seeds averaged {bag:.6f}" + (f"  gain spent on noise {np.mean([z(v, s, k)['noise_gain'] for s in args.seeds for k in args.folds]):.1%}" if v == 'noise20' else ''))
