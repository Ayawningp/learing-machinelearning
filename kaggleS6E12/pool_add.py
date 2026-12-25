"""Extend the 341-member pool with public models published since 2026-12-07 -> data/public_pool_v2.npz.
data/public_pool.npz is only read. The old members stay first (n_old says how many), so stack_wide.py --pool
public_pool_v2.npz can compare old against old + new.

Left out: stacks and blends (LEVEL2), anything tuned on public scores (goodpjw2008's pfit_*, never matched here), and
every model not trained on the shared 5 folds (OTHER_FOLDS: 10-fold, or several splits averaged). Labels are not
trusted alone: a model trained on the seed-42 10-fold split has a different calibration in the two halves of each of
our folds, which `tenfold_stat` measures on the OOF file (about 1 for 5-fold models).

Usage: python pool_add.py           screen only: prints the table, writes data/pool_v2_screen.csv
       python pool_add.py --write   also writes data/public_pool_v2.npz
Needs pyarrow (parquet).
"""
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import DATA, OOF_DIR, TARGET

PUB = DATA / 'public'
DUP_CORR, MIN_AUC, MAX_AUC, MAX_STAT = 0.9995, 0.80, 0.8385, 3.0
LEVEL2 = re.compile(r'nested|nonneg|stack|blend|ensemble|meta_|/v1[0-9]|/v20', re.I)
OTHER_FOLDS = re.compile(r'our10_|fo10_|fieldllr_lr$|k34|k42|k50|k52|10f|_5f[2-9]s|hierboost|hierglm|clean_glm94|clean_reslgb', re.I)

d = np.load(DATA / 'public_pool.npz', allow_pickle=True)
y, f5, old = d['y'], d['folds'], [str(n) for n in d['names']]
tr_id = pd.read_csv(DATA / 'train.csv', usecols=['id']).id.to_numpy()
te_id = pd.read_csv(DATA / 'test.csv', usecols=['id']).id.to_numpy()
f10 = np.empty(len(y), int)
for k, (_, va) in enumerate(StratifiedKFold(10, shuffle=True, random_state=42).split(f5, y)):
    f10[va] = k
halves = pd.crosstab(f10, f5).idxmax(axis=1).to_numpy()                   # which of our folds each 10-fold fold sits in
assert (halves[f10] != f5).sum() <= 10, "10-fold split does not nest in ours"      # 2 rows differ, from rounding


def to_logit(a):
    a = np.asarray(a, np.float64).ravel()
    return logit(np.clip(a, 1e-7, 1 - 1e-7)) if a.min() >= 0 and a.max() <= 1 else a


def tables():
    """(source, OOF table, test table) for the csv / parquet datasets, checked for ids and folds."""
    rd = lambda p: pd.read_parquet(p) if p.suffix == '.parquet' else pd.read_csv(p)
    g = lambda slug: next(PUB.glob(slug))
    specs = [('dimitriostsiakoulias', g('dimitrios*'), 'oof_predictions.parquet', 'test_predictions.parquet'),
             ('next2060', g('next2060*judge'), 'base_oof.csv', 'base_test.csv'),
             ('next2060_v2', g('next2060*next2060-oof'), 'oof.csv', 'test.csv'),
             ('vedant26s', g('vedant*'), 'gpt2_oof.parquet', 'gpt2_test.parquet'),
             ('zhurunda', g('zhurunda*'), 'oof_predictions.parquet', 'test_predictions.parquet'),
             ('manmandeai', g('manmandeai*') / 'S6E12-Dataset', 'oof/predictions.parquet', 'test/predictions.parquet')]
    for src, p, a, b in specs:
        o, t = rd(p / a), rd(p / b)
        for df, ids in ((o, tr_id), (t, te_id)):
            assert len(df) == len(ids) and ('id' not in df or (df['id'].to_numpy() == ids).all()), (src, 'ids')
        for c in ('fold', 'fold_id'):
            if c in o:
                assert pd.crosstab(o[c].to_numpy(), f5).gt(0).sum().eq(1).all(), (src, 'folds')
        yield src, o, t


def candidates():
    """name -> (function returning OOF, function returning test)"""
    out = {}
    def npy(name, o, t):
        if o.exists() and t.exists():
            out[name] = (lambda o=o: np.load(o), lambda t=t: np.load(t))
    for src, o, t in tables():
        for c in o.columns:
            if c in t.columns and c not in ('id', 'fold', 'fold_id', 'attrition', 'target') and pd.api.types.is_numeric_dtype(o[c]):
                out[f'{src}/{c}'] = (lambda o=o, c=c: o[c].to_numpy(), lambda t=t, c=c: t[c].to_numpy())
    p = next(PUB.glob('noir1112*'))
    for q in p.glob('oof_*.csv'):
        m = q.stem[4:]
        def read(path, ids):
            s = pd.read_csv(path).set_index('id').pred.reindex(ids); assert s.notna().all(); return s.to_numpy()
        out[f'noir1112/{m}'] = (lambda q=q: read(q, tr_id), lambda q=p / f'test_{m}.csv': read(q, te_id))
    p = next(PUB.glob('amanatar*'))
    for m, fam in pd.read_csv(p / 'members.csv')[['model', 'family']].to_numpy():
        if fam != 'meta_stack':
            npy(f'amanatar/{m}', p / f'oof_{m}.npy', p / f'test_{m}.npy')
    for slug in ('goodpjw2008*', 'superduperspacezebra*giraffe*', 'superduperspacezebra*k32*', 'superduperspacezebra*k40*',
                 'sametsssx*', 'dhananjayk2609*', 'lucifer19*'):
        for p in PUB.glob(slug):
            for q in p.glob('*_oof.npy'):
                if 'tokllr' not in q.name:
                    npy(f"{p.name.split('__')[0]}/{q.stem[:-4]}", q, q.with_name(q.name.replace('_oof', '_test')))
    p = next(PUB.glob('dariushafshar*'))
    m = pd.read_csv(p / 'members.csv')
    for n in m[m.in_stack].name:
        npy(f'superbank/{n}', p / 'oof' / f'{n}.npy', p / 'test' / f'{n}.npy')
    return out


ref = to_logit(pd.read_csv(OOF_DIR / 'stack_wide.csv')[TARGET]); ref = (ref - ref.mean()) / ref.std()


def tenfold_stat(z):
    """Mean squared z-score of (first half - second half) of each 5-fold fold, by class, on the part of the model
    the stack does not explain."""
    r = z - np.polyval(np.polyfit(ref, z, 3), ref); s = []
    for k in range(5):
        a, b = np.flatnonzero(halves == k)
        for c in (0, 1):
            u, v = r[(f10 == a) & (y == c)], r[(f10 == b) & (y == c)]
            s.append((u.mean() - v.mean()) ** 2 / (u.var() / len(u) + v.var() / len(v)))
    return float(np.mean(s))


def screen(item):
    name, (fo, _) = item
    o = to_logit(fo())
    if len(o) != len(y) or not np.isfinite(o).all():
        return name, np.nan, np.nan, None
    z = (o - o.mean()) / o.std()
    return name, roc_auc_score(y, z), tenfold_stat(z), z[::7].astype(np.float32)


def main():
    cands = candidates()
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(screen, cands.items()))
    Zs = d['Z'][::7]; Zs = Zs - Zs.mean(0); Zs /= np.linalg.norm(Zs, axis=0)
    kept, rows = [Zs], []
    names_kept = list(old)
    for name, auc, stat, s in sorted(res, key=lambda r: -np.nan_to_num(r[1])):
        why, close, c = '', '', np.nan
        if s is None: why = 'shape/NaN'
        elif LEVEL2.search(name): why = 'stack/blend'
        elif OTHER_FOLDS.search(name): why = 'other folds (declared)'
        elif stat > MAX_STAT: why = 'other folds (measured)'
        elif not MIN_AUC <= auc <= MAX_AUC: why = 'AUC'
        else:
            s = s - s.mean(); s /= np.linalg.norm(s)
            cc = np.concatenate([s @ K for K in kept]); j = int(cc.argmax()); c, close = float(cc[j]), names_kept[j]
            if c > DUP_CORR: why = 'duplicate'
            else: kept.append(s[:, None]); names_kept.append(name)
        rows.append((name, auc, stat, why or 'KEEP', c, close))
    t = pd.DataFrame(rows, columns=['name', 'auc', 'tenfold_stat', 'status', 'max_corr', 'closest'])
    t.to_csv(DATA / 'pool_v2_screen.csv', index=False)
    print(t.status.value_counts().to_string())
    if '--write' in sys.argv:
        new = names_kept[len(old):]
        Z = np.empty((len(y), len(names_kept)), np.float32); Zt = np.empty((len(te_id), len(names_kept)), np.float32)
        Z[:, :len(old)], Zt[:, :len(old)] = d['Z'], d['Zt']
        for j, n in enumerate(new, len(old)):
            o, te = (to_logit(fn()) for fn in cands[n]); mu, sd = o.mean(), o.std()
            assert len(te) == len(te_id) and np.isfinite(te).all(), n
            Z[:, j], Zt[:, j] = (o - mu) / sd, (te - mu) / sd
        q = pd.DataFrame({'shift': Zt[:, len(old):].mean(0), 'sd': Zt[:, len(old):].std(0)}, index=new)
        print("test vs OOF scale, most different new members:"); print(q[(q['shift'].abs() > .03) | ((q.sd - 1).abs() > .05)].round(3).to_string())
        auc = np.r_[d['auc'], t.set_index('name').auc.reindex(new)]
        np.savez(DATA / 'public_pool_v2.npz', Z=Z, Zt=Zt, y=y, folds=f5, names=np.array(names_kept), auc=auc, n_old=len(old))
        print(f"wrote public_pool_v2.npz: {len(old)} old + {len(new)} new")


if __name__ == '__main__':
    main()
