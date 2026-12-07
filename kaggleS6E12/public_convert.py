"""Convert public OOF banks with table layouts (csv / parquet / folders of .npy) into the layout public_pool.py reads:
data/public/<dataset>/oof_predictions.npz and test_predictions.npz, with an 'id' array and one array per member,
in train / test id order. Single-member .npy pairs (<name>_oof.npy + <name>_test.npy) need no conversion.

Blends, stacks, shuffled-label controls and other people's submissions are left out on purpose (see SKIP / the
per-dataset column choices). Any fold column a dataset ships is checked against data/folds.csv.
Needs pyarrow for parquet (run with a Python that has it).
"""
from pathlib import Path
import numpy as np, pandas as pd

PUB = Path('data/public')
tr_id = pd.read_csv('data/train.csv', usecols=['id']).id.to_numpy()
te_id = pd.read_csv('data/test.csv', usecols=['id']).id.to_numpy()
ours = pd.read_csv('data/folds.csv').set_index('id').fold.reindex(tr_id).to_numpy()


def check_folds(name, fold, ids=None):
    fold = np.asarray(fold)
    if ids is not None:
        fold = pd.Series(fold, index=ids).reindex(tr_id).to_numpy()
    same = pd.crosstab(fold, ours).max(axis=1).sum() / len(ours)      # same split up to fold relabelling
    assert same == 1.0, f"{name}: folds differ from ours ({same:.4f})"


def align(df, ids_target):
    if 'id' in df.columns:
        df = df.set_index('id').reindex(ids_target)
        assert df.notna().all().all(), 'ids missing'
        return df
    assert len(df) == len(ids_target)
    return df.set_index(pd.Index(ids_target))


def save(d, oof, test):
    cols = [c for c in oof.columns if c in test.columns]
    np.savez(PUB / d / 'oof_predictions.npz', id=tr_id, **{c: oof[c].to_numpy(np.float32) for c in cols})
    np.savez(PUB / d / 'test_predictions.npz', id=te_id, **{c: test[c].to_numpy(np.float32) for c in cols})
    print(f"{d}: {len(cols)} members")


rp = lambda p: pd.read_parquet(p) if str(p).endswith('.parquet') else pd.read_csv(p)

# aphoristicartist: oof.parquet / test.parquet, one column per member
d = 'aphoristicartist__s6e12-oof-library'
o, t = rp(PUB / d / 'oof.parquet'), rp(PUB / d / 'test.parquet')
check_folds(d, o.fold_id, o.id)
save(d, align(o.drop(columns=['fold_id']), tr_id), align(t, te_id))

# georgymamarin: oof/test and lab_oof/lab_test (controls_oof = shuffled-label controls: left out)
d = 'georgymamarin__s6e12-oof-test-predictions-16-models-one-split'
o = rp(PUB / d / 'oof.parquet'); check_folds(d, o.fold, o.id)
lo = rp(PUB / d / 'lab_oof.parquet'); check_folds(d, lo.fold, lo.id)
o = align(o.drop(columns=['fold']), tr_id).join(align(lo.drop(columns=['fold']), tr_id).add_prefix('lab_'))
t = align(rp(PUB / d / 'test.parquet'), te_id).join(align(rp(PUB / d / 'lab_test.parquet'), te_id).add_prefix('lab_'))
save(d, o, t)

# noir1112: oof_<m>.csv (id, fold, target, pred) / test_<m>.csv (id, pred)
d = 'noir1112__s6e12-attrition-oof-and-test-prediction-bank'
oo, tt = {}, {}
for m in ['catboost', 'lgbm']:
    o = rp(PUB / d / f'oof_{m}.csv'); check_folds(d, o.fold, o.id)
    oo[m] = align(o[['id', 'pred']], tr_id).pred; tt[m] = align(rp(PUB / d / f'test_{m}.csv')[['id', 'pred']], te_id).pred
save(d, pd.DataFrame(oo), pd.DataFrame(tt))

# sanikamal: per-model logit_* columns (oof_prob / oof_logit = his blend: left out)
d = 'sanikamal__s6e12-employee-attrition-oof-and-test-logits'
o, t = rp(PUB / d / 'oof_predictions_v2.csv'), rp(PUB / d / 'test_logits_v2.csv')
keep = lambda df: df[['id'] + [c for c in df.columns if c.startswith('logit_')]]
save(d, align(keep(o), tr_id), align(keep(t), te_id))

# sirrajnish: oof_lgb_deep / oof_lgb_shallow (oof_blend left out)
d = 'sirrajnish__s6e12-lightgbm-oof-and-test-predictions'
o, t = rp(PUB / d / 'oof_predictions.csv'), rp(PUB / d / 'test_predictions.csv')
o = align(o[['id', 'oof_lgb_deep', 'oof_lgb_shallow']], tr_id).rename(columns=lambda c: c[4:])
t = align(t[['id', 'pred_lgb_deep', 'pred_lgb_shallow']], te_id).rename(columns=lambda c: c[5:])
save(d, o, t)

# zhurunda: parquet in train order with a fold column, no id
d = 'zhurunda__s6e12-attrition-oof-bank'
o, t = rp(PUB / d / 'oof_predictions.parquet'), rp(PUB / d / 'test_predictions.parquet')
check_folds(d, o.fold)
save(d, align(o.drop(columns=['fold']), tr_id), align(t, te_id))

# sametsssx: npy pairs (read directly by public_pool.py); just check its folds
d = 'sametsssx__s6e12-oof-bank-glmboost-token-te'
f = rp(PUB / d / 'folds.csv'); check_folds(d, f.fold, f.id); print(f"{d}: folds OK (npy pairs)")

# dariushafshar: oof/<name>.npy + test/<name>.npy (other_folds/ and stack/ left out)
d = 'dariushafshar__s6e12-oof-super-bank'
check_folds(d, np.load(PUB / d / 'folds_skf5_seed42.npy'))
names = sorted(p.stem for p in (PUB / d / 'oof').glob('*.npy') if (PUB / d / 'test' / p.name).exists())
o = pd.DataFrame({n: np.load(PUB / d / 'oof' / f'{n}.npy').astype(np.float32) for n in names}, index=tr_id)
t = pd.DataFrame({n: np.load(PUB / d / 'test' / f'{n}.npy').astype(np.float32) for n in names}, index=te_id)
save(d, o, t)
