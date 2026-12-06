"""Fold 0: kNN target-mean AUC (held-out rows vs training rows) in several distance spaces.
Run from kaggleS6E12/ (about 7 min per space on CPU). Saves each space's features to data/knn_f0_<space>.npy."""
import sys, time
sys.path.insert(0, '.')
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from common import load_data
from features import build_keys, _rate, target_encode_fold
from knn_lib import knn, knn_features

torch.set_num_threads(12)
train, test, y, features, cats = load_data()
folds = train.fold.to_numpy()
tr, va = np.flatnonzero(folds != 0), np.flatnonzero(folds == 0)
nums = [c for c in features if c not in cats]
X = train[nums].to_numpy(np.float64)

def std(A):
    A = A.astype(np.float64); m, s = A[tr].mean(0), A[tr].std(0) + 1e-9
    return ((A - m) / s).astype(np.float32)

oh = pd.get_dummies(train[cats].astype(str), dtype=np.float32).to_numpy()
rank = np.column_stack([pd.Series(X[:, j]).rank(pct=True).to_numpy() for j in range(X.shape[1])])

# per-column TE logits (single raw columns), refs in-sample (only tr labels), queries from tr rates
full = pd.concat([train[features], test[features]], ignore_index=True)
codes = np.column_stack([pd.factorize(full[c])[0] for c in features])[:len(train)]
yt = y[tr].astype(np.float64); prior = yt.mean()
TE = np.empty((len(train), len(features)))
for j in range(len(features)):
    m = codes[:, j].max() + 1
    r = _rate(codes[tr, j], yt, m, prior, 20.0)
    TE[:, j] = np.log(r / (1 - r))[codes[:, j]]
# weight each TE column by its univariate AUC strength (|AUC-0.5|) -> distances dominated by strong columns
w = np.array([abs(roc_auc_score(y[tr], TE[tr, j]) - 0.5) for j in range(len(features))])

spaces = {
    'raw_std+oh': np.hstack([std(X), oh]),
    'rank+oh': np.hstack([std(rank), oh]),
    'te_std': std(TE),
    'te_wtd': std(TE) * (w / w.max()).astype(np.float32),
}
KS = [10, 30, 80, 200]
for name, S in spaces.items():
    t = time.time()
    idx, dist = knn(S[va], S[tr], max(KS))
    F, cols = knn_features(idx, dist, y[tr], KS, prior)
    aucs = ' '.join(f'{c}={roc_auc_score(y[va], F[:, i]):.4f}' for i, c in enumerate(cols))
    print(f'{name:12s} dim {S.shape[1]:3d} {time.time() - t:5.0f}s  {aucs}', flush=True)
    np.save(f'data/knn_f0_{name}.npy', F)
