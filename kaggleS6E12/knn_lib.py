"""Exact kNN on CPU with torch (chunked matmul + topk), and the features built from it."""
import numpy as np
import torch


def knn(Q, R, k, chunk=256, exclude_self=False):
    """Indices (int64) and squared distances (float32) of the k nearest rows of R for every row of Q (Euclidean).
    Q, R: float32 arrays. With exclude_self, Q must be R and each row's own index is skipped."""
    Qt, Rt = torch.from_numpy(np.ascontiguousarray(Q)), torch.from_numpy(np.ascontiguousarray(R))
    rn = (Rt * Rt).sum(1)[None, :]
    RT = Rt.T.contiguous()
    kk = k + 1 if exclude_self else k
    idx = np.empty((len(Q), k), np.int64)
    dist = np.empty((len(Q), k), np.float32)
    with torch.no_grad():
        for i in range(0, len(Q), chunk):
            q = Qt[i:i + chunk]
            d = torch.addmm(rn, q, RT, alpha=-2.0)       # |r|^2 - 2 q.r; + |q|^2 is constant per row: added after topk
            v, j = torch.topk(d, kk, dim=1, largest=False)
            v = v + (q * q).sum(1, keepdim=True)
            if exclude_self:
                own = torch.arange(i, i + len(q))[:, None]
                keep = j != own
                # drop the own index if present, else the farthest
                keep[keep.all(1), -1] = False
                j, v = j[keep].view(len(q), k), v[keep].view(len(q), k)
            idx[i:i + len(q)], dist[i:i + len(q)] = j.numpy(), v.clamp_min(0).numpy()
    return idx, dist


def knn_features(idx, dist, y_ref, ks, prior, smooth=0.0):
    """Target share among the first k neighbours (as a logit, optionally smoothed toward prior), for each k,
    plus the mean distance to the first k neighbours for the largest k."""
    yn = y_ref[idx].astype(np.float32)
    cs = np.cumsum(yn, 1)
    out, names = [], []
    for k in ks:
        p = (cs[:, k - 1] + smooth * prior) / (k + smooth)
        p = np.clip(p, 0.5 / (k + 1), 1 - 0.5 / (k + 1))
        out.append(np.log(p / (1 - p)))
        names.append(f'knn_te{k}')
    out.append(np.sqrt(dist[:, :max(ks)]).mean(1))
    names.append(f'knn_dist{max(ks)}')
    return np.column_stack(out).astype(np.float32), names
