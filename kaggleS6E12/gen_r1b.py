"""Fixed-order generative transformer with dimitriostsiakoulias' tokenization and training, as far as his member
descriptions (members.csv, m018-m038) give them. gen_multi.py's network with one fixed column order (csv reversed).

Token schemes (every scheme is bijective: the tokens give back the exact value, except for a handful of
values with two decimals, which are rounded to one as in gen_multi.py):
  lead      as in gen_multi.py: whole number then decimal; income = first three digits, then the rest. 39 tokens
  dec       the decimal is read before the whole number; income as in lead. 39 tokens
  dec1000   dec, with income in chunks of three digits: thousands, then the last three. 39 tokens
  dec40     dec, with income in three tokens: thousands, hundreds, last two. 40 tokens
  hybrid    dec40, and the last 2 of the 10 epochs add 0.25 x the log loss of the score itself as a Yes/No prediction
His split of the income is not published in detail; dec1000 and dec40 are the two readings of it.
Each run gives two members: the last weights, and their running average (EMA 0.998). He averages his two best
checkpoints; here the number of epochs is fixed, so held-out rows are never used for a choice.

Usage: python gen_r1b.py check                                 correctness checks and speed, writes nothing
       python gen_r1b.py lead dec dec1000 dec40 hybrid [--folds 0 1] [--seed 0]
Outputs: data/gen_r1b/<scheme>_s<seed>_fold<k>.npz (idx, and rows x tokens log-likelihood ratios: last, ema, test_last, test_ema)
"""
import argparse
import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score

import gen_multi as g
from gen_multi import BS, D, DEV, F, amp, folds, log, n, te, y

SCHEMES, EPOCHS, LR, DECAY, WEIGHT = ('lead', 'dec', 'dec1000', 'dec40', 'hybrid'), 10, 2e-3, 0.998, 0.25
OUT = g.DATA / 'gen_r1b'
Y = torch.tensor(y, device=DEV)
PRIOR = float(np.log(y.mean() / (1 - y.mean())))


def tokens(scheme):
    """rows x tokens in reading order, the first id and the number of ids of every token; ids 0 and 1 are the label"""
    parts = []
    for c in F[::-1]:
        s = g.both[c]
        if s.dtype.kind == 'f':
            v = np.round(s.to_numpy() * 10).astype(np.int64); p = [v // 10, v % 10]
            p = p if scheme == 'lead' else p[::-1]
        elif c == 'monthly_income':
            v = s.to_numpy().astype(np.int64); five = v >= 10000
            if scheme in ('lead', 'dec'):
                p = [np.where(five, v // 100, v // 10) + 100000 * five, np.where(five, v % 100, v % 10) + 1000 * five]
            else:
                p = [v // 1000, v % 1000] if scheme == 'dec1000' else [v // 1000, v // 100 % 10, v % 100]
        else:
            p = [s.astype(str).to_numpy()]
        p = [np.unique(q, return_inverse=True)[1] for q in p]
        key = np.zeros(len(s), np.int64)
        for q in p:
            key = key * (q.max() + 1) + q
        k, v = np.unique(key, return_inverse=True)[1], np.unique((s.round(1) if s.dtype.kind == 'f' else s).to_numpy().astype(str), return_inverse=True)[1]
        assert k.max() == v.max() and len(np.unique(k * (v.max() + 1) + v)) == k.max() + 1, f"{c}: tokens and values do not match one to one"
        parts += p
    sizes = np.array([q.max() + 1 for q in parts]); first = 2 + np.r_[0, np.cumsum(sizes)[:-1]]
    return torch.tensor(np.stack(parts, 1) + first, device=DEV), first, sizes


class Net(nn.Module):
    def __init__(self, first, sizes):
        super().__init__()
        self.L, self.V = len(sizes), int(2 + sizes.sum())
        self.tok, self.pos = nn.Embedding(self.V, D), nn.Embedding(self.L, D)      # one order: a place is a column
        self.blocks = nn.ModuleList(g.Block() for _ in range(4))
        self.norm, self.head = nn.LayerNorm(D), nn.Linear(D, self.V)
        mask = torch.full((self.L, self.V), -1e4)
        for i, (o, z) in enumerate(zip(first, sizes)):
            mask[i, o:o + z] = 0
        self.register_buffer('mask', mask)

    def forward(self, t, label):
        """log P(token | label, earlier tokens), rows x tokens"""
        x = self.tok(torch.cat([label[:, None], t[:, :-1]], 1)) + self.pos.weight
        for b in self.blocks:
            x = b(x)
        lg = self.head(self.norm(x)).float() + self.mask
        return -Fn.cross_entropy(lg.reshape(-1, self.V), t.reshape(-1), reduction='none').view(len(t), self.L)


def setup(first, sizes, steps):
    net = Net(first, sizes).to(DEV); ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01, fused=True)
    return net, ema, opt, torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps + 1, pct_start=0.05)


def step(net, ema, opt, sched, t, lab, yes_no):
    with amp():
        own = net(t, lab); loss = -own.mean(); bce = torch.zeros((), device=DEV)
        if yes_no:
            gap = (own - net(t, 1 - lab)).sum(1)                   # evidence for the true label
            bce = Fn.softplus(-(gap + PRIOR * (2 * lab - 1))).mean()
    opt.zero_grad(set_to_none=True); (loss + WEIGHT * bce).backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step(); sched.step()
    with torch.no_grad():
        torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - DECAY)
    return torch.stack([loss.detach(), bce.detach()])


@torch.no_grad()
def score(net, T, rows):
    was = net.training; net.eval(); out = np.zeros((len(rows), T.shape[1]), np.float32)
    for i in range(0, len(rows), 4096):
        t = T[torch.as_tensor(rows[i:i + 4096], device=DEV)]; one = torch.ones(len(t), dtype=torch.long, device=DEV)
        with amp():
            out[i:i + len(t)] = (net(t, one) - net(t, one * 0)).cpu().numpy()
    net.train(was); return out


def check():
    a, b = np.flatnonzero(folds != 0), np.flatnonzero(folds == 0)[:20480]; at = torch.tensor(a, device=DEV)
    for scheme in SCHEMES:
        T, first, sizes = tokens(scheme); torch.manual_seed(0); net, ema, opt, sched = setup(first, sizes, 150)
        for i in range(150):
            if i == 30:
                torch.cuda.synchronize(); s = time.time()
            r = at[torch.randint(0, len(at), (BS,), device=DEV)]; l = step(net, ema, opt, sched, T[r], Y[r], scheme == 'hybrid')
        torch.cuda.synchronize(); ms = (time.time() - s) / 120 * 1000
        net.eval(); x, one, p = T[at[:256]], torch.ones(256, dtype=torch.long, device=DEV), 20
        with torch.no_grad():
            z = x.clone(); z[:, p:] = T[at[256:512], p:]; u, w = net(x, one), net(z, one)
            assert (u[:, :p] - w[:, :p]).abs().max() < 1e-3 < 0.01 < (u[:, p:] - w[:, p:]).abs().max(), "not causal"
        ep = ms / 1000 * (len(a) // BS) / 60
        log(f"{scheme}: {T.shape[1]} tokens, {net.V} ids, one to one, causal; losses {l[0]:.4f} / {l[1]:.4f}; {ms:.0f} ms/step, "
            f"{ep:.1f} min per epoch; AUC after 150 steps {roc_auc_score(y[b], score(net, T, b).sum(1)):.4f}")


def train(schemes, fold_list, seed):
    OUT.mkdir(exist_ok=True)
    for k in fold_list:
        for scheme in schemes:
            path = OUT / f'{scheme}_s{seed}_fold{k}.npz'
            if path.exists():
                log(f"{scheme} fold {k}: cached"); continue
            a, b = np.flatnonzero(folds != k), np.flatnonzero(folds == k); at = torch.tensor(a, device=DEV)
            T, first, sizes = tokens(scheme); torch.manual_seed(1000 * seed + k); per = len(a) // BS
            net, ema, opt, sched = setup(first, sizes, EPOCHS * per)
            for ep in range(EPOCHS):
                perm, tot = at[torch.randperm(len(at), device=DEV)], 0
                for i in range(per):
                    r = perm[i * BS:(i + 1) * BS]; tot = tot + step(net, ema, opt, sched, T[r], Y[r], scheme == 'hybrid' and ep >= EPOCHS - 2)
                tot = (tot / per).tolist(); assert np.isfinite(tot).all(), "loss is not finite"
                if ep in (0, 4, 7, 9):
                    log(f"{scheme} fold {k} epoch {ep + 1}: row loss {tot[0]:.5f}, Yes/No loss {tot[1]:.5f}")
            out = {q + m: score(w, T, r) for m, w in (('last', net), ('ema', ema)) for q, r in (('', b), ('test_', n + np.arange(len(te))))}
            assert all(np.isfinite(v).all() for v in out.values())
            tmp = path.with_suffix('.tmp.npz'); np.savez(tmp, idx=b, **out); tmp.replace(path)
            log(f"{scheme} fold {k} DONE: AUC last {roc_auc_score(y[b], out['last'].sum(1)):.6f}, running average {roc_auc_score(y[b], out['ema'].sum(1)):.6f}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', nargs='+', choices=('check',) + SCHEMES)
    ap.add_argument('--folds', type=int, nargs='+', default=[0]); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    check() if a.what == ['check'] else train(a.what, a.folds, a.seed)
