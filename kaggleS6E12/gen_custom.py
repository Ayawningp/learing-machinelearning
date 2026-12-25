"""Custom transformer: gen_multi.py's four-order generative model plus two changes, switched on separately.

  num   numeric-aware inputs: besides its exact-value token, a number adds a smooth encoding of its size (standardized
        value, sines and cosines), so 7.6 and 7.7 are close. An integer-part token only encodes the integer part and the
        decimal token the full value, so nothing is revealed before it has been read.
  cls   a second loss, 0.2 x log loss of predicting Yes/No directly after reading the whole row. That pass gets an
        "unknown" label token, never the label.
  both

Everything else (4 orders, 192 wide, 4 layers, 20 epochs, batch 1024, last epoch kept) is gen_multi.py's; its cached
folds are the plain variant. Scores saved: `gen` rows x orders x tokens (log-likelihood ratios) and `cls` rows x orders
(Yes/No logits; only with the cls loss).

Usage: python gen_custom.py check                          correctness checks and speed, writes nothing
       python gen_custom.py --variants num,cls,both --folds 0
Outputs: data/gen_multi/cust_<variant>_s<seed>_fold<k>.npz
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score

import gen_multi as g
from gen_multi import BS, D, DEV, F, M, MASK, NS, ORDT, OUT, TOK, V, Y, amp, folds, log, n, te, y

LAMBDA, EPOCHS, LR = 0.2, 20, 2e-3
UNKNOWN = V                                     # one extra token id
vals, isnum = np.zeros((len(TOK), NS), np.float32), np.zeros(NS, bool)
for c in F:                                     # what the number is known to be once each of its tokens is read
    s = g.both[c]
    if s.dtype.kind not in 'fi':
        continue
    v = s.to_numpy().astype(np.float64); parts = [v]
    if s.dtype.kind == 'f':
        parts = [np.round(v * 10) // 10, v]
    elif c == 'monthly_income':
        parts = [np.where(v >= 10000, v // 100 * 100, v // 10 * 10), v]
    for slot, q in zip(g.field[c], parts, strict=True):
        vals[:, slot] = np.clip((q - v.mean()) / v.std(), -4, 4); isnum[slot] = True
VAL = torch.tensor(vals, device=DEV); ISNUM = torch.tensor(isnum, device=DEV)
FREQ = torch.pi * torch.tensor([0.25, 0.5, 1, 2, 4], device=DEV)


class Net(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.num, self.cls = variant in ('num', 'both'), variant in ('cls', 'both')
        self.tok, self.slot = nn.Embedding(V + 1, D), nn.Embedding(NS + 1, D)       # slot NS = "now the label"
        self.pos, self.which = nn.Embedding(NS + 1, D), nn.Embedding(M, D)
        self.blocks = nn.ModuleList(g.Block() for _ in range(4))
        self.norm, self.head = nn.LayerNorm(D), nn.Linear(D, V)
        if self.num:
            self.size = nn.Parameter(torch.randn(NS, 11, D) * 0.1)                  # per column: 11 smooth terms -> D
        if self.cls:
            self.yes = nn.Linear(D, 1)

    def body(self, rows, label, oi, length):
        o = ORDT[oi]; t = torch.gather(TOK[rows], 1, o)
        e = self.tok(t)
        if self.num:
            v = VAL[rows][..., None]; a = v * FREQ
            z = torch.einsum('bsk,skd->bsd', torch.cat([v, a.sin(), a.cos()], -1) * ISNUM[:, None], self.size)
            e = e + torch.gather(z, 1, o[..., None].expand(-1, -1, D))
        x = torch.cat([self.tok(label)[:, None], e], 1)[:, :length]
        ask = torch.cat([o, torch.full_like(o[:, :1], NS)], 1)[:, :length]          # which column comes next
        x = x + self.slot(ask) + self.pos.weight[:length] + self.which(oi)[:, None]
        for b in self.blocks:
            x = b(x)
        return self.norm(x), o, t

    def forward(self, rows, label, oi):
        """log P(token | label, earlier tokens), in the order that was read"""
        h, o, t = self.body(rows, label, oi, NS)
        lg = self.head(h).float() + MASK[o]
        return -Fn.cross_entropy(lg.reshape(-1, V), t.reshape(-1), reduction='none').view(len(t), NS)

    def classify(self, rows, oi):
        h, _, _ = self.body(rows, torch.full_like(rows, UNKNOWN), oi, NS + 1)
        return self.yes(h[:, -1]).float()[:, 0]


def setup(variant, steps):
    net = Net(variant).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01, fused=True)
    return net, opt, torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps + 1, pct_start=0.05)


def step(net, opt, sched, r):
    oi = torch.randint(0, M, (len(r),), device=DEV); bce = torch.zeros((), device=DEV)
    with amp():
        loss = -net(r, Y[r], oi).mean()
    loss.backward()
    if net.cls:
        with amp():
            bce = Fn.binary_cross_entropy_with_logits(net.classify(r, oi), Y[r].float())
        (LAMBDA * bce).backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    return torch.stack([loss.detach(), bce.detach()])


@torch.no_grad()
def score(net, rows):
    net.eval(); gen = np.zeros((len(rows), M, NS), np.float32); cls = np.zeros((len(rows), M), np.float32)
    for i in range(0, len(rows), 4096):
        r = torch.as_tensor(rows[i:i + 4096], device=DEV); one = torch.ones_like(r); s = slice(i, i + len(r))
        for m in range(M):
            with amp():
                l = net(r, one, one * m) - net(r, one * 0, one * m)
                if net.cls:
                    cls[s, m] = net.classify(r, one * m).cpu().numpy()
            gen[s, m] = torch.empty_like(l).scatter_(1, ORDT[m].expand(len(r), -1), l).cpu().numpy()
    net.train(); return gen, cls


def show(b, gen, cls):
    q = gen.sum(2).mean(1); out = {'write-the-row score': q}
    if cls.any():
        out |= {'direct Yes/No': cls.mean(1), 'average of the two': (q - q.mean()) / q.std() + (cls.mean(1) - cls.mean()) / cls.mean(1).std()}
    return {k: round(roc_auc_score(y[b], v), 6) for k, v in out.items()}


def check():
    s = g.field['burnout_score']; i = 5; x = g.both.burnout_score[i]
    z = lambda q: (q - g.both.burnout_score.mean()) / g.both.burnout_score.std(ddof=0)
    assert np.allclose(vals[i, s], [z(np.floor(x + 1e-6)), z(x)], atol=1e-4)
    a, b = np.flatnonzero(folds != 0), np.flatnonzero(folds == 0); at = torch.tensor(a, device=DEV)
    for variant in ('num', 'cls', 'both'):
        torch.manual_seed(0); net, opt, sched = setup(variant, 150)
        for i in range(150):
            if i == 30:
                torch.cuda.synchronize(); t = time.time()
            l = step(net, opt, sched, at[torch.randint(0, len(at), (BS,), device=DEV)])
        torch.cuda.synchronize(); ms = (time.time() - t) / 120 * 1000
        net.eval(); r, r2, p = at[:256], at[256:512], 20; one = torch.ones_like(r)
        with torch.no_grad():
            for m in range(M):                  # tokens AND sizes from place p on must not move earlier scores
                u = net(r, one, one * m); c = net.classify(r, one * m) if net.cls else None
                kt, kv, late = TOK[r].clone(), VAL[r].clone(), ORDT[m][p:]
                TOK[r[:, None], late] = TOK[r2][:, late]; VAL[r[:, None], late] = VAL[r2][:, late]
                w = net(r, one, one * m); c2 = net.classify(r, one * m) if net.cls else None
                TOK[r], VAL[r] = kt, kv
                assert (u[:, :p] - w[:, :p]).abs().max() < 1e-3 < (u[:, p:] - w[:, p:]).abs().max(), "not causal"
                assert c is None or (c - c2).abs().max() > 1e-3, "the Yes/No part ignores the row"
        ep = ms / 1000 * (len(a) // BS)
        log(f"{variant}: causal; losses {l.tolist()[0]:.3f} / {l.tolist()[1]:.3f}; {ms:.0f} ms/step, {ep * EPOCHS / 60:.0f} min/fold "
            f"+ scoring; after 150 steps {show(b[:20480], *score(net, b[:20480]))}")


def train(variants, fold_list, seed):
    for k in fold_list:
        for variant in variants:
            path = OUT / f'cust_{variant}_s{seed}_fold{k}.npz'
            if path.exists():
                log(f"{variant} fold {k}: cached"); continue
            a, b = np.flatnonzero(folds != k), np.flatnonzero(folds == k); at = torch.tensor(a, device=DEV)
            torch.manual_seed(1000 * seed + k); per = len(a) // BS; net, opt, sched = setup(variant, EPOCHS * per)
            for ep in range(EPOCHS):
                perm, tot = at[torch.randperm(len(at), device=DEV)], 0
                for i in range(per):
                    tot = tot + step(net, opt, sched, perm[i * BS:(i + 1) * BS])
                tot = (tot / per).tolist(); assert np.isfinite(tot).all(), "loss is not finite"
                if ep % 5 == 4 or ep == 0:
                    log(f"{variant} fold {k} epoch {ep + 1}: row loss {tot[0]:.5f}, Yes/No loss {tot[1]:.5f}")
            (gen, cls), (tg, tc) = score(net, b), score(net, n + np.arange(len(te)))
            assert all(np.isfinite(v).all() for v in (gen, cls, tg, tc))
            tmp = path.with_suffix('.tmp.npz'); np.savez(tmp, idx=b, gen=gen, cls=cls, test_gen=tg, test_cls=tc); tmp.replace(path)
            log(f"{variant} fold {k} DONE: {show(b, gen, cls)}"); del net, opt, sched


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', nargs='?', default='train', choices=['train', 'check'])
    ap.add_argument('--variants', default='num,cls,both'); ap.add_argument('--folds', default='0')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    if a.mode == 'check':
        check()
    else:
        train(a.variants.split(','), [int(k) for k in a.folds.split(',')], a.seed)
