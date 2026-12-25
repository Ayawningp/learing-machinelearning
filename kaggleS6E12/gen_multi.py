"""One target-first generative transformer trained on 4 fixed column orders, keeping every field's score.

Each row becomes 39 tokens (one-decimal numbers as integer + decimal, income as chunk + tail, other columns as one) after
the label. A causal transformer learns P(fields | attrition); a token's score is log P(token | 1, earlier tokens) -
log P(token | 0, earlier tokens). Every training row draws one of the 4 orders, and a learned embedding says which.
Each order is scored exactly, so there is no sampling noise. Recipe: jinusun's CC0 generative model, with the
four-order network and per-field scores as described by sametsssx (discussion 767071), here on the shared 5 folds.

Orders: csv, rev (csv reversed), drv (strongest columns first), drv_last (strongest columns last).
Fixed number of epochs, last epoch kept: held-out rows are never used for any choice.

Usage: python gen_multi.py check             correctness checks and speed (about a minute), writes nothing
       python gen_multi.py                   train the missing folds, then write the members
       options: --d 192 --layers 4 --heads 6 --epochs 20 --bs 1024 --seed 0 --folds 0,1
Folds are cached in data/gen_multi/<name>_fold<k>.npz (idx, oof, test: rows x orders x tokens), so a stopped run
resumes. Members, in oof/ and submissions/: <name> (mean of the orders) and <name>_field (logistic regression on the 39
field scores + 4 order scores, fitted without the scored fold).
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import DATA, OOF_DIR, SUB_DIR, TARGET

ap = argparse.ArgumentParser()
ap.add_argument('mode', nargs='?', default='train', choices=['train', 'check'])
for k, v in dict(d=192, layers=4, heads=6, epochs=20, bs=1024, seed=0).items():
    ap.add_argument(f'--{k}', type=int, default=v)
ap.add_argument('--lr', type=float, default=2e-3)
ap.add_argument('--folds', default='0,1,2,3,4')
args = ap.parse_args(None if __name__ == '__main__' else [])     # gen_custom.py imports this file
D, BS = args.d, args.bs
NAME = f"gen4_d{D}l{args.layers}_e{args.epochs}_s{args.seed}"
OUT = DATA / 'gen_multi'
DEV = 'cuda'                                   # about 100x too slow on the CPU
torch.set_float32_matmul_precision('high')
T0 = time.time()


def log(*m):
    print(f"[{time.time() - T0:6.0f}s]", *m, flush=True)


# ---- data -> tokens ----
tr, te = pd.read_csv(DATA / 'train.csv'), pd.read_csv(DATA / 'test.csv')
y, n = (tr[TARGET] == 'Yes').to_numpy().astype(int), len(tr)
folds = tr[['id']].merge(pd.read_csv(DATA / 'folds.csv'), on='id', how='left', validate='1:1').fold.to_numpy()
F = [c for c in te.columns if c != 'id']
both = pd.concat([tr[F], te[F]], ignore_index=True)
subs, field = [], {}                           # token columns; field -> its token positions
for c in F:
    s = both[c]
    if s.dtype.kind == 'f':
        v = np.round(s.to_numpy() * 10).astype(np.int64); parts = [v // 10, v % 10]
    elif c == 'monthly_income':
        v = s.to_numpy().astype(np.int64); five = v >= 10000
        parts = [np.where(five, v // 100, v // 10) + 100000 * five, np.where(five, v % 100, v % 10) + 1000 * five]
    else:
        parts = [s.astype(str).to_numpy()]
    field[c] = list(range(len(subs), len(subs) + len(parts)))
    subs += [pd.factorize(p)[0] for p in parts]
NS = len(subs)
sizes = [int(c.max()) + 1 for c in subs]
offs = np.r_[2, 2 + np.cumsum(sizes)[:-1]]     # ids 0 and 1 are the label
V = 2 + sum(sizes)
TOK = torch.tensor(np.stack([c + o for c, o in zip(subs, offs)], 1), device=DEV)
MASK = torch.full((NS, V), -1e4, device=DEV)   # a position can only produce its own column's values
for i, (o, z) in enumerate(zip(offs, sizes)):
    MASK[i, o:o + z] = 0

DRIVERS = ['burnout_score', 'engagement_score', 'manager_support_score', 'years_since_promotion', 'salary_hike_pct',
           'perceived_ai_job_risk', 'overtime_hours_per_week', 'work_mode', 'work_life_balance_score',
           'monthly_income', 'job_level', 'stock_option_level']       # docs/DISCOVERIES.md, "What drives attrition"
assert set(DRIVERS) <= set(F), set(DRIVERS) - set(F)
drv = DRIVERS + [c for c in F if c not in DRIVERS]
ORDERS = {'csv': F, 'rev': F[::-1], 'drv': drv, 'drv_last': drv[::-1]}
ORDT = torch.tensor([[p for c in o for p in field[c]] for o in ORDERS.values()], device=DEV)
M = len(ORDERS)
assert all(sorted(o) == list(range(NS)) for o in ORDT.tolist())


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2, self.drop = nn.LayerNorm(D), nn.LayerNorm(D), nn.Dropout(0.1)
        self.qkv, self.out = nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.ff = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Dropout(0.1), nn.Linear(4 * D, D))

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, args.heads, D // args.heads).permute(2, 0, 3, 1, 4)
        a = Fn.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.1 if self.training else 0.0)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.ff(self.n2(x)))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok, self.slot = nn.Embedding(V, D), nn.Embedding(NS, D)
        self.pos, self.which = nn.Embedding(NS, D), nn.Embedding(M, D)
        self.blocks = nn.ModuleList(Block() for _ in range(args.layers))
        self.norm, self.head = nn.LayerNorm(D), nn.Linear(D, V)

    def forward(self, tokens, label, oi):
        """log P(token | label, earlier tokens), rows x tokens, in the order that was read"""
        o = ORDT[oi]; t = torch.gather(tokens, 1, o)
        x = self.tok(torch.cat([label[:, None], t[:, :-1]], 1)) + self.slot(o) + self.pos.weight + self.which(oi)[:, None]
        for b in self.blocks:
            x = b(x)
        lg = self.head(self.norm(x)).float() + MASK[o]
        return -Fn.cross_entropy(lg.reshape(-1, V), t.reshape(-1), reduction='none').view(len(t), NS)


def amp():
    return torch.autocast('cuda', dtype=torch.bfloat16)


@torch.no_grad()
def score(net, rows):
    """rows x orders x tokens log-likelihood ratios, tokens in csv position whatever the order read"""
    net.eval(); out = np.zeros((len(rows), M, NS), np.float32)
    for i in range(0, len(rows), 4096):
        t = TOK[torch.as_tensor(rows[i:i + 4096], device=DEV)]; one = torch.ones(len(t), dtype=torch.long, device=DEV)
        for m in range(M):
            with amp():
                l = net(t, one, one * m) - net(t, one * 0, one * m)
            out[i:i + len(t), m] = torch.empty_like(l).scatter_(1, ORDT[m].expand(len(t), -1), l).cpu().numpy()
    net.train(); return out


Y = torch.tensor(y, device=DEV)


def make(steps):
    net = Net().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    return net, opt, torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps + 1, pct_start=0.05)


def step(net, opt, sched, r):
    with amp():
        loss = -net(TOK[r], Y[r], torch.randint(0, M, (len(r),), device=DEV)).mean()
    opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step(); sched.step(); return loss


def check():
    a, b = np.flatnonzero(folds != 0), np.flatnonzero(folds == 0)
    torch.manual_seed(0); net, opt, sched = make(700); at = torch.tensor(a, device=DEV)
    for i in range(700):
        if i == 100:
            torch.cuda.synchronize(); t = time.time()
        loss = step(net, opt, sched, at[torch.randint(0, len(at), (BS,), device=DEV)])
        if i in (0, 100, 699):
            log(f"step {i}: loss {loss.item():.4f}")
    torch.cuda.synchronize(); ms = (time.time() - t) / 600 * 1000
    net.eval()
    with torch.no_grad():                      # changing the tokens read from place p on must not move earlier scores
        x = TOK[at[:256]]; one = torch.ones(256, dtype=torch.long, device=DEV); p = 20
        for m in range(M):
            z = x.clone(); late = ORDT[m][p:]; z[:, late] = TOK[at[256:512]][:, late]
            u, w = net(x, one, one * m), net(z, one, one * m)
            assert (u[:, :p] - w[:, :p]).abs().max() < 1e-3 and (u[:, p:] - w[:, p:]).abs().max() > 0.01, "not causal"
            assert torch.isfinite(u).all() and (u <= 1e-4).all()
    log("causal in all 4 orders")
    net.train(); t = time.time(); s = score(net, b[:40960]); us = (time.time() - t) / 40960
    q = s.sum(2); yb = y[b[:40960]]
    log("AUC after 700 steps: mean", round(roc_auc_score(yb, q.mean(1)), 4),
        {k: round(roc_auc_score(yb, q[:, j]), 4) for j, k in enumerate(ORDERS)})
    ep = ms / 1000 * (len(a) // BS)
    fold = (ep * args.epochs + us * (len(b) + len(te))) / 60
    log(f"{NAME}: {ms:.1f} ms/step, {ep:.0f} s/epoch, scoring {us * (len(b) + len(te)):.0f} s, "
        f"{fold:.0f} min/fold, {fold * 5 / 60:.1f} h for 5 folds; GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


def train():
    OUT.mkdir(exist_ok=True)
    for k in map(int, args.folds.split(',')):
        path = OUT / f'{NAME}_fold{k}.npz'
        if path.exists():
            log(f"fold {k}: cached"); continue
        a, b = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        torch.manual_seed(1000 * args.seed + k); at = torch.tensor(a, device=DEV)
        net, opt, sched = make(args.epochs * (len(a) // BS))
        for ep in range(args.epochs):
            perm = at[torch.randperm(len(at), device=DEV)]; tot = 0.0
            for i in range(0, len(perm) - BS + 1, BS):
                tot = tot + step(net, opt, sched, perm[i:i + BS]).detach()
            tot = float(tot) / (len(perm) // BS)
            assert np.isfinite(tot), "loss is not finite"
            log(f"fold {k} epoch {ep + 1}/{args.epochs}: train loss {tot:.5f}")
        s, t = score(net, b), score(net, n + np.arange(len(te)))
        assert np.isfinite(s).all() and np.isfinite(t).all()
        tmp = path.with_suffix('.tmp.npz'); np.savez(tmp, idx=b, oof=s, test=t); tmp.replace(path)
        q = s.sum(2)
        log(f"fold {k} DONE: mean {roc_auc_score(y[b], q.mean(1)):.6f}",
            {o: round(roc_auc_score(y[b], q[:, j]), 6) for j, o in enumerate(ORDERS)})


def save(name, oof, test):
    sig = lambda m: 1 / (1 + np.exp(-m))
    pd.DataFrame({'id': tr.id, TARGET: sig(oof)}).to_csv(OOF_DIR / f'{name}.csv', index=False)
    pd.DataFrame({'id': te.id, TARGET: sig(test)}).to_csv(SUB_DIR / f'{name}.csv', index=False)
    fa = [roc_auc_score(y[folds == k], oof[folds == k]) for k in range(5)]
    log(f"{name}: OOF AUC {roc_auc_score(y, oof):.6f}, folds {np.round(fa, 6).tolist()}")


def members():
    paths = [OUT / f'{NAME}_fold{k}.npz' for k in range(5)]
    if not all(p.exists() for p in paths):
        return log("not all folds are done yet")
    A, B = np.zeros((n, NS + M), np.float32), np.zeros((5, len(te), NS + M), np.float32)
    feats = lambda s: np.hstack([s.mean(1), s.sum(2)])                  # 39 field scores (mean of orders) + 4 order scores
    prior = np.log(y.mean() / (1 - y.mean()))
    for k, p in enumerate(paths):
        z = np.load(p); assert (folds[z['idx']] == k).all(); A[z['idx']] = feats(z['oof']); B[k] = feats(z['test'])
    for j, o in enumerate(ORDERS):
        log(f"  order {o}: OOF AUC {roc_auc_score(y, A[:, NS + j]):.6f}")
    save(NAME, prior + A[:, NS:].mean(1), prior + B[:, :, NS:].mean((0, 2)))
    oof, test = np.zeros(n), np.zeros(len(te))
    for k in range(5):
        a, b = folds != k, folds == k; mu, sd = A[a].mean(0), A[a].std(0) + 1e-6
        lr = LogisticRegression(C=0.01, solver='newton-cholesky', max_iter=200).fit((A[a] - mu) / sd, y[a])
        oof[b] = lr.decision_function((A[b] - mu) / sd); test += lr.decision_function((B.mean(0) - mu) / sd) / 5
    save(NAME + '_field', oof, test)


if __name__ == '__main__':
    if args.mode == 'check':
        check()
    else:
        log(f"{NAME}: {len(F)} columns, {NS} tokens, vocabulary {V}, orders {list(ORDERS)}")
        train(); members()
