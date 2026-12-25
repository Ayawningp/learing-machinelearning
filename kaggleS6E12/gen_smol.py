"""SmolLM2-135M (pretrained language model, Apache 2.0) fine-tuned to write a row as text, label first.

Text: "Yes" or "No", then the 27 values separated by commas, strongest columns first, e.g. "No,3.6,8.2,7.7,...".
Score = log P(row | Yes) - log P(row | No), summed over tokens and also kept per column. The output layer is limited to
the tokens that occur in the data. Fixed epochs, last weights kept; held-out rows are never used for any choice. 1% of
the training rows is set aside only to watch for overfitting.

Usage: python gen_smol.py check              correctness checks and speed (about a minute), writes nothing
       python gen_smol.py --folds 0          train; resumes from a checkpoint (every 2,000 steps)
       python gen_smol.py                    all missing folds, then write oof/ and submissions/<name>.csv
Needs data/smol/model (HuggingFaceTB/SmolLM2-135M) and data/smol/lib (pip install --target data/smol/lib transformers,
then delete lib/kernels: with it, transformers downloads and runs extra GPU code from the hub).
Outputs: data/smol/<name>_fold<k>.npz (idx, oof, test: rows x columns; the last column is the end mark).
"""
import argparse
import os
import sys
import time

os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score

from common import DATA, OOF_DIR, SUB_DIR, TARGET

HOME = DATA / 'smol'
sys.path.append(str(HOME / 'lib'))              # appended, so the venv's own numpy and torch are used
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument('mode', nargs='?', default='train', choices=['train', 'check'])
for k, v in dict(epochs=3, bs=48, seed=0).items():
    ap.add_argument(f'--{k}', type=int, default=v)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--folds', default='0,1,2,3,4')
args = ap.parse_args()
BS, NAME, DEV = args.bs, f"smol135_drv_e{args.epochs}_s{args.seed}", 'cuda'
torch.cuda.set_per_process_memory_fraction(0.9)     # fail instead of spilling into slow system memory
T0 = time.time()


def log(*m):
    print(f"[{time.time() - T0:6.0f}s]", *m, flush=True)


tr, te = pd.read_csv(DATA / 'train.csv'), pd.read_csv(DATA / 'test.csv')
y, n = (tr[TARGET] == 'Yes').to_numpy().astype(int), len(tr)
folds = tr[['id']].merge(pd.read_csv(DATA / 'folds.csv'), on='id', how='left', validate='1:1').fold.to_numpy()
F = [c for c in te.columns if c != 'id']
DRIVERS = ['burnout_score', 'engagement_score', 'manager_support_score', 'years_since_promotion', 'salary_hike_pct',
           'perceived_ai_job_risk', 'overtime_hours_per_week', 'work_mode', 'work_life_balance_score',
           'monthly_income', 'job_level', 'stock_option_level']
F = DRIVERS + [c for c in F if c not in DRIVERS]
NF = len(F)
both = pd.concat([tr[F], te[F]], ignore_index=True).astype(str)

# text -> tokens, one distinct value at a time (every value starts with its comma, so pieces never merge)
tok = AutoTokenizer.from_pretrained(HOME / 'model')
ids, owner = [], []
for j, c in enumerate(F + ['end']):
    code, u = pd.factorize(both[c]) if j < NF else (np.zeros(len(both), int), ['\n'])
    p = [tok(',' + v if j < NF else v, add_special_tokens=False).input_ids for v in u]
    a = np.full((len(u), max(map(len, p))), -1, np.int32)
    for i, v in enumerate(p):
        a[i, :len(v)] = v
    ids.append(a[code]); owner += [j] * a.shape[1]
ids, owner = np.hstack(ids), np.array(owner, np.int8)
o = np.argsort(ids < 0, 1, kind='stable')
ids, owner = np.take_along_axis(ids, o, 1), owner[o]
LEN = (ids >= 0).sum(1)
ids, owner = ids[:, :LEN.max()], owner[:, :LEN.max()]
LAB = [tok(v, add_special_tokens=False).input_ids for v in ('No', 'Yes')]
assert all(len(v) == 1 for v in LAB)
used = np.unique(ids[ids >= 0]); to_small = np.zeros(used.max() + 1, np.int64); to_small[used] = np.arange(len(used))
target = np.where(ids < 0, -100, to_small[np.maximum(ids, 0)])
IDS = torch.tensor(np.maximum(ids, 0).astype(np.int32), device=DEV)
TGT = torch.tensor(target.astype(np.int16), device=DEV)
OWN = torch.tensor(owner, device=DEV); LENT = torch.tensor(LEN, device=DEV)
USED = torch.tensor(used, device=DEV); LABT = torch.tensor([v[0] for v in LAB], device=DEV); Y = torch.tensor(y, device=DEV)


def load():
    return AutoModelForCausalLM.from_pretrained(HOME / 'model', dtype=torch.float32, attn_implementation='sdpa',
                                                use_kernels=False).to(DEV)


def token_loss(net, r, lab):
    """-log P(token | label, earlier tokens); padding is on the right, so a causal model needs no mask for it"""
    w = int(LENT[r].max()); t = IDS[r, :w].long()
    x = torch.cat([LABT[lab][:, None], t[:, :-1]], 1)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        h = net.model(input_ids=x, use_cache=False).last_hidden_state
        lg = h @ net.model.embed_tokens.weight[USED].T
    g = TGT[r, :w].long()
    return Fn.cross_entropy(lg.float().flatten(0, 1), g.flatten(), ignore_index=-100, reduction='none').view(g.shape), g >= 0


@torch.no_grad()
def score(net, rows):
    """rows x (columns + end): log-likelihood ratio Yes against No"""
    net.eval(); out = np.zeros((len(rows), NF + 1), np.float32); by_len = np.argsort(LEN[rows], kind='stable')
    for i in range(0, len(rows), 384):
        k = by_len[i:i + 384]; r = torch.as_tensor(rows[k], device=DEV); one = torch.ones(len(r), dtype=torch.long, device=DEV)
        d = token_loss(net, r, one * 0)[0] - token_loss(net, r, one)[0]
        out[k] = torch.zeros(len(r), NF + 1, device=DEV).scatter_add_(1, OWN[r, :d.shape[1]].long(), d).cpu().numpy()
    net.train(); return out


def setup(steps):
    net = load().train()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    return net, opt, torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps + 1, pct_start=0.05)


def step(net, opt, sched, r):
    l, real = token_loss(net, r, Y[r]); loss = l.sum() / real.sum()
    loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad()
    return loss.detach()


def check():
    for i in (0, 12345, n + 7):                 # tokens spell out exactly the row
        assert tok.decode(ids[i, :LEN[i]]) == ''.join(',' + v for v in both.iloc[i]) + '\n', i
    log(f"text ok: {tok.decode(ids[0, :LEN[0]])!r}; {LEN.mean():.0f} tokens on average, {len(used)} distinct")
    a, b = np.flatnonzero(folds != 0), np.flatnonzero(folds == 0); at = torch.tensor(a, device=DEV)
    torch.manual_seed(0); net, opt, sched = setup(260)
    for i in range(260):
        if i == 20:
            torch.cuda.synchronize(); t = time.time()
        loss = step(net, opt, sched, at[torch.randint(0, len(at), (BS,), device=DEV)])
        if i in (0, 259):
            log(f"step {i}: loss {loss.item():.4f}")
    torch.cuda.synchronize(); s = BS * 240 / (time.time() - t)
    net.eval(); r = at[:32]; one = torch.ones(32, dtype=torch.long, device=DEV)
    with torch.no_grad():
        u = token_loss(net, r, one)[0]; keep = IDS[r].clone(); IDS[r, 40:] = IDS[at[32:64], 40:]
        w = token_loss(net, r, one)[0]; IDS[r] = keep
        assert (u[:, :40] - w[:, :40]).abs().max() < 0.05, "later tokens change earlier scores"
        solo = torch.cat([token_loss(net, r[i:i + 1], one[:1])[0].sum(1) for i in range(32)])
        assert (solo - u.sum(1)).abs().max() < 0.3, "padding changes the score"
        log(f"causal; padded against single rows: max difference {(solo - u.sum(1)).abs().max():.3f}")
    net.train(); t = time.time(); q = score(net, b[:6144]); v = 6144 / (time.time() - t)
    log(f"AUC after 260 steps: {roc_auc_score(y[b[:6144]], q.sum(1)):.4f}")
    ep, sc = len(a) / s / 3600, (len(b) + len(te)) / v / 3600
    log(f"{s:.0f} rows/s, {ep:.2f} h/epoch, scoring {sc:.2f} h, {args.epochs * ep + sc:.1f} h/fold; "
        f"GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


def train():
    for k in map(int, args.folds.split(',')):
        path, ck = HOME / f'{NAME}_fold{k}.npz', HOME / f'{NAME}_fold{k}.pt'
        if path.exists():
            log(f"fold {k}: cached"); continue
        rng = np.random.RandomState(1000 * args.seed + k)
        a, b = rng.permutation(np.flatnonzero(folds != k)), np.flatnonzero(folds == k)
        watch, a = torch.tensor(a[:5600], device=DEV), a[5600:]
        plan = np.concatenate([rng.permutation(a)[:len(a) // BS * BS] for _ in range(args.epochs)]).reshape(-1, BS)
        torch.manual_seed(1000 * args.seed + k); net, opt, sched = setup(len(plan)); at = 0
        if ck.exists():
            s = torch.load(ck, map_location=DEV, weights_only=True)
            net.load_state_dict(s['net']); opt.load_state_dict(s['opt']); sched.load_state_dict(s['sched']); at = s['at']
            del s; torch.cuda.empty_cache(); log(f"fold {k}: resumed at step {at}")
        tot, t = 0.0, time.time()
        for i in range(at, len(plan)):
            tot = tot + step(net, opt, sched, torch.as_tensor(plan[i], device=DEV))
            if (i + 1) % 2000 == 0 or i + 1 == len(plan):
                net.eval()
                with torch.no_grad():
                    w = np.mean([token_loss(net, r, Y[r])[0].sum(1).mean().item() for r in watch.split(280)])
                net.train(); m = i + 1 - at; assert np.isfinite(float(tot)), "loss is not finite"
                log(f"fold {k} step {i + 1}/{len(plan)}: train loss {float(tot) / m:.5f}, watch rows {w:.4f} per row, "
                    f"{BS * m / (time.time() - t):.0f} rows/s")
                torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), at=i + 1), ck.with_suffix('.tmp'))
                ck.with_suffix('.tmp').replace(ck); tot, t, at = 0.0, time.time(), i + 1
        s, q = score(net, b), score(net, n + np.arange(len(te)))
        assert np.isfinite(s).all() and np.isfinite(q).all()
        np.savez(path.with_suffix('.tmp.npz'), idx=b, oof=s, test=q); path.with_suffix('.tmp.npz').replace(path); ck.unlink()
        log(f"fold {k} DONE: AUC {roc_auc_score(y[b], s.sum(1)):.6f}")
        del net, opt, sched; torch.cuda.empty_cache()


def members():
    paths = [HOME / f'{NAME}_fold{k}.npz' for k in range(5)]
    if not all(p.exists() for p in paths):
        return log("not all folds are done yet")
    oof, test, prior = np.zeros(n), np.zeros(len(te)), np.log(y.mean() / (1 - y.mean()))
    for k, p in enumerate(paths):
        z = np.load(p); assert (folds[z['idx']] == k).all(); oof[z['idx']] = z['oof'].sum(1); test += z['test'].sum(1) / 5
    for d, i, v in ((OOF_DIR, tr.id, oof), (SUB_DIR, te.id, test)):
        pd.DataFrame({'id': i, TARGET: 1 / (1 + np.exp(-prior - v))}).to_csv(d / f'{NAME}.csv', index=False)
    log(f"{NAME}: OOF AUC {roc_auc_score(y, oof):.6f}")


if args.mode == 'check':
    check()
else:
    log(f"{NAME}: {args.epochs} epochs, batch {BS}, folds {args.folds}"); train(); members()
