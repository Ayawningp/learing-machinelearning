"""GPT-2 small reading a row as text: a local reproduction of vedant26s' model, with one thing changed at a time.

Recipe (kaggle.com/code/vedant26s/s6e12-gpt-2-reads-a-row-cv-0-83703-oof, itself after Chris Deotte's S6E10 solution):
  each column name is one new token (the mean of its GPT-2 pieces), values keep their GPT-2 tokens, one end-of-row token
  stage 1: 60 epochs on the 5,000 original rows, all columns shuffled, batch 16, learning rate 5e-5
  stage 2: 5 epochs on the training folds in one fixed column order, batch 64, learning rate 7e-5
  AdamW without weight decay, 300 warm-up steps, linear decay, clip 1, 16-bit autocast; last epoch kept

Variants:
  repro        exactly the above: label first; score = log P(row | Yes) - log P(row | No), a sum over columns
  label_last   the same, but the columns come first and the label last; score = log P(Yes | row) - log P(No | row)
  random       repro with GPT-2's pretrained weights replaced by random ones: what does pretraining add?
  no_original  repro without stage 1
  order2       repro with another fixed column order (and other batches and dropout), to average with it
  smol         repro with SmolLM2-135M instead of GPT-2 (run it alone: it has its own tokens). Same recipe, except: it writes
               numbers digit by digit, so the space before a number is left out; it has no dropout; 16 bits means bfloat16

Usage: python gen_gpt2.py check                        correctness checks and speed, writes nothing
       python gen_gpt2.py repro label_last random      train on fold 0 (--fold K ... for others), resuming from checkpoints
       python gen_gpt2.py repro --fold 1 2 --test      also score the test rows
       python gen_gpt2.py repro order2 --member        all 5 folds done: write oof/ and submissions/ gpt2_local.csv, gpt2_order2.csv
Needs data/smol/lib (see gen_smol.py), data/gpt2/model (openai-community/gpt2, MIT) and
data/gpt2/employee_attrition_hr_2026.csv (uditjain13, CC0).
Outputs: data/gpt2/<variant>_fold<k>.npz (idx, llr: rows x 29 = label, 27 columns, end of row), <variant>_fold<k>_test.npz (id, llr) and the weights (.pt).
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
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from common import DATA, TARGET, save_predictions

sys.path.append(str(DATA / 'smol' / 'lib'))
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel

HOME, DEV, T0 = DATA / 'gpt2', 'cuda', time.time()
VARIANTS = ('repro', 'label_last', 'random', 'no_original', 'order2', 'smol')
SMOL = 'smol' in sys.argv
MODEL = DATA / 'smol' / 'model' if SMOL else HOME / 'model'
AMP, MICRO = (torch.bfloat16, 32) if SMOL else (torch.float16, 64)        # MICRO: rows at a time on the GPU; batches stay 64
torch.cuda.set_per_process_memory_fraction(0.9)          # fail instead of spilling into slow system memory


def log(*m):
    print(f"[{time.time() - T0:6.0f}s]", *m, flush=True)


read = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)      # the text exactly as written
tr, te, og = read(DATA / 'train.csv'), read(DATA / 'test.csv'), read(HOME / 'employee_attrition_hr_2026.csv')
y, n = (tr[TARGET] == 'Yes').to_numpy().astype(int), len(tr)
folds = tr[['id']].astype(int).merge(pd.read_csv(DATA / 'folds.csv'), on='id', how='left', validate='1:1').fold.to_numpy()
FEATS = [c for c in tr.columns if c not in ('id', TARGET)]
COLS = [TARGET] + FEATS                                                # slot 0 is the label
tok = AutoTokenizer.from_pretrained(MODEL)
encode = lambda s: tok(s, add_special_tokens=False).input_ids
spaced = lambda v: v if SMOL and v[0].isdigit() else f' {v}'
NAME = 100_000                                                         # NAME + j stands for the name of column j

pieces, extra, code_tr, code_te, code_og = [], [], *(np.zeros((len(q), 28), np.int64) for q in (tr, te, og))
for j, c in enumerate(COLS):
    values = sorted(set(tr[c]) | set(og[c])); where = {v: len(pieces) + i for i, v in enumerate(values)}
    pieces += [[NAME + j] + encode(spaced(v)) for v in values]
    code_tr[:, j], code_og[:, j] = tr[c].map(where), og[c].map(where)
    if j == 0:
        LABEL = where
    else:                                                              # values that only the test rows have: kept out of the vocabulary
        for v in sorted(set(te[c]) - set(values)):
            where[v] = -1 - len(extra); extra.append([NAME + j] + encode(spaced(v)))
        code_te[:, j] = te[c].map(where)
code_te = np.where(code_te < 0, len(pieces) - 1 - code_te, code_te)
numbers = {t for x in range(1000) for s in (str(x), f' {x}') if len(encode(s)) == 1 for t in encode(s)}
vocab = sorted({tok.eos_token_id} | {t for q in pieces for t in q} | numbers); small = {t: i for i, t in enumerate(vocab)}
assert all(t in small for q in extra for t in q), "a test value needs a token the model never saw"
pieces += extra; W = max(map(len, pieces)); EOS = small[tok.eos_token_id]
TABLE = torch.tensor([[small[t] for t in q] + [-1] * (W - len(q)) for q in pieces], device=DEV)
TR, TE, OG = (torch.tensor(q, device=DEV) for q in (code_tr, code_te, code_og))
ORDERS = {o: torch.tensor(np.random.default_rng(o).permutation(27) + 1, device=DEV) for o in (1, 2)}      # 1 is the author's
FIXED = ORDERS[1]


def order_of(B, mode):
    if mode == 'shuffled':
        return torch.rand(B, 28, device=DEV).argsort(1)
    lab, cols = torch.zeros(B, 1, dtype=torch.long, device=DEV), FIXED.expand(B, -1)
    return torch.cat([lab, cols] if mode == 'first' else [cols, lab], 1)


def to_tokens(codes, slots):
    """codes and slots: rows x 28 in reading order -> token ids, the slot of each token (28 = end of row), real tokens"""
    B = len(codes); t = TABLE[codes]; ok = t >= 0
    at = ok.view(B, -1).long().cumsum(1).view_as(ok) - 1; ln = ok.view(B, -1).sum(1); L = int(ln.max()) + 1
    r, k, w = ok.nonzero(as_tuple=True)
    ids, slot = torch.full((B, L), EOS, device=DEV), torch.full((B, L), 28, device=DEV)
    ids[r, at[r, k, w]] = t[r, k, w]; slot[r, at[r, k, w]] = slots[r, k]
    return ids, slot, torch.arange(L, device=DEV)[None] <= ln[:, None]


def new_model(pretrained=True):
    torch.manual_seed(1000)
    opts = dict(attn_implementation='sdpa')
    if SMOL:
        net = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, use_kernels=False, **opts)
        E = net.model.embed_tokens.weight.data
        e = torch.stack([E[t] if t < NAME else E[torch.tensor(encode(f', {COLS[t - NAME]} is'))].mean(0) for t in vocab]).clone()
        net.config.vocab_size, net.config.use_cache = len(vocab), False
        net.model.embed_tokens = torch.nn.Embedding(len(vocab), E.shape[1]); net.model.embed_tokens.weight.data.copy_(e)
        net.lm_head = torch.nn.Linear(E.shape[1], len(vocab), bias=False); net.lm_head.weight = net.model.embed_tokens.weight
        return net.to(DEV)
    if pretrained:
        net = GPT2LMHeadModel.from_pretrained(HOME / 'model', dtype=torch.float32, use_kernels=False, **opts)
    else:
        net = GPT2LMHeadModel(GPT2Config.from_pretrained(HOME / 'model', **opts))
    E = net.transformer.wte.weight.data
    if pretrained:
        e = torch.stack([E[t] if t < NAME else E[torch.tensor(encode(f', {COLS[t - NAME]} is'))].mean(0) for t in vocab]).clone()
    else:
        e = E[:len(vocab)].clone()
    net.config.vocab_size, net.config.use_cache = len(vocab), False
    net.transformer.wte = torch.nn.Embedding(len(vocab), 768)
    net.lm_head = torch.nn.Linear(768, len(vocab), bias=False)
    net.transformer.wte.weight.data.copy_(e); net.lm_head.weight = net.transformer.wte.weight
    return net.to(DEV)


def log_probs(net, ids, half=True):
    with torch.autocast('cuda', dtype=AMP, enabled=bool(half)):
        out = (net.model if SMOL else net.transformer)(input_ids=ids).last_hidden_state[:, :-1]
        out = net.lm_head(out) if half != 'body' else out
    out = net.lm_head(out.float()) if half == 'body' else out          # the rounding that matters is in the large raw outputs
    return -Fn.cross_entropy(out.float().reshape(-1, out.shape[-1]), ids[:, 1:].reshape(-1), reduction='none').view(len(ids), -1)


def fit(net, codes, rows, batch, lr, epochs, mode, ck=None, max_steps=None, warmup=300, every=5000):
    net.train(); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0, fused=True)
    scaler = torch.amp.GradScaler('cuda'); per = len(rows) // batch; total = per * epochs; s, tot, t = 0, 0.0, time.time()
    perms = [rows[torch.randperm(len(rows), device=DEV)][:per * batch] for _ in range(epochs)]
    if ck and ck.exists():
        d = torch.load(ck, map_location=DEV, weights_only=True)
        net.load_state_dict(d['net']); opt.load_state_dict(d['opt']); scaler.load_state_dict(d['scaler']); s = d['step']
        log(f"resumed at step {s}")
    first = s
    while s < (max_steps or total):
        for q in opt.param_groups:
            q['lr'] = lr * min((s + 1) / warmup, max(0.0, (total - s) / max(1, total - warmup)))
        r = perms[s // per][s % per * batch:(s % per + 1) * batch]
        o = order_of(len(r), mode); ids, _, ok = to_tokens(codes[r].gather(1, o), o); m = ok[:, 1:]
        opt.zero_grad(set_to_none=True); loss = 0.0; N = m.sum()
        for u, v in zip(ids.split(MICRO), m.split(MICRO)):
            part = -(log_probs(net, u) * v).sum() / N; scaler.scale(part).backward(); loss = loss + part.detach()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update()
        s += 1; tot = tot + loss
        if s % every == 0 or s == total:
            k = (s - first) % every or every; v = float(tot) / min(k, s - first); assert np.isfinite(v), "loss is not finite"
            log(f"  step {s}/{total}: loss {v:.4f}, {batch * min(k, s - first) / (time.time() - t):.0f} rows/s"); tot, t = 0.0, time.time()
            if ck and s < total:
                tmp = ck.with_suffix('.tmp')
                torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), step=s), tmp); tmp.replace(ck)
                first = s
    return net


@torch.no_grad()
def score(net, codes, rows, mode, half='body', batch=256):
    """exact log-likelihood ratio Yes against No, split by column (label and end of row included). The author scored in 16 bits
    (half=True), which rounds GPT-2's large raw outputs; half=False is all 32-bit; 'body' keeps only the output layer in 32 bits."""
    net.eval(); out = np.zeros((len(rows), 29), np.float32)
    for i in range(0, len(rows), batch):
        c = codes[rows[i:i + batch]]; o = order_of(len(c), mode); z = []
        for lab in ('Yes', 'No'):
            q = c.clone(); q[:, 0] = LABEL[lab]; ids, slot, ok = to_tokens(q.gather(1, o), o)
            z.append(torch.zeros(len(c), 29, device=DEV).scatter_add_(1, slot[:, 1:], log_probs(net, ids, half) * ok[:, 1:]))
        out[i:i + batch] = (z[0] - z[1]).cpu().numpy()
    if mode == 'first':
        assert np.ptp(out[:, 0]) < 0.2; out[:, 0] = 0              # the label's own odds: the same for every row
    net.train(); return out


def check():
    o = order_of(2, 'first'); ids, slot, ok = to_tokens(TR[:2].gather(1, o), o)
    text = lambda q: ' | '.join(COLS[vocab[t] - NAME] + ':' if vocab[t] >= NAME else tok.decode([vocab[t]]) for t in q)
    log(f"{len(vocab)} tokens in use, {float(ok.sum(1).float().mean()):.0f} per row; row 0: {text(ids[0][ok[0]].tolist())[:230]}")
    for i in (0, 777):                                                  # tokens spell out exactly the row
        q = TR[i:i + 1].gather(1, o[:1]); a, _, k = to_tokens(q, o[:1])
        want = [v for s in o[0].tolist() for v in (COLS[s], tr[COLS[s]][i])]; got, cur = [], []
        for t in [vocab[t] for t in a[0][k[0]].tolist()][:-1]:
            if t >= NAME:
                got += ([tok.decode(cur).strip()] if cur else []) + [COLS[t - NAME]]; cur = []
            else:
                cur.append(t)
        assert got + [tok.decode(cur).strip()] == want
    a, b = (torch.tensor(np.flatnonzero(m), device=DEV) for m in (folds != 0, folds == 0))
    for mode in ('first', 'last'):
        net = new_model(); t = time.time(); fit(net, TR, a, 64, 7e-5, 5, mode, max_steps=150); torch.cuda.synchronize()
        s = 64 * 150 / (time.time() - t); t = time.time(); L = score(net, TR, b[:5000], mode); v = 5000 / (time.time() - t)
        one = np.vstack([score(net, TR, b[i:i + 1], mode) for i in range(12)])        # one at a time: no padding at all
        assert np.abs(one - L[:12]).max() < 0.005, np.abs(one - L[:12]).max()
        H = score(net, TR, b[:5000], mode, half=True)
        log(f"16-bit against 32-bit row scores: sd of the difference {np.std(H.sum(1) - L.sum(1)):.4f} (scores have sd {np.std(L.sum(1)):.2f}); "
            f"32-bit alone against in a batch: at most {np.abs(one - L[:12]).max():.5f}")
        assert mode == 'first' or np.abs(L[:, 1:28]).max() < 1e-3, "columns read before the label depend on it"
        log(f"label {mode}: AUC after 150 steps {roc_auc_score(y[b[:5000].cpu()], L.sum(1)):.4f}; {s:.0f} rows/s, "
            f"{len(a) * 5 / s / 3600:.1f} h for 5 epochs, scoring {v:.0f} rows/s; GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


def save(path, **arrays):
    np.savez(path.with_suffix('.tmp.npz'), **arrays); path.with_suffix('.tmp.npz').replace(path)


def train(variants, k, test=False):
    global FIXED
    a, b = (torch.tensor(np.flatnonzero(m), device=DEV) for m in (folds != k, folds == k))
    for v in variants:
        path, kept, path_te = (HOME / f'{v}_fold{k}{q}' for q in ('.npz', '.pt', '_test.npz')); mode = 'last' if v == 'label_last' else 'first'
        number = 2 if v == 'order2' else 1; FIXED = ORDERS[number]
        if path.exists() and (path_te.exists() or not test):
            log(f"{v} fold {k}: cached"); continue
        s1 = HOME / f"stage1_{v if v in ('random', 'smol') else 'pretrained'}.pt"
        net = new_model(v != 'random' and not s1.exists() or v == 'no_original')     # a saved stage 1 replaces every weight
        if path.exists():
            net.load_state_dict(torch.load(kept, map_location=DEV, weights_only=True)); log(f"{v} fold {k}: trained before")
        else:
            if v != 'no_original':                                       # stage 1 is shared by repro and label_last
                if not s1.exists():
                    log(f"{v}: stage 1, original data"); fit(net, OG, torch.arange(len(OG), device=DEV), 16, 5e-5, 60, 'shuffled')
                    torch.save(net.state_dict(), s1.with_suffix('.tmp')); s1.with_suffix('.tmp').replace(s1)
                net.load_state_dict(torch.load(s1, map_location=DEV, weights_only=True))
            log(f"{v} fold {k}: stage 2, competition data"); torch.manual_seed(1000 * number + k); ck = HOME / f'{v}_fold{k}.ck'
            fit(net, TR, a, 64, 7e-5, 5, mode, ck)
            torch.save({q: w.half() for q, w in net.state_dict().items()}, kept)
            L = score(net, TR, b, mode, half=False if SMOL else 'body'); assert np.isfinite(L).all()
            save(path, idx=b.cpu().numpy(), llr=L)
            ck.unlink(missing_ok=True); log(f"{v} fold {k} DONE: AUC {roc_auc_score(y[b.cpu()], L.sum(1)):.6f}")
        if test:
            L = score(net, TE, torch.arange(len(TE), device=DEV), mode, half=False if SMOL else 'body'); assert np.isfinite(L).all()
            save(path_te, id=te['id'].astype(int).to_numpy(), llr=L); log(f"{v} fold {k}: test rows scored, mean {L.sum(1).mean():.4f}")


def member(v):
    """stack member from the 5 folds: out-of-fold scores, and the mean of the folds' scores on the test rows"""
    o, T = np.full(n, np.nan), []
    for k in range(5):
        z, t = np.load(HOME / f'{v}_fold{k}.npz'), np.load(HOME / f'{v}_fold{k}_test.npz'); i = z['idx']
        assert (i == np.flatnonzero(folds == k)).all() and (t['id'] == te['id'].astype(int)).all()
        o[i] = z['llr'].astype(float).sum(1); T.append(t['llr'].astype(float).sum(1))
        log(f"{v} fold {k}: AUC {roc_auc_score(y[i], o[i]):.6f}")
    assert np.isfinite(o).all() and np.isfinite(T).all(); log(f"{v} all rows: AUC {roc_auc_score(y, o):.6f}")
    ids = [pd.DataFrame({'id': q['id'].astype(int)}) for q in (tr, te)]
    save_predictions({'repro': 'gpt2_local', 'order2': 'gpt2_order2'}.get(v, f'gpt2_{v}'), *ids, expit(o), expit(np.mean(T, 0)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', nargs='+', choices=('check',) + VARIANTS); ap.add_argument('--fold', type=int, nargs='+', default=[0])
    ap.add_argument('--test', action='store_true', help='score the test rows too')
    ap.add_argument('--member', action='store_true', help='write the stack member from 5 finished folds')
    args = ap.parse_args()
    assert not SMOL or set(args.what) <= {'check', 'smol'}, "run smol alone"
    if 'check' in args.what:
        check()
    elif args.member:
        for v in args.what:
            member(v)
    else:
        for k in args.fold:
            train(args.what, k, args.test)
