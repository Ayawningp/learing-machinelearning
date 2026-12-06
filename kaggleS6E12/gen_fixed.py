"""Fixed-order target-first generative transformer (S6E12).

Based on jinusun's CC0 `gen_member.py` (data/gen_tf/, the source of our gen_tf_* members). Each row becomes
[attrition] + field tokens (one-decimal numbers as integer + decimal tokens, income as a 3-digit chunk + tail); a
causal transformer learns P(fields | attrition) and the score is
    log prior odds + log P(fields | 1) - log P(fields | 0).
jinusun trains with a random field order per row and averages 8 orders at scoring. Here the order is FIXED for the
whole run (ORDER env var), as in dimitriostsiakoulias' r1b_causal members, which the nested selection kept in every
fold: a fixed order makes the model factor the joint distribution one specific way, so it ranks rows differently
from the random-order model. With a fixed order, one pass gives the exact score.

    ORDER=csv     the columns in train.csv order
    ORDER=rev     reversed csv order
    ORDER=driver  strongest single columns first (by single-column target-encoding AUC on the fold's training rows)
    ORDER=random  jinusun's original (random order per row, K_EVAL orders averaged at scoring)

The last epoch is kept (no epoch selection on held-out rows). Folds: data/folds.csv (= StratifiedKFold(5,
shuffle=True, random_state=42)). Runs on CUDA if available, else CPU.

Env: ORDER, EPOCHS (default 10), D (192), LAYERS (4), HEADS (6), BS (1024), SEED (0), FOLDS (e.g. "0,1"; default
all), BENCH (if > 0: train this many steps on fold 0, report speed and exit).
Outputs (resumable per fold): data/gen_fixed/<name>_fold<k>.npz; when all 5 exist -> oof/<name>.csv, submissions/<name>.csv
with name = gen_<ORDER>_d<D>l<LAYERS>_e<EPOCHS>_s<SEED>.
Kaggle (GPU notebook, competition data attached): paste the script into a cell and run it; folds are rebuilt with
StratifiedKFold(5, shuffle=True, random_state=42) if folds.csv isn't attached. Outputs go to /kaggle/working: copy
the fold .npz files into data/gen_fixed/ here and rerun locally (all folds cached) to write oof/ and submissions/.
"""
import os, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score

ORDER = os.environ.get('ORDER', 'csv')
EPOCHS = int(os.environ.get('EPOCHS', 10)); D = int(os.environ.get('D', 192)); LAYERS = int(os.environ.get('LAYERS', 4))
HEADS = int(os.environ.get('HEADS', 6)); BS = int(os.environ.get('BS', 1024)); SEED = int(os.environ.get('SEED', 0))
LR = 2e-3; K_EVAL = 8 if ORDER == 'random' else 1
BENCH = int(os.environ.get('BENCH', 0))
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
if DEV == 'cpu':
    torch.set_num_threads(os.cpu_count())
KAGGLE = Path('/kaggle/input').exists()
if KAGGLE:     # competition files under /kaggle/input, outputs to /kaggle/working
    DATA = Path(next(Path('/kaggle/input').rglob('train.csv'))).parent
    HERE = OUT = Path('/kaggle/working')
else:
    HERE = Path(__file__).parent
    DATA = Path(os.environ.get('DATA', HERE / 'data'))
    OUT = DATA / 'gen_fixed'
OUT.mkdir(parents=True, exist_ok=True)
NAME = f"gen_{ORDER}_d{D}l{LAYERS}_e{EPOCHS}_s{SEED}"
T0 = time.time()
log = lambda *m: print(f"[{time.time() - T0:7.0f}s]", *m, flush=True)

tr, te = pd.read_csv(DATA / 'train.csv'), pd.read_csv(DATA / 'test.csv')
y = (tr.attrition == 'Yes').astype(int).values; n = len(tr)
if (DATA / 'folds.csv').exists():
    folds = tr[['id']].merge(pd.read_csv(DATA / 'folds.csv'), on='id', how='left').fold.to_numpy()
else:          # same split as data/folds.csv (make_folds.py)
    from sklearn.model_selection import StratifiedKFold
    folds = np.full(n, -1)
    for k, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(tr, y)):
        folds[v] = k
F = [c for c in te.columns if c != 'id']
al = pd.concat([tr[F], te[F]], ignore_index=True)
FLOATS = [c for c in F if al[c].dtype.kind == 'f']
sub_cols, field_subs = [], []
for j, c in enumerate(F):
    s = al[c]
    if c in FLOATS:
        v = np.round(s.values * 10).astype(np.int64); parts = [v // 10, v % 10]
    elif c == 'monthly_income':
        v = s.values.astype(np.int64); five = v >= 10000
        parts = [np.where(five, v // 100, v // 10) + 100000 * five, np.where(five, v % 100, v % 10) + 1000 * five]
    else:
        parts = [pd.factorize(s.astype(str))[0]]
    pos = []
    for p in parts:
        pos.append(len(sub_cols)); sub_cols.append(pd.factorize(p)[0])
    field_subs.append(pos)
NS, NF = len(sub_cols), len(F)
sizes = [int(c.max()) + 1 for c in sub_cols]; offs = np.r_[2, 2 + np.cumsum(sizes)[:-1]]   # ids 0, 1 = label tokens
V = int(2 + sum(sizes))
TOK = torch.tensor(np.stack([c + o for c, o in zip(sub_cols, offs)], 1), device=DEV)
slot_mask = torch.full((NS, V), -1e4, device=DEV)
for s_, (o, z) in enumerate(zip(offs, sizes)):
    slot_mask[s_, o:o + z] = 0
FS = torch.full((NF, 2), -1, dtype=torch.long, device=DEV)
for j, p in enumerate(field_subs):
    FS[j, :len(p)] = torch.tensor(p)
log(f"{DEV}, {NF} fields -> {NS} sub-tokens, vocab {V}; {NAME}")


def field_order(tr_rows):
    if ORDER == 'csv':
        return list(range(NF))
    if ORDER == 'rev':
        return list(range(NF))[::-1]
    if ORDER == 'driver':      # single-column TE AUC on the fold's training rows (in-sample rates; only ranks fields)
        yt = y[tr_rows]; strength = []
        for c in F:
            k = pd.factorize(al[c].iloc[:n])[0][tr_rows]
            r = np.bincount(k, yt, k.max() + 1) / np.maximum(np.bincount(k, minlength=k.max() + 1), 1)
            strength.append(abs(roc_auc_score(yt, r[k]) - 0.5))
        return list(np.argsort(strength)[::-1])
    raise ValueError(ORDER)


def fixed_positions(order):
    return torch.tensor([p for j in order for p in field_subs[j]], device=DEV)


def orders(B, fixed=None, gen=None):
    if fixed is not None:
        return fixed[None, :].expand(B, NS)
    perm = torch.argsort(torch.rand(B, NF, device=DEV, generator=gen), 1)
    flat = FS[perm].reshape(B, -1)
    key = (flat < 0).long() * 1000 + torch.arange(flat.shape[1], device=DEV)
    return torch.gather(flat, 1, torch.argsort(key, 1))[:, :NS]


class GenTF(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(V, D); self.slot = nn.Embedding(NS, D); self.pos = nn.Embedding(NS + 1, D)
        layer = nn.TransformerEncoderLayer(D, HEADS, 4 * D, 0.1, batch_first=True, norm_first=True, activation='gelu')
        self.enc = nn.TransformerEncoder(layer, LAYERS); self.norm = nn.LayerNorm(D); self.head = nn.Linear(D, V)
        self.register_buffer('causal', torch.triu(torch.full((NS, NS), float('-inf')), 1))

    def forward(self, rows, label, order):
        tgt = torch.gather(TOK[rows], 1, order)
        inp = torch.cat([label[:, None], tgt[:, :-1]], 1)
        h = self.tok(inp) + self.slot(order) + self.pos.weight[:NS]
        h = self.norm(self.enc(h, mask=self.causal, is_causal=True))
        logits = self.head(h).float() + slot_mask[order]
        return -Fn.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1), reduction='none').view(len(rows), NS).sum(1)


def amp():
    return torch.autocast('cuda', dtype=torch.float16) if DEV == 'cuda' else torch.autocast('cpu', dtype=torch.bfloat16, enabled=False)


@torch.no_grad()
def score(net, rows, fixed, seed=7):
    net.eval(); gen = torch.Generator(device=DEV).manual_seed(seed); out = np.zeros(len(rows))
    for i in range(0, len(rows), 4096):
        r = torch.tensor(rows[i:i + 4096], device=DEV); acc = torch.zeros(len(r), device=DEV)
        for _ in range(K_EVAL):
            o = orders(len(r), fixed, gen)
            with amp():
                acc += net(r, torch.ones_like(r), o) - net(r, torch.zeros_like(r), o)
        out[i:i + len(r)] = (acc / K_EVAL).cpu().numpy()
    net.train(); return out


Y = torch.tensor(y, device=DEV)
test_rows = n + np.arange(len(te))
run_folds = [int(f) for f in os.environ['FOLDS'].split(',')] if os.environ.get('FOLDS') else list(range(5))
for f in ([0] if BENCH else run_folds):
    path = OUT / f'{NAME}_fold{f}.npz'
    if path.exists() and not BENCH:
        log(f"fold {f}: cached"); continue
    a, b = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
    order = field_order(a)
    fixed = None if ORDER == 'random' else fixed_positions(order)
    if ORDER != 'random':
        log(f"fold {f} field order: {[F[j] for j in order]}")
    torch.manual_seed(1000 * SEED + f); g = torch.Generator(device=DEV).manual_seed(1000 * SEED + f)
    net = GenTF().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * (len(a) // BS)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=DEV == 'cuda'); at = torch.tensor(a, device=DEV)
    prior = np.log(y[a].mean() / (1 - y[a].mean()))
    step = 0; tb = time.time()
    for ep in range(EPOCHS):
        perm = at[torch.randperm(len(at), device=DEV, generator=g)]
        for i in range(0, len(perm) - BS + 1, BS):
            r = perm[i:i + BS]
            with amp():
                loss = -net(r, Y[r], orders(BS, fixed)).mean() / NS
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
            step += 1
            if BENCH and step == BENCH:
                dt = (time.time() - tb) / BENCH
                ts = time.time(); score(net, b[:8192], fixed); st = (time.time() - ts) / 8192
                log(f"BENCH {dt * 1000:.0f} ms/step (BS {BS}) -> {dt * len(a) // BS / 60:.1f} min/epoch; "
                    f"scoring {st * 1e6:.0f} us/row -> {st * (len(b) + len(te)) / 60:.1f} min/fold; loss {loss.item():.4f}")
                raise SystemExit
        log(f"fold {f} epoch {ep}: loss {loss.item():.4f}")
    o_ = prior + score(net, b, fixed); t_ = prior + score(net, test_rows, fixed)
    np.savez(path, idx=b, oof=o_.astype(np.float32), test=t_.astype(np.float32))
    log(f"fold {f}: AUC {roc_auc_score(y[b], o_):.6f}")
    del net, opt

paths = [OUT / f'{NAME}_fold{f}.npz' for f in range(5)]
if all(p.exists() for p in paths):
    oof, pred = np.zeros(n), np.zeros(len(te))
    for p in paths:
        z = np.load(p); oof[z['idx']] = z['oof']; pred += z['test'] / 5
    sig = lambda m: 1 / (1 + np.exp(-m))
    (HERE / 'oof').mkdir(exist_ok=True); (HERE / 'submissions').mkdir(exist_ok=True)
    pd.DataFrame({'id': tr.id, 'attrition': sig(oof)}).to_csv(HERE / 'oof' / f'{NAME}.csv', index=False)
    pd.DataFrame({'id': te.id, 'attrition': sig(pred)}).to_csv(HERE / 'submissions' / f'{NAME}.csv', index=False)
    log(f"{NAME}: OOF AUC {roc_auc_score(y, oof):.6f}; saved oof/ and submissions/")
