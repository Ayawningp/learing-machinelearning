# Target-first generative field-token transformer (S6E12).
# Each row -> [attrition] + field tokens (one-decimal numbers as integer + decimal tokens, income as 3-digit chunk + tail).
# A small causal transformer, trained from scratch, learns P(fields | attrition) with a random field order per row.
# Score = log-prior-odds + mean over K orders of [log P(fields | 1) - log P(fields | 0)].
import time, glob, os, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
T0 = time.time(); DEV = "cuda"; torch.manual_seed(5); np.random.seed(5)
EPOCHS = int(os.environ.get("EPOCHS", 20)); D = 192; LAYERS = 4; HEADS = 6; BS = 1024; LR = 2e-3; K_EVAL = 8
def find(n): return [p for p in glob.glob(f"/kaggle/input/**/{n}", recursive=True) if "playground-series-s6e12" in p][0]
tr, te = pd.read_csv(find("train.csv")), pd.read_csv(find("test.csv"))
y = (tr.attrition == "Yes").astype(int).values; n = len(tr)
F = [c for c in te.columns if c != "id"]
al = pd.concat([tr[F], te[F]], ignore_index=True)
FLOATS = [c for c in F if al[c].dtype.kind == "f"]
sub_cols, sub_field, field_subs = [], [], []        # sub-token columns, their field index, per-field sub positions
for j, c in enumerate(F):
    s = al[c]
    if c in FLOATS:
        v = np.round(s.values * 10).astype(np.int64); parts = [v // 10, v % 10]
    elif c == "monthly_income":
        v = s.values.astype(np.int64); five = v >= 10000
        parts = [np.where(five, v // 100, v // 10) + 100000 * five, np.where(five, v % 100, v % 10) + 1000 * five]
    else:
        parts = [pd.factorize(s.astype(str))[0]]
    pos = []
    for p in parts:
        pos.append(len(sub_cols)); sub_cols.append(pd.factorize(p)[0]); sub_field.append(j)
    field_subs.append(pos)
NS = len(sub_cols); NF = len(F)
sizes = [int(c.max()) + 1 for c in sub_cols]; offs = np.r_[2, 2 + np.cumsum(sizes)[:-1]]   # ids 0,1 = attrition tokens
V = int(2 + sum(sizes))
TOK = torch.tensor(np.stack([c + o for c, o in zip(sub_cols, offs)], 1), device=DEV)      # (N, NS)
slot_mask = torch.full((NS, V), -1e4, device=DEV)
for s_, (o, z) in enumerate(zip(offs, sizes)): slot_mask[s_, o:o + z] = 0
FS = torch.full((NF, 2), -1, dtype=torch.long, device=DEV)
for j, p in enumerate(field_subs): FS[j, :len(p)] = torch.tensor(p)
print(f"{NF} fields -> {NS} sub-tokens, vocab {V}", flush=True)

def orders(B, gen=None):
    perm = torch.argsort(torch.rand(B, NF, device=DEV, generator=gen), 1)      # random field order
    flat = FS[perm].reshape(B, -1)                                              # (B, 2*NF) with -1 pads
    key = (flat < 0).long() * 1000 + torch.arange(flat.shape[1], device=DEV)
    return torch.gather(flat, 1, torch.argsort(key, 1))[:, :NS]                 # (B, NS) sub-token positions

class GenTF(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(V, D); self.slot = nn.Embedding(NS, D); self.pos = nn.Embedding(NS + 1, D)
        layer = nn.TransformerEncoderLayer(D, HEADS, 4 * D, 0.1, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, LAYERS); self.norm = nn.LayerNorm(D); self.head = nn.Linear(D, V)
        self.register_buffer("causal", torch.triu(torch.full((NS, NS), float("-inf")), 1))
    def forward(self, rows, label, order):
        tgt = torch.gather(TOK[rows], 1, order)                                     # (B, NS) targets in order
        inp = torch.cat([label[:, None], tgt[:, :-1]], 1)                           # (B, NS) inputs: label + shifted
        h = self.tok(inp) + self.slot(order) + self.pos.weight[:NS]                 # slot = which sub-token comes next
        h = self.norm(self.enc(h, mask=self.causal))
        logits = self.head(h).float() + slot_mask[order]
        return -Fn.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1), reduction="none").view(len(rows), NS).sum(1)

@torch.no_grad()
def score(net, rows, K, seed):
    net.eval(); gen = torch.Generator(device=DEV).manual_seed(seed); out = np.zeros(len(rows))
    for i in range(0, len(rows), 4096):
        r = torch.tensor(rows[i:i + 4096], device=DEV); acc = torch.zeros(len(r), device=DEV)
        for _ in range(K):
            o = orders(len(r), gen)
            with torch.autocast("cuda", dtype=torch.float16):
                acc += net(r, torch.ones_like(r), o) - net(r, torch.zeros_like(r), o)
        out[i:i + len(r)] = (acc / K).cpu().numpy()
    net.train(); return out

oof, pred = np.zeros(n), np.zeros(len(te)); test_rows = n + np.arange(len(te))
Y = torch.tensor(y, device=DEV)
for f, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(n), y)):
    torch.manual_seed(500 + f); net = GenTF().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * (len(a) // BS); sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.05)
    scaler = torch.cuda.amp.GradScaler(); at = torch.tensor(a, device=DEV)
    vsub = np.random.RandomState(500 + f).choice(b, 40000, replace=False); best, state = -1, None
    prior = np.log(y[a].mean() / (1 - y[a].mean()))
    for ep in range(EPOCHS):
        perm = at[torch.randperm(len(at), device=DEV)]
        for i in range(0, len(perm) - BS + 1, BS):
            r = perm[i:i + BS]
            with torch.autocast("cuda", dtype=torch.float16):
                loss = -net(r, Y[r], orders(BS)).mean() / NS
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
        auc = roc_auc_score(y[vsub], score(net, vsub, 2, 1))
        print(f"fold {f} epoch {ep}: loss {loss.item():.4f} val-sub AUC {auc:.6f} | {time.time()-T0:.0f}s", flush=True)
        if auc > best: best, state = auc, {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    oof[b] = prior + score(net, b, K_EVAL, 12); pred += (prior + score(net, test_rows, K_EVAL, 12)) / 5
    print(f"fold {f}: AUC {roc_auc_score(y[b], oof[b]):.6f} | {time.time()-T0:.0f}s", flush=True)
    del net, opt; torch.cuda.empty_cache()
print(f"OOF AUC {roc_auc_score(y, oof):.6f}")
np.save("gen_tf_e20_s5_oof.npy", oof.astype(np.float32)); np.save("gen_tf_e20_s5_test.npy", pred.astype(np.float32))
