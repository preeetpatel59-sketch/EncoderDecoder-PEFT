# cs.py - shared by all six notebooks (identical in each). Model = decoder-only Transformer + an extra ENCODER (non-causal blocks) + cross-attention.
import os, re, json, glob, math, time, random, zipfile
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
DEV = "cuda" if torch.cuda.is_available() else "cpu"
REPO, PAD, BOS, EOS, SEP, CLS = "Exploration-Lab/CS-781-Capstone", 0, 1, 2, 3, 4
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "./out"; os.makedirs(OUT, exist_ok=True)

# ---------- data access (HF token comes from the Kaggle secret HF_TOKEN) ----------
def hf_token():
    try:
        from kaggle_secrets import UserSecretsClient; return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception: return os.environ.get("HF_TOKEN", "")
def hf_login():
    t = hf_token()
    if t:
        from huggingface_hub import login; login(t, add_to_git_credential=False)
    else: print("no HF_TOKEN secret found: add it under Add-ons > Secrets (needed to download the competition data)")
def find(rel):
    for root in (".", os.environ.get("DATA_DIR", "."), "/kaggle/input"):
        h = glob.glob(f"{root}/**/{rel}", recursive=True)
        if h: return h[0]
def getf(rel):  # a file of the phase dataset: local copy if attached, else downloaded from the Hub
    from huggingface_hub import hf_hub_download
    return find(rel) or hf_hub_download(REPO, rel, repo_type="dataset", token=hf_token())
def jload(rel):
    d = json.load(open(getf(rel), encoding="utf-8")); return d

# ---------- tokenizer: byte-level BPE trained from scratch on the competition text ----------
from tokenizers import ByteLevelBPETokenizer, Tokenizer
def train_tok(texts, V, path):
    t = ByteLevelBPETokenizer(trim_offsets=True); t.train_from_iterator(texts, vocab_size=V, min_frequency=2, special_tokens=["<pad>", "<bos>", "<eos>", "<sep>", "<cls>"]); t.save(path)
class Tok:
    def __init__(s, path): s.t = Tokenizer.from_file(path); s.V = s.t.get_vocab_size()
    def ids(s, text): return s.t.encode(text).ids
    def enc(s, text): e = s.t.encode(text); return e.ids, e.offsets
    def batch(s, texts): return [e.ids for e in s.t.encode_batch(texts)]
    def dec(s, ids): return s.t.decode([int(i) for i in ids if i > 4])

# ---------- model ----------
class Attn(nn.Module):  # self-attention (mem=None) or cross-attention (mem = encoder output)
    def __init__(s, d, h): super().__init__(); s.h = h; s.q = nn.Linear(d, d); s.kv = nn.Linear(d, 2 * d); s.o = nn.Linear(d, d)
    def forward(s, x, mem=None, mask=None, causal=False):
        m = x if mem is None else mem; B, T, D = x.shape
        q = s.q(x).view(B, T, s.h, -1).transpose(1, 2); k, v = s.kv(m).view(B, m.size(1), 2, s.h, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal and mask is None)
        return s.o(y.transpose(1, 2).reshape(B, T, D))
class Block(nn.Module):  # pre-norm Transformer block; cross=True adds the cross-attention used by decoder blocks
    def __init__(s, d, h, cross=False, p=0.1):
        super().__init__(); s.n1, s.sa, s.cross = nn.LayerNorm(d), Attn(d, h), cross
        if cross: s.nx, s.ca = nn.LayerNorm(d), Attn(d, h)
        s.n2, s.ff, s.dp = nn.LayerNorm(d), nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)), nn.Dropout(p)
    def forward(s, x, mem=None, mm=None, causal=False, mask=None):
        x = x + s.dp(s.sa(s.n1(x), mask=mask, causal=causal))
        if s.cross and mem is not None: x = x + s.dp(s.ca(s.nx(x), mem, mm))   # skipped when there is no encoder -> plain decoder-only LM
        return x + s.dp(s.ff(s.n2(x)))
class EncDec(nn.Module):
    def __init__(s, V=16000, d=640, h=10, ne=6, nd=8, L=1024, p=0.1):
        super().__init__(); s.emb, s.pos = nn.Embedding(V, d), nn.Embedding(L, d)
        s.enc = nn.ModuleList(Block(d, h, p=p) for _ in range(ne)); s.dec = nn.ModuleList(Block(d, h, True, p) for _ in range(nd)); s.ne_, s.nd_ = nn.LayerNorm(d), nn.LayerNorm(d)
        s.apply(lambda m: nn.init.normal_(m.weight, 0, 0.02) if isinstance(m, (nn.Linear, nn.Embedding)) else None)
    def embed(s, x): return s.emb(x) + s.pos(torch.arange(x.size(1), device=x.device))
    def encode(s, src):  # bidirectional: every source token sees every other source token (the only extra part vs a decoder-only LM)
        mm = (src != PAD)[:, None, None, :]; x = s.embed(src)
        for b in s.enc: x = b(x, mask=mm)
        return s.ne_(x), mm
    def decode(s, tgt, mem=None, mm=None):  # causal left-to-right decoder; tied output embedding
        x = s.embed(tgt)
        for b in s.dec: x = b(x, mem, mm, causal=True)
        return F.linear(s.nd_(x), s.emb.weight)
    def forward(s, src, tgt): return s.decode(tgt, *s.encode(src))
def save(m, cfg, path): torch.save(dict(cfg=cfg, sd=m.state_dict()), path)
def load(path): d = torch.load(path, map_location="cpu"); m = EncDec(**d["cfg"]); m.load_state_dict(d["sd"]); return m, d["cfg"]

# ---------- fine-tuning methods: full | lorma | adapter | bitfit ----------
class LoRMA(nn.Module):  # low-rank multiplicative update of the layer output: y = Wx + B(A(Wx))
    def __init__(s, base, r):
        super().__init__(); s.base = base; s.A = nn.Parameter(torch.randn(r, base.out_features) / math.sqrt(r)); s.B = nn.Parameter(torch.zeros(base.out_features, r))
    def forward(s, x): y = s.base(x); return y + (y @ s.A.t()) @ s.B.t()
class Adapter(nn.Module):  # bottleneck adapter placed after the feed-forward sub-layer
    def __init__(s, ff, d, r): super().__init__(); s.ff, s.dn, s.up = ff, nn.Linear(d, r), nn.Linear(r, d); nn.init.zeros_(s.up.weight); nn.init.zeros_(s.up.bias)
    def forward(s, x): y = s.ff(x); return y + s.up(F.gelu(s.dn(y)))
def peft(m, tech, r=16, dec=True):
    if tech == "full": return m
    for p in m.parameters(): p.requires_grad_(False)
    bl = list(m.enc) + (list(m.dec) if dec else [])
    def wrap(par):
        for n, c in par.named_children():
            if isinstance(c, nn.Linear): setattr(par, n, LoRMA(c, r))
            else: wrap(c)
    for b in bl:
        if tech == "lorma": wrap(b)
        if tech == "adapter": b.ff = Adapter(b.ff, b.n1.normalized_shape[0], r)
    if tech == "bitfit":
        for n, p in m.named_parameters(): p.requires_grad_(n.endswith("bias") or ".n" in n)
    return m
def n_train(m): return sum(p.numel() for p in m.parameters() if p.requires_grad), sum(p.numel() for p in m.parameters())

# ---------- training loop: loss_fn(model, *batch) ; sample() -> batch ; ev(model) -> number, lower is better ----------
def fit(m, loss_fn, sample, steps, lr, ev=None, every=250, hours=5.0, acc=1, wd=0.01, warm=100, log=50,
        patience=None, save_path=None, save_cfg=None, ckpt_min=0, resume=None, clip=1.0, max_loss=None):
    m.to(DEV).train(); ps = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(ps, lr=lr, weight_decay=wd, betas=(0.9, 0.95))
    sc = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    s, elapsed0, best, bst, bad, run = 0, 0.0, 1e9, None, 0, 0.0
    best_tr, btr = 1e9, None
    snap = lambda: {k: p.detach().cpu().clone() for k, p in m.named_parameters() if p.requires_grad}
    if resume:
        d = torch.load(resume, map_location=DEV); m.load_state_dict(d["sd"])
        try: opt.load_state_dict(d["opt"]); sc.load_state_dict(d["scaler"])
        except Exception: print("   (optimizer state not restored, continuing)")
        s, elapsed0, best, bst = d.get("step", 0), d.get("elapsed", 0.0), d.get("best", 1e9), d.get("bst")
        print(f"resumed {resume}: step {s}, {elapsed0/3600:.2f}h trained", flush=True)
    t0, last = time.time(), elapsed0
    while s < steps:
        if s == 25 and not resume and not ckpt_min:
            steps = min(steps, max(30, int(hours * 3600 / ((time.time() - t0) / 25))))
        f = min(1, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * s / steps)))
        for g in opt.param_groups: g["lr"] = lr * f
        step_loss = 0.0
        for _ in range(acc):
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"): loss = loss_fn(m, *sample()) / acc
            sc.scale(loss).backward(); run += loss.item(); step_loss += loss.item()
        if max_loss and (not math.isfinite(step_loss) or step_loss > max_loss):   # skip divergent step
            opt.zero_grad(set_to_none=True); s += 1
            if s % log == 0: print(f"step {s}/{steps} SKIP spike {step_loss:.1f}", flush=True); run = 0.0
            continue
        sc.unscale_(opt); nn.utils.clip_grad_norm_(ps, clip); sc.step(opt); sc.update(); opt.zero_grad(set_to_none=True); s += 1
        el = elapsed0 + (time.time() - t0)
        if s % log == 0:
            sm = run / log; print(f"step {s}/{steps} loss {sm:.4f} | {el/3600:.2f}h", flush=True); run = 0.0
            if sm < best_tr: best_tr, btr = sm, snap()                 # lowest smoothed train loss
        if save_path and ckpt_min and el - last >= ckpt_min * 60:
            last = el; cp = f"{save_path}_{el/3600:.1f}h.pt"
            torch.save(dict(cfg=save_cfg, sd=m.state_dict(), opt=opt.state_dict(), scaler=sc.state_dict(),
                            step=s, elapsed=el, best=best, bst=bst), cp)
            import glob, re
            keep = sorted(glob.glob(f"{save_path}_*h.pt"), key=lambda p: float(re.search(r"_([0-9.]+)h", p).group(1)))
            for p in keep[:-2]:
                try: os.remove(p)
                except Exception: pass
            print(f"   [ckpt] saved {cp} (step {s}); kept newest 2", flush=True)
        if ev and (s % every == 0 or s == steps):
            v = ev(m); m.train(); print(f"   eval {v:.4f} (lower is better)", flush=True)
            if v < best: best, bst, bad = v, snap(), 0                 # lowest val metric
            else:
                bad += 1
                if patience and bad >= patience: print(f"   early stop at step {s}: no val improvement for {patience} evals", flush=True); break
    final = snap()
    m._ckpts = {"val": bst or final, "train": btr or final, "final": final}   # 3 weight sets for comparison
    if bst: m.load_state_dict(bst, strict=False)
    return m.eval()
def latest_ckpt(stem="ckpt"):
    import glob, re
    c = []
    for root in (".", "/kaggle/input", OUT): c += glob.glob(f"{root}/**/{stem}_*h.pt", recursive=True)
    if not c: return None
    return max(c, key=lambda p: float(re.search(r"_([0-9.]+)h", p).group(1)))

# ---------- generation (encoder runs once; decoder re-reads the prefix each step) ----------
@torch.no_grad()
def generate(m, src, pre, n=200, temp=0.0, top_p=1.0, rep=1.2, nrep=3, minlen=0):
    m.eval().to(DEV); src, out = src.to(DEV), pre.to(DEV)
    with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
        mem, mm = m.encode(src); done = torch.zeros(len(src), dtype=torch.bool, device=DEV)
        for t in range(n):
            lg = m.decode(out, mem, mm)[:, -1].float(); lg[:, PAD] = lg[:, SEP] = lg[:, CLS] = lg[:, BOS] = -1e9
            if t < minlen: lg[:, EOS] = -1e9
            seen = torch.zeros_like(lg, dtype=torch.bool).scatter_(1, out, True); lg = torch.where(seen, torch.where(lg > 0, lg / rep, lg * rep), lg)
            if nrep:
                for r in range(len(out)):
                    w = out[r].tolist()
                    if len(w) >= nrep: lg[r, [x[-1] for x in (zip(*[w[i:] for i in range(nrep)])) if list(x[:-1]) == w[-(nrep - 1):]]] = -1e9
            if temp > 0:
                pr = F.softmax(lg / temp, -1); sp, si = pr.sort(-1, descending=True); sp[(sp.cumsum(-1) - sp) > top_p] = 0
                nx = si.gather(1, torch.multinomial(sp / sp.sum(-1, keepdim=True), 1))[:, 0]
            else: nx = lg.argmax(-1)
            nx = torch.where(done, torch.full_like(nx, PAD), nx); out = torch.cat([out, nx[:, None]], 1); done |= nx == EOS
            if done.all(): break
    return [[x for x in row[pre.size(1):] if x != PAD] for row in out.tolist()]

# ---------- encoder pooling for classification tasks (phases 3-5) ----------
def pool(m, ids, w=None):  # mean of encoder outputs over the tokens with weight w (default: all non-pad tokens)
    h, mm = m.encode(ids); w = (mm[:, 0, 0, :] if w is None else w).to(h.dtype)[..., None]; return (h * w).sum(1) / w.sum(1).clamp(min=1)
def chunk_ids(tok, texts, size=512, head=2, tail=2):  # long document -> first `head` + last `tail` chunks of `size` tokens
    out = []
    for ids in tok.batch(texts):
        ch = [ids[i:i + size] for i in range(0, max(len(ids), 1), size)]; ch = ch if len(ch) <= head + tail else ch[:head] + ch[-tail:]
        out.append(ch + [[EOS]] * (head + tail - len(ch)))
    return out, [[len(c) > 1 or c[0] != EOS for c in ch] for ch in out]
def padto(rows, T=None):
    T = T or max(len(r) for r in rows); a = np.full((len(rows), T), PAD, np.int64)
    for i, r in enumerate(rows): a[i, :len(r)] = r[:T]
    return torch.from_numpy(a)
def doc_vec(m, ch, ok):  # ch: (B,K,T) ids, ok: (B,K) bool -> (B,d) mean over the real chunks
    B, K, T = ch.shape; v = pool(m, ch.view(B * K, T)).view(B, K, -1); o = ok[..., None].to(v.dtype); return (v * o).sum(1) / o.sum(1).clamp(min=1)

# ---------- outputs ----------
def submit(obj, tag):  # prediction.json at the root of the zip (Codabench format)
    p = f"{OUT}/{tag}_prediction.json"; json.dump(obj, open(p, "w"), ensure_ascii=False); z = f"{OUT}/{tag}_submission.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f: f.write(p, "prediction.json")
    assert zipfile.ZipFile(z).namelist() == ["prediction.json"]; return z
def bertscore(h, r):
    try:
        try: import bert_score
        except ImportError: import subprocess, sys; subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bert_score"], check=True); import importlib; importlib.invalidate_caches()
        from bert_score import BERTScorer; global _SC
        _SC = globals().get("_SC") or BERTScorer(lang="en", batch_size=16); return float(_SC.score(h, r)[2].mean())
    except Exception as e:
        print("BERTScore unavailable (", str(e)[:60], ") - using token F1"); from collections import Counter
        f = lambda a, b: (lambda x, y: 2 * sum((x & y).values()) / max(1, sum(x.values()) + sum(y.values())))(Counter(a.split()), Counter(b.split()))
        return float(np.mean([f(a, b) for a, b in zip(h, r)]))
def zip_all(name="ALL_outputs.zip"):  # zip every output file (not the big temporary data) into one archive
    z = f"{OUT}/{name}"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for p in sorted(glob.glob(f"{OUT}/*")):
            if os.path.isfile(p) and not p.endswith(name) and not p.endswith(".npy"): f.write(p, os.path.basename(p))
    print(z, f"{os.path.getsize(z)/1e6:.1f} MB"); return z