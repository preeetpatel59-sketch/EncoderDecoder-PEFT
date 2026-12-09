import os, re, json, glob, math, time, random, zipfile, subprocess, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter

REPO = "Exploration-Lab/CS-781-Capstone"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
AB = r"\b(?:No|Nos|v|vs|Sec|Art|Dr|Mr|Mrs|Ms|Smt|Shri|Ltd|Pvt|Co|St|Hon|Rs|Cr|Crl|Ors|Anr|Addl|Dy|Ch|Vol|Para|Cl|Ex|Rev|viz|cf)\."
DEFAULT = dict(src=64, gen=48, kmax=45, scales=(0.6, 0.8, 1.0, 1.25), faith=(0.0, 0.2, 0.4), mmr=0.5, align_min=0.15, max_pairs=150000, dev_docs=120, lr=3e-4, lr_cond=1e-3, wd=0.01,
               warm=100, eval=500, bs=32, gbs=128, rep=1.2, minlen=6, maxw=400, seed=0, smoke=0, out="/kaggle/working", r=16, alpha=32, adapter_r=64,
               epochs=3, hours=5.0, teacher="", dump_teacher=0)


def pick(path, pats):
    if path and os.path.exists(path):
        return path
    for p in pats:
        h = sorted(x for x in glob.glob("/kaggle/input/**/" + p, recursive=True) if os.path.isfile(x) and "trainable" not in x and "resume" not in x)
        if h:
            return h[0]
    raise FileNotFoundError(f"set the path variable; files seen: {[x for x in glob.glob('/kaggle/input/**/*', recursive=True) if os.path.isfile(x)][:60]}")


def find(name, keys=("phase_6", "phase6", "summ")):
    h = [x for r in ("/kaggle/input", "/kaggle/working", ".") for x in glob.glob(f"{r}/**/{name}", recursive=True) if any(k in x.lower() for k in keys)]
    return min(h, key=len) if h else None


def load(path):
    raw = json.load(open(path, encoding="utf-8"))
    if isinstance(raw, dict):
        raw = [{**v, "id": v.get("id", k)} if isinstance(v, dict) else {"id": k, "document": v} for k, v in raw.items()]
    g = lambda r, ks: next((r[k] for k in ks if r.get(k) is not None), "")
    fix = lambda t: re.sub(r"\s+", " ", " ".join(map(str, t)) if isinstance(t, list) else str(t)).strip()
    print("fields of the first record:", list(raw[0].keys()), flush=True)
    return [dict(id=r.get("id"), doc=fix(g(r, ("document", "text", "judgment", "case_text"))), sum=fix(g(r, ("summary", "reference", "headnote", "abstract")))) for r in raw]


def get_data(dest="/kaggle/working/phase6_data"):
    p = {n: find(n) for n in ("train.json", "test.json")}
    if not all(p.values()):
        from huggingface_hub import HfApi, hf_hub_download, login
        try:
            from kaggle_secrets import UserSecretsClient
            login(token=UserSecretsClient().get_secret("HF_TOKEN"))
        except Exception:
            login(token=os.environ.get("HF_TOKEN"))
        fs = HfApi().list_repo_files(REPO, repo_type="dataset")
        for n in p:
            c = [f for f in fs if f.lower().endswith("/" + n) and ("phase_6" in f.lower() or "summ" in f.lower())]
            assert c, f"{n} not found; files: {fs[:20]}"
            p[n] = hf_hub_download(REPO, min(c, key=len), repo_type="dataset", local_dir=dest)
    return load(p["train.json"]), load(p["test.json"])


def sents(t):
    t = re.sub(AB, lambda m: m.group()[:-1] + "\x00", t, flags=re.I)
    t = re.sub(r"\b([A-Z])\.", "\\1\x00", t)
    t = re.sub(r"(\d)\.(?=\d)", "\\1\x00", t)
    return [p.replace("\x00", ".").strip() for p in re.split(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])", t) if len(p.split()) >= 3]


def feats(S, X):
    n = len(S); c = np.asarray(X.mean(0)).ravel(); c = c / (np.linalg.norm(c) + 1e-9); i = np.arange(n)
    return np.c_[X @ c, i / n, np.minimum(i, 40), np.minimum(n - 1 - i, 40), [math.log1p(len(s.split())) for s in S], [sum(ch.isdigit() for ch in s) / len(s) for s in S], np.asarray(X.sum(1)).ravel()]


def prepare(tr, te, cfg):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.ensemble import HistGradientBoostingClassifier
    random.Random(0).shuffle(tr)
    nd = min(cfg["dev_docs"], max(8, len(tr) // 30)); dv, tr = tr[:nd], tr[nd:]
    for d in tr + dv + te:
        d["S"], d["R"] = sents(d["doc"]), sents(d["sum"]) if d["sum"] else []
    txt = [s for d in random.Random(1).sample(tr, min(len(tr), 3000)) for s in d["S"] + d["R"]]
    tv = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_features=80000).fit(txt)
    Fm, Lb, nm = [], [], []
    for k, d in enumerate(tr + dv):
        d["P"] = []
        if not d["S"] or not d["R"]:
            continue
        X = tv.transform(d["S"]); sim = (tv.transform(d["R"]) @ X.T).toarray(); b = sim.argmax(1)
        d["P"] = [(j, int(b[j])) for j in range(len(b)) if sim[j, b[j]] >= cfg["align_min"]]
        if k < len(tr):
            y = np.zeros(len(d["S"])); y[[i for _, i in d["P"]]] = 1
            Fm.append(feats(d["S"], X)); Lb.append(y); nm.append((len(d["S"]), len(d["R"])))
    clf = HistGradientBoostingClassifier(max_iter=100, max_depth=6).fit(np.vstack(Fm), np.concatenate(Lb))
    kfit = np.polyfit(np.log([n for n, _ in nm]), np.log([m for _, m in nm]), 1)
    words = lambda L, f: np.percentile([len(f(d).split()) for d in L], [50, 90]).astype(int).tolist()
    st = dict(train_docs=len(tr), dev_docs=len(dv), test_docs=len(te), doc_words_p50_p90=words(tr, lambda d: d["doc"]), summary_words_p50_p90=words(tr, lambda d: d["sum"]),
              doc_sents_p50=int(np.median([n for n, _ in nm])), summary_sents_p50=int(np.median([m for _, m in nm])), aligned_pairs=sum(len(d["P"]) for d in tr), selector_pos_rate=float(np.concatenate(Lb).mean()))
    print(st, flush=True)
    mk = lambda L: [(d["S"][i], d["R"][j], f'{d["id"]}|{j}') for d in L for j, i in d["P"]]
    pr, dp = mk(tr), mk(dv); random.Random(2).shuffle(pr)
    return tr, dv, te, tv, clf, kfit, pr[:cfg["max_pairs"]], dp, st


def rank(d, tv, clf, k, lam):
    if not d["S"]:
        return []
    X = tv.transform(d["S"]); sc = clf.predict_proba(feats(d["S"], X))[:, 1]; G = (X @ X.T).toarray(); sel, red = [], np.zeros(len(sc))
    for _ in range(min(k, len(sc))):
        s = sc - lam * red; s[sel] = -9; i = int(s.argmax()); sel.append(i); red = np.maximum(red, G[i])
    return sel


_T = None


def _enc1(s):
    return _T.encode(s)


def enc(tok, pairs, S, T):
    global _T
    _T = tok
    try:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(4) as p:
            a = p.map(_enc1, [x[0] for x in pairs], chunksize=512); b = p.map(_enc1, [x[1] for x in pairs], chunksize=512)
    except Exception:
        a, b = [tok.encode(x[0]) for x in pairs], [tok.encode(x[1]) for x in pairs]
    L = S + 1 + T + 1; X = np.full((len(pairs), L), tok.pad_id, np.int64); M = np.zeros((len(pairs), L), bool)
    for r, (u, v) in enumerate(zip(a, b)):
        u, v = u[:S], v[:T] + [tok.eos_id]
        X[r, S - len(u):S], X[r, S], X[r, S + 1:S + 1 + len(v)], M[r, S + 1:S + 1 + len(v)] = u, tok.eos_id, v, True
    return X, M


class LoRMALinear(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.s = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.out_features)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        y0 = F.linear(x, self.base.weight.to(x.dtype))
        y = y0 + self.s * F.linear(F.linear(y0, self.A.to(x.dtype)), self.B.to(x.dtype))
        return y if self.base.bias is None else y + self.base.bias.to(x.dtype)


class LoRALinear(nn.Module):              # additive low-rank update: y = Wx + (alpha/r) * B(A x)
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.s = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        y = F.linear(x, self.base.weight.to(x.dtype))
        y = y + self.s * F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype))
        return y if self.base.bias is None else y + self.base.bias.to(x.dtype)


class Adapter(nn.Module):
    def __init__(self, blk, d, r):
        super().__init__()
        self.blk, self.down, self.up = blk, nn.Linear(d, r), nn.Linear(r, d)
        nn.init.zeros_(self.up.weight); nn.init.zeros_(self.up.bias)

    def forward(self, x):
        x = self.blk(x)
        return x + self.up(F.gelu(self.down(x)))


def adapt(bb, tech, cfg):
    lm = bb.model
    if tech in ("lorma", "adapter", "lora"):
        for p in lm.parameters():
            p.requires_grad_(False)
    if tech == "lorma":
        for n in bb.linear_names():
            par = lm; *pa, leaf = n.split(".")
            for q in pa:
                par = getattr(par, q)
            setattr(par, leaf, LoRMALinear(getattr(par, leaf), cfg["r"], cfg["alpha"]))
    if tech == "lora":
        for n in bb.linear_names():
            par = lm; *pa, leaf = n.split(".")
            for q in pa:
                par = getattr(par, q)
            setattr(par, leaf, LoRALinear(getattr(par, leaf), cfg["r"], cfg["alpha"]))
    if tech == "adapter":
        for i, b in enumerate(lm.blocks):
            if type(b).__name__ == "FeedForward":
                lm.blocks[i] = Adapter(b, bb.d_model, cfg["adapter_r"])
        for p in lm.norm_f.parameters():
            p.requires_grad_(True)
    return lm


class Cond(nn.Module):
    def __init__(self, lm):
        super().__init__()
        W = (lm.tok_emb if hasattr(lm, "tok_emb") else lm.embed.tok).weight
        self.W, self.add, d = [W], None, W.size(1)
        self.proj = nn.Linear(d, d); nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)
        (lm.tok_emb if hasattr(lm, "tok_emb") else lm.embed).register_forward_hook(lambda m, i, o: o if self.add is None else o + self.add.to(o.dtype))

    def set(self, src, pad):
        m = (src != pad).float()[..., None]
        self.add = self.proj(((self.W[0][src] * m).sum(1) / m.sum(1).clamp(min=1)).to(self.proj.weight.dtype))[:, None]


def fwd(lm, x):
    o = lm(x)
    return o[0] if isinstance(o, tuple) else o


def tstate(lm, cond):
    d = {k: v.detach().cpu().clone() for k, v in lm.named_parameters() if v.requires_grad}
    d.update({"cond." + k: v.detach().cpu().clone() for k, v in cond.proj.state_dict().items()})
    return d


def load_t(lm, cond, d):
    lm.load_state_dict({k: v for k, v in d.items() if not k.startswith("cond.")}, strict=False)
    cond.proj.load_state_dict({k[5:]: v for k, v in d.items() if k.startswith("cond.")})


def train(lm, cond, tok, tr, dp, cfg, name):
    S, T = cfg["src"], cfg["gen"]; X, M = enc(tok, tr, S, T); Xd, Md = enc(tok, dp[:600], S, T)
    ps, pc = [p for p in lm.parameters() if p.requires_grad], list(cond.proj.parameters())
    opt = torch.optim.AdamW([dict(params=ps, lr=cfg["lr"]), dict(params=pc, lr=cfg["lr_cond"])], weight_decay=cfg["wd"]); base = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")

    def loss_of(x, m):
        x, m = x.to(DEV), m.to(DEV)[:, 1:].reshape(-1); cond.set(x[:, :S], tok.pad_id)
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            lg = fwd(lm, x[:, :-1])
        return F.cross_entropy(lg.float().reshape(-1, lg.size(-1))[m], x[:, 1:].reshape(-1)[m])

    @torch.no_grad()
    def nll():
        lm.eval(); v = np.mean([float(loss_of(torch.from_numpy(Xd[i:i + 64]), torch.from_numpy(Md[i:i + 64]))) for i in range(0, len(Xd), 64)]); lm.train(); return v

    sk = glob.glob(f"/kaggle/input/**/{name}_best_trainable.pt", recursive=True)
    if sk and cfg.get("resume", False):
        load_t(lm, cond, torch.load(sk[0], map_location="cpu")); print("resumed from", sk[0])
    rng, step, t0, hist = np.random.default_rng(cfg["seed"]), 0, time.time(), []
    total, best, bst = cfg["epochs"] * len(X) // cfg["bs"], 1e9, None
    print(f"{len(X)} training pairs, {len(ps)} trainable tensors ({sum(p.numel() for p in ps) / 1e6:.1f}M) + conditioner, {total} steps planned", flush=True)
    lm.train()
    while step < total:
        for b in np.array_split(rng.permutation(len(X)), max(1, len(X) // cfg["bs"])):
            if step == 25:
                total = min(total, int(cfg["hours"] * 3600 / ((time.time() - t0) / 25)))
            if step >= total:
                break
            f = min(1, (step + 1) / cfg["warm"]) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * step / total)))
            for g, b0 in zip(opt.param_groups, base):
                g["lr"] = b0 * f
            loss = loss_of(torch.from_numpy(X[b]), torch.from_numpy(M[b]))
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(ps + pc, 1.0); scaler.step(opt); scaler.update(); step += 1
            if step % cfg["eval"] == 0 or step == total:
                v = nll(); hist.append((step, float(loss), v)); print(f"step {step}/{total} train {float(loss):.3f} dev-pair NLL {v:.4f} | {(time.time() - t0) / 60:.0f} min", flush=True)
                if v < best:
                    best, bst = v, tstate(lm, cond); torch.save(bst, f"{cfg['out']}/{name}_best_trainable.pt")
    if bst is None:
        bst = tstate(lm, cond)
    load_t(lm, cond, bst); return hist, time.time() - t0


@torch.no_grad()
def generate(lm, cond, tok, srcs, cfg):
    S, T, bs, pad, eos = cfg["src"], cfg["gen"], cfg["gbs"], tok.pad_id, tok.eos_id; cached = hasattr(lm, "tok_emb"); lm.eval(); out = []
    for i in range(0, len(srcs), bs):
        ch = srcs[i:i + bs]; B = len(ch); x = torch.full((B, S + 1), pad, dtype=torch.long); x[:, S] = eos
        for r, s in enumerate(ch):
            a = tok.encode(s)[:S]
            if a:
                x[r, S - len(a):S] = torch.tensor(a)
        x = x.to(DEV); cond.set(x[:, :S], pad); gen, kv, cur, done, seen = [], None, x, torch.zeros(B, dtype=torch.bool, device=DEV), None
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            for t in range(T):
                if cached:
                    lg, kv = lm(cur, kv_cache=kv, pos_offset=0 if t == 0 else S + t)
                else:
                    lg = fwd(lm, torch.cat([x] + [g[:, None] for g in gen], 1))
                l = lg[:, -1].float()
                if seen is None:
                    seen = torch.zeros_like(l, dtype=torch.bool)
                l = torch.where(seen, torch.where(l > 0, l / cfg["rep"], l * cfg["rep"]), l); l[:, pad] = -1e9
                if t < cfg["minlen"]:
                    l[:, eos] = -1e9
                nx = l.argmax(-1); seen[torch.arange(B, device=DEV), nx] = True; gen.append(nx); done |= nx == eos; cur = nx[:, None]
                if done.all():
                    break
        for row in torch.stack(gen, 1).tolist():
            out.append(tok.decode(row[:row.index(eos)] if eos in row else row).strip())
    return out


def summarize(lm, cond, tok, docs, tv, clf, kfit, cfg):
    flat = []
    for d in docs:
        n = len(d["S"]); d["K"] = int(np.clip(round(math.exp(kfit[1] + kfit[0] * math.log(max(n, 1)))), 3, cfg["kmax"]))
        d["rk"] = rank(d, tv, clf, math.ceil(max(cfg["scales"]) * d["K"]), cfg["mmr"]); flat += [d["S"][i] for i in d["rk"]]
    g = iter(generate(lm, cond, tok, flat, cfg))
    for d in docs:
        d["G"] = {i: next(g) for i in d["rk"]}


FB = [0, 0]


def assemble(d, sc, cfg, th=0.0, copy=False):
    out, seen = [], set()
    for i in sorted(d["rk"][:max(1, round(sc * d["K"]))]):
        g = d["S"][i] if copy else d["G"][i]; w = g.split(); FB[1] += 1
        if not copy and (len(w) < 4 or len(set(w)) < 0.4 * len(w) or tokf1([g], [d["S"][i]]) < th):
            g, FB[0] = d["S"][i], FB[0] + 1
        k = re.sub(r"\W+", "", g.lower())[:80]
        if k not in seen:
            seen.add(k); out.append(g)
    return " ".join(" ".join(out).split()[:cfg["maxw"]]) or d["doc"][:1500]


def tokf1(h, r):
    f = []
    for a, b in zip(h, r):
        a, b = Counter(a.lower().split()), Counter(b.lower().split()); o = sum((a & b).values())
        f.append(2 * o / max(1, sum(a.values()) + sum(b.values())))
    return float(np.mean(f))


def metric(h, r):
    try:
        try:
            from bert_score import score
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bert_score"]); from bert_score import score
        return float(score(h, r, lang="en", batch_size=16)[2].mean()), "BERTScore-F1"
    except Exception as e:
        print("!!! BERTScore unavailable (", str(e)[:100], ") - token-F1 used: turn Internet on for a real score", flush=True)
        return tokf1(h, r), "token-F1"


def write_zip(path, preds):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("prediction.json", json.dumps(preds))
    with zipfile.ZipFile(path) as z:
        assert z.namelist() == ["prediction.json"]


def run(name, A, ckpt, tokf, tech, cfg):
    cfg = {**DEFAULT, **cfg}; out = cfg["out"]; os.makedirs(out, exist_ok=True); torch.manual_seed(cfg["seed"]); T0 = time.time()
    tr, te = get_data()
    if cfg["smoke"]:
        tr, te = tr[:cfg["smoke"]], te[:6]; cfg.update(epochs=1, max_pairs=500, dev_docs=8, kmax=6, eval=10)
    tr, dv, te, tv, clf, kfit, pairs, dpairs, st = prepare(tr, te, cfg)
    tp = glob.glob(f"/kaggle/input/**/{cfg['teacher']}", recursive=True) if cfg["teacher"] else []
    if tp:
        t = json.load(open(tp[0])); extra = [(s, t[k], k) for s, _, k in pairs if k in t]; pairs += extra; print(f"knowledge distillation: {len(extra)} teacher-written targets added to {len(pairs) - len(extra)} reference targets", flush=True)
    tok = A.load_tokenizer(tokf); bb = A.load_backbone(ckpt, device="cpu"); lm = adapt(bb, tech, cfg); cond = Cond(lm); lm.to(DEV); cond.to(DEV)
    ntr = sum(p.numel() for p in lm.parameters() if p.requires_grad); nall = sum(p.numel() for p in lm.parameters())
    hist, tsec = train(lm, cond, tok, pairs, dpairs, cfg, name)
    t1 = time.time(); summarize(lm, cond, tok, dv, tv, clf, kfit, cfg); refs = [d["sum"] for d in dv]; res = {}
    for sc in cfg["scales"]:
        for th in cfg["faith"]:
            res[(sc, th)], mn = metric([assemble(d, sc, cfg, th) for d in dv], refs); print(f"dev {mn} | length scale {sc} | min overlap with source {th}: {res[(sc, th)]:.4f}", flush=True)
    top = sorted(res, key=res.get, reverse=True)[:3]; best = top[0]; base, _ = metric([assemble(d, best[0], cfg, copy=True) for d in dv], refs); FB[:] = [0, 0]; [assemble(d, *best[:1], cfg, best[1]) for d in dv]
    print(f"best dev {mn} {res[best]:.4f} at {best}; the same sentences copied unchanged from the source (no model, diagnosis only): {base:.4f}; sentences replaced by their source: {FB[0]}/{FB[1]}", flush=True)
    summarize(lm, cond, tok, te, tv, clf, kfit, cfg)
    for sc, th in top:
        write_zip(f"{out}/{name}_scale{sc}_overlap{th}_dev{res[(sc, th)]:.4f}_submission.zip", [{"id": d["id"], "summary": assemble(d, sc, cfg, th)} for d in te])
    if cfg["dump_teacher"]:
        sub = pairs[:cfg["dump_teacher"]]; g = generate(lm, cond, tok, [p[0] for p in sub], cfg)
        json.dump({p[2]: x for p, x in zip(sub, g) if len(x.split()) >= 4 and len(set(x.split())) >= 0.4 * len(x.split())}, open(f"{out}/p6_teacher_pairs.json", "w")); print("teacher-written targets saved:", len(g))
    json.dump(dict(name=name, technique=tech, metric=mn, dev_by_setting={f"{k[0]}|{k[1]}": v for k, v in res.items()}, best_setting=list(best), copy_baseline=base, trainable=ntr, total=nall, params_M=nall / 1e6, train_seconds=tsec,
                   generate_seconds=time.time() - t1, history=hist, stats=st, cfg={k: v for k, v in cfg.items() if isinstance(v, (int, float, str, tuple))}, k_fit=kfit.tolist()), open(f"{out}/{name}_summary.json", "w"), indent=1)
    zp = f"{out}/{name}_ALL_outputs.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(glob.glob(f"{out}/*")):
            if os.path.isfile(f) and not f.endswith("_ALL_outputs.zip"):
                z.write(f, os.path.basename(f))
    print(zp, f"{os.path.getsize(zp) / 1e6:.1f} MB | total {(time.time() - T0) / 3600:.2f} h")
