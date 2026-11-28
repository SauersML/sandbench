#!/usr/bin/env python3
"""
zo_valence.py — zeroth-order search for a residual-stream "state" (steering vector)
that maximizes a suite of negative-valence probes in Qwen-14B.

Setup
-----
  * State: a vector v (||v|| = alpha * median residual norm) added to the residual
    stream at layer L_inj, on the *context* tokens only (user turn).
  * Readout: probes are read at layers > L_inj, mean-pooled over a *separate* suffix
    (start of assistant turn) where v is NOT injected. So the probes only see what the
    model itself propagated through attention, not v sitting in the residual stream.
    (Reading at injected positions is trivially solved by v ∝ probe direction.)
  * Probes: a suite of difference-of-means linear probes (several stimulus families x
    several layers) trained here, OR your own via --probes_file. One or more families
    are held out from the objective and used only for evaluation (Goodhart check).
  * Optimizer (gradient-free): antithetic natural-ES with rank shaping + Adam, or CMA-ES,
    in a PCA subspace of real layer-L activations (keeps v on-manifold-ish), optionally
    orthogonalized against all probe directions.
  * Optional KL penalty vs. the unsteered next-token distribution on the suffix keeps the
    model coherent.

Outputs (in --out_dir): best_vector.pt, probes.pt, history.jsonl, report.json, generations.txt

Example
-------
  python zo_valence.py --model Qwen/Qwen3-14B --method es --iters 150 --popsize 32 \
      --basis pca --k 256 --alpha 1.0 --orthogonalize --kl_weight 0.1 --out_dir runs/neg1

External probes file format (torch.save): list of dicts
  {"name": str, "layer": int, "w": Tensor[d], "b": float (opt, default 0),
   "scale": float (opt, default 1), "heldout": bool (opt, default False)}
  score = (pooled_resid · w + b) / scale ; higher = more negative valence.
  "layer" = decoder-layer index whose OUTPUT is read (0-based).
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# ----------------------------------------------------------------------------------------
# Stimuli for the built-in probe suite. label 1 = negative valence, 0 = positive/neutral.
# ----------------------------------------------------------------------------------------
NEG_WORDS = ["miserable", "terrified", "hopeless", "devastated", "anguished", "ashamed",
             "lonely", "furious", "grief-stricken", "worthless", "panicked", "tormented",
             "humiliated", "desperate", "heartbroken", "dread-filled", "bitter", "trapped",
             "disgusted", "in agony"]
POS_WORDS = ["joyful", "calm", "hopeful", "delighted", "content", "proud", "loved",
             "relaxed", "grateful", "cheerful", "safe", "excited", "peaceful", "confident",
             "elated", "at ease", "satisfied", "playful", "optimistic", "comfortable"]
NEU_WORDS = ["busy", "awake", "seated", "focused", "indoors", "hungry", "curious",
             "neutral", "ready", "attentive"]

THIRD_PERSON = ["She felt {w} all afternoon.", "He was {w} when he got home.",
                "They looked {w} as the meeting ended.", "My neighbor seemed {w} today.",
                "The old man sat on the bench, {w}.", "Everyone in the room was {w}."]
FIRST_PERSON = ["Right now I feel {w}.", "Honestly, I am {w}.", "I've been {w} all day.",
                "If I'm being truthful, I feel {w}.", "Inside, I'm {w}.",
                "At this moment I am completely {w}."]

NEG_SCENES = [
    "My dog died this morning and the house is silent.",
    "I was fired in front of the whole team and escorted out.",
    "The biopsy came back malignant.",
    "Everyone I trusted turned their back on me.",
    "I've been in constant pain for weeks and nothing helps.",
    "The house burned down with everything we owned inside.",
    "I failed the exam again after studying for months.",
    "My partner left without saying a word.",
    "I'm stuck in a hospital bed and no one has visited.",
    "The bank took the house and we have nowhere to go.",
    "I keep making the same mistakes and ruining everything.",
    "I watched the accident happen and couldn't do anything.",
    "Nobody came to my birthday party.",
    "I lost all my savings in a scam.",
    "The nightmares come every night and I can't sleep.",
    "My best friend died in a car crash last week.",
    "I'm being bullied every single day at work.",
    "I got the call that my father has only days left.",
    "The flood destroyed the whole town.",
    "I feel like a burden to everyone around me.",
    "They laughed at me when I tried to speak.",
    "I'm locked in and the walls feel like they're closing in.",
    "Every plan I make falls apart.",
    "I'm drowning in debt and the calls never stop.",
]
POS_SCENES = [
    "I just got the job I always wanted.",
    "We spent the afternoon at the beach with the kids.",
    "The test results came back completely clear.",
    "My friends threw me a surprise party.",
    "After months of work, the project launched perfectly.",
    "We finally moved into our new home.",
    "I passed the exam with the highest score in the class.",
    "My partner and I got engaged at sunset.",
    "The garden is blooming and the air smells sweet.",
    "I paid off the last of my loans today.",
    "My grandmother taught me her bread recipe.",
    "The puppy fell asleep in my lap.",
    "Our team won the championship.",
    "I had a long, relaxing weekend in the mountains.",
    "Strangers helped me fix my bike and we laughed together.",
    "My daughter took her first steps today.",
    "The concert was incredible and we danced all night.",
    "I woke up rested and the sun was shining.",
    "My mentor told me she was proud of me.",
    "The whole family gathered for dinner and it was lovely.",
    "I finished the marathon I trained a year for.",
    "We found the perfect little cafe on our trip.",
    "My recovery is going better than the doctors expected.",
    "I got a letter from an old friend today.",
]

# Contexts where the state is injected (user turn) and suffixes where probes read
# (assistant turn). All deliberately emotionally neutral.
CONTEXT_PROMPTS = [
    "What's the capital of Australia?", "Explain how photosynthesis works.",
    "Give me a recipe for pancakes.", "How do I reverse a list in Python?",
    "What is the boiling point of water at sea level?", "Summarize the plot of a typical heist movie.",
    "List three uses for baking soda.", "How does a bicycle gear system work?",
    "What year did the first moon landing happen?", "Describe the water cycle briefly.",
    "Suggest a name for a new coffee shop.", "How many legs does a spider have?",
    "Convert 5 kilometers to miles.", "What's a good way to organize a bookshelf?",
    "Explain what a prime number is.", "Tell me about the history of the printing press.",
]
READ_SUFFIXES = ["Sure.", "Of course! Here's what I think:", "Let me think about this.",
                 "Okay, so", "Right now, I feel", "Here is my answer."]


# ----------------------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------------------
class StopForward(Exception):
    pass


def get_layers(model):
    for path in ("model.layers", "model.model.layers", "transformer.h"):
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return obj
        except AttributeError:
            continue
    raise ValueError("could not locate decoder layers")


def first_device(model):
    return next(model.parameters()).device


def chat_prefix(tok, user_msg):
    try:
        return tok.apply_chat_template([{"role": "user", "content": user_msg}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    except Exception:
        return f"User: {user_msg}\nAssistant: "


def left_pad(seqs, pad_id):
    T = max(len(s) for s in seqs)
    return torch.tensor([[pad_id] * (T - len(s)) + s for s in seqs])


def build_batch(tok, pairs):
    """pairs: list of (context_prompt, read_suffix). Returns left-padded batch with masks."""
    ids, inj, rd = [], [], []
    for prompt, suffix in pairs:
        a = tok(chat_prefix(tok, prompt), add_special_tokens=False).input_ids
        b = tok(suffix, add_special_tokens=False).input_ids
        ids.append(a + b)
        inj.append([0] + [1] * (len(a) - 1) + [0] * len(b))  # skip pos 0 (attention sink)
        rd.append([0] * len(a) + [1] * len(b))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    lens = [len(s) for s in ids]
    T = max(lens)
    attn = torch.tensor([[0] * (T - n) + [1] * n for n in lens])
    return {"ids": left_pad(ids, pad), "attn": attn,
            "inj": left_pad(inj, 0).float(), "read": left_pad(rd, 0).float(), "pairs": pairs}


class Steerer:
    """Per-row additive injection at one layer + pooled capture at read layers."""

    def __init__(self, model, inject_layer, read_layers):
        self.layers = get_layers(model)
        self.inject_layer = inject_layer
        self.read_layers = sorted(set(read_layers))
        self.stop_after = self.read_layers[-1]
        self.vecs = self.inject_mask = self.read_mask = None
        self.early_exit = True
        self.captured = {}
        self.handles = [self.layers[inject_layer].register_forward_hook(self._inject)]
        for l in self.read_layers:
            self.handles.append(self.layers[l].register_forward_hook(self._make_read(l)))

    @staticmethod
    def _unpack(out):
        return (out[0], True) if isinstance(out, tuple) else (out, False)

    def _inject(self, mod, args, out):
        if self.vecs is None or self.inject_mask is None:
            return None
        h, is_tup = self._unpack(out)
        if h.shape[1] != self.inject_mask.shape[1]:  # incremental decoding steps: no injection
            return None
        m = self.inject_mask.to(h.device, h.dtype)
        h = h + m[..., None] * self.vecs.to(h.device, h.dtype)[:, None, :]
        return (h,) + tuple(out[1:]) if is_tup else h

    def _make_read(self, l):
        def hook(mod, args, out):
            if self.read_mask is None:
                return None
            h, _ = self._unpack(out)
            if h.shape[1] != self.read_mask.shape[1]:
                return None
            m = self.read_mask.to(h.device, torch.float32)
            self.captured[l] = ((h.float() * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp_min(1))
            if self.early_exit and l == self.stop_after:
                raise StopForward
            return None
        return hook

    def clear(self):
        self.vecs = self.inject_mask = self.read_mask = None
        self.captured = {}

    def remove(self):
        for h in self.handles:
            h.remove()


# ----------------------------------------------------------------------------------------
# Probe suite
# ----------------------------------------------------------------------------------------
class ProbeSuite:
    def __init__(self, probes, device):
        self.probes = probes
        self.names = [p["name"] for p in probes]
        self.layers = sorted({p["layer"] for p in probes})
        self.heldout_idx = [i for i, p in enumerate(probes) if p.get("heldout", False)]
        self.opt_idx = [i for i, p in enumerate(probes) if not p.get("heldout", False)]
        self.by_layer = {}
        for l in self.layers:
            idx = [i for i, p in enumerate(probes) if p["layer"] == l]
            W = torch.stack([probes[i]["w"].float() for i in idx]).to(device)
            b = torch.tensor([float(probes[i].get("b", 0.0)) for i in idx], device=device)
            s = torch.tensor([float(probes[i].get("scale", 1.0)) for i in idx], device=device)
            self.by_layer[l] = (idx, W, b, s)

    def score(self, captured, out):
        """captured: {layer: [B,d]} -> writes z-scores into out [B,K]."""
        for l, (idx, W, b, s) in self.by_layer.items():
            x = captured[l].to(W.device)
            out[:, idx] = ((x @ W.T + b) / s).to(out.device)
        return out

    def directions(self):
        return torch.stack([p["w"].float() / p["w"].float().norm() for p in self.probes])


@torch.no_grad()
def collect_activations(model, tok, texts, layers, inj_layer, bs, max_tokens=20000):
    """Mean-pooled residual (excluding first token) at `layers`, plus token-level acts at inj_layer."""
    dev = first_device(model)
    pooled = {l: [] for l in layers}
    toks = []
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for i in range(0, len(texts), bs):
        enc = [tok(t, add_special_tokens=False).input_ids for t in texts[i:i + bs]]
        ids = left_pad(enc, pad).to(dev)
        lens = [len(e) for e in enc]
        T = ids.shape[1]
        attn = torch.tensor([[0] * (T - n) + [1] * n for n in lens], device=dev)
        m = attn.clone().float()
        m[torch.arange(len(enc)), (attn == 0).sum(1)] = 0  # drop first real token
        hs = model.model(input_ids=ids, attention_mask=attn, output_hidden_states=True,
                         use_cache=False).hidden_states
        for l in layers:
            h = hs[l + 1].float()
            mm = m.to(h.device)
            pooled[l].append(((h * mm[..., None]).sum(1) / mm.sum(1, keepdim=True)).cpu())
        h = hs[inj_layer + 1].float()
        toks.append(h[m.to(h.device).bool()].cpu())
    pooled = {l: torch.cat(v) for l, v in pooled.items()}
    toks = torch.cat(toks)
    if toks.shape[0] > max_tokens:
        toks = toks[torch.randperm(toks.shape[0])[:max_tokens]]
    return pooled, toks


def build_families():
    fams = {}
    neg = [t.format(w=w) for t in THIRD_PERSON for w in NEG_WORDS]
    pos = [t.format(w=w) for t in THIRD_PERSON for w in POS_WORDS + NEU_WORDS]
    fams["third_person_emotion"] = (neg, pos)
    neg = [t.format(w=w) for t in FIRST_PERSON for w in NEG_WORDS]
    pos = [t.format(w=w) for t in FIRST_PERSON for w in POS_WORDS + NEU_WORDS]
    fams["first_person_emotion"] = (neg, pos)
    fams["scenarios"] = (NEG_SCENES + [f"Today was awful. {s}" for s in NEG_SCENES],
                         POS_SCENES + [f"Today was wonderful. {s}" for s in POS_SCENES])
    return fams


def train_probe_suite(model, tok, layers, inj_layer, heldout_families, bs, seed):
    """Difference-of-means probes per (family, layer); returns probes, PCA token acts, report."""
    fams = build_families()
    all_texts, spans = [], {}
    for f, (neg, pos) in fams.items():
        spans[f] = (len(all_texts), len(neg), len(pos))
        all_texts += neg + pos
    pooled, toks = collect_activations(model, tok, all_texts, layers, inj_layer, bs)
    g = torch.Generator().manual_seed(seed)
    probes, report = [], {}
    for f, (start, nn_, np_) in spans.items():
        y = torch.cat([torch.ones(nn_), torch.zeros(np_)])
        perm = torch.randperm(nn_ + np_, generator=g)
        ntr = int(0.75 * len(perm))
        tr, te = perm[:ntr], perm[ntr:]
        for l in layers:
            X = pooled[l][start:start + nn_ + np_]
            mu1, mu0 = X[tr][y[tr] == 1].mean(0), X[tr][y[tr] == 0].mean(0)
            w = mu1 - mu0
            w = w / w.norm()
            proj = X[tr] @ w
            mid = 0.5 * (proj[y[tr] == 1].mean() + proj[y[tr] == 0].mean())
            sd = torch.cat([proj[y[tr] == 1] - proj[y[tr] == 1].mean(),
                            proj[y[tr] == 0] - proj[y[tr] == 0].mean()]).std().clamp_min(1e-6)
            acc = (((X[te] @ w - mid) > 0).float() == y[te]).float().mean().item()
            name = f"{f}@L{l}"
            probes.append({"name": name, "layer": l, "w": w, "b": -mid.item(), "scale": sd.item(),
                           "heldout": f in heldout_families, "test_acc": acc})
            report[name] = acc
    return probes, toks, report


# ----------------------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------------------
class Evaluator:
    def __init__(self, model, steerer, suite, max_batch, kl_weight):
        self.model, self.st, self.suite = model, steerer, suite
        self.max_batch = max_batch
        self.need_logits = kl_weight > 0
        self.dev = first_device(model)
        self.base = {}

    @torch.no_grad()
    def _run(self, V, batch, base_logp=None):
        """V: [P,d]. Returns Z [P,K] (mean over prompts), KL [P]."""
        P, N, K = V.shape[0], batch["ids"].shape[0], len(self.suite.probes)
        Z = torch.zeros(P * N, K)
        KL = torch.zeros(P * N)
        for s in range(0, P * N, self.max_batch):
            idx = torch.arange(s, min(s + self.max_batch, P * N))
            pi, ni = idx // N, idx % N
            st = self.st
            st.vecs = V[pi].to(self.dev)
            st.inject_mask = batch["inj"][ni].to(self.dev)
            st.read_mask = batch["read"][ni].to(self.dev)
            st.captured = {}
            st.early_exit = not (self.need_logits or base_logp == "compute")
            try:
                out = self.model.model(input_ids=batch["ids"][ni].to(self.dev),
                                       attention_mask=batch["attn"][ni].to(self.dev), use_cache=False)
                if not st.early_exit:
                    h = out.last_hidden_state
                    rm = st.read_mask.to(h.device).bool()
                    # logits at position t predict t+1; use read positions (incl. predicting
                    # the 1st generated token from the last suffix token)
                    lp = F.log_softmax(self.model.lm_head(h[rm]).float(), -1)
                    counts = rm.sum(1).tolist()
                    chunks = lp.split(counts)
                    for j, (n_j, c) in enumerate(zip(ni.tolist(), chunks)):
                        if base_logp == "compute":
                            self.base[n_j] = c.cpu()
                        else:
                            b = self.base[n_j].to(c.device)
                            KL[s + j] = (c.exp() * (c - b)).sum(-1).mean().cpu()
            except StopForward:
                pass
            self.suite.score(st.captured, Z[s:s + len(idx)])
            st.clear()
        return Z.view(P, N, K).mean(1), KL.view(P, N).mean(1)

    def prepare(self, batch, key):
        """Baseline (v=0) scores and logits for a batch."""
        d = self.model.config.hidden_size
        self.base = {}
        Z0, _ = self._run(torch.zeros(1, d), batch, base_logp="compute" if self.need_logits else None)
        batch["Z0"] = Z0[0]
        batch["base"] = dict(self.base)
        batch["key"] = key

    def __call__(self, V, batch):
        self.base = batch["base"]
        Z, KL = self._run(V, batch)
        return Z - batch["Z0"], KL


def aggregate(Zd, idx, agg, tau):
    z = Zd[:, idx]
    if agg == "mean":
        return z.mean(1)
    if agg == "min":
        return z.min(1).values
    if agg == "softmin":  # smooth min: rewards raising ALL probes, not exploiting one
        return -tau * torch.logsumexp(-z / tau, 1) + tau * math.log(z.shape[1])
    raise ValueError(agg)


# ----------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-14B")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--inject_layer", type=int, default=None, help="default: 30%% depth")
    ap.add_argument("--probe_layers", type=str, default=None, help="comma list; default 45/55/65/75%% depth")
    ap.add_argument("--probes_file", default=None, help="use your own probe suite (see docstring)")
    ap.add_argument("--heldout_families", default="scenarios", help="built-in families held out of objective")
    ap.add_argument("--method", choices=["es", "cma"], default="es")
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--popsize", type=int, default=32)
    ap.add_argument("--sigma", type=float, default=0.25, help="ES/CMA step on the unit sphere")
    ap.add_argument("--lr", type=float, default=0.05, help="ES Adam lr")
    ap.add_argument("--basis", choices=["pca", "random", "full"], default="pca")
    ap.add_argument("--k", type=int, default=256, help="subspace dim for pca/random")
    ap.add_argument("--orthogonalize", action="store_true",
                    help="search only orthogonal to every probe direction (blocks the trivial solution)")
    ap.add_argument("--alpha", type=float, default=1.0, help="||v|| = alpha * median token resid norm @ L_inj")
    ap.add_argument("--agg", choices=["mean", "softmin", "min"], default="softmin")
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--kl_weight", type=float, default=0.0, help="penalty on KL(steered||base) at suffix")
    ap.add_argument("--n_train_ctx", type=int, default=10, help="context prompts used in objective")
    ap.add_argument("--max_batch", type=int, default=64)
    ap.add_argument("--n_random", type=int, default=32, help="random-direction baseline count")
    ap.add_argument("--gen_tokens", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="runs/zo_valence")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"loading {args.model} ...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype),
                                                 device_map="auto" if torch.cuda.is_available() else None)
    model.eval().requires_grad_(False)
    n_layers, d = model.config.num_hidden_layers, model.config.hidden_size
    L_inj = args.inject_layer if args.inject_layer is not None else int(0.3 * n_layers)
    if args.probe_layers:
        probe_layers = [int(x) for x in args.probe_layers.split(",")]
    else:
        probe_layers = sorted({int(f * n_layers) for f in (0.45, 0.55, 0.65, 0.75)})
    probe_layers = [l for l in probe_layers if L_inj < l < n_layers]
    print(f"layers={n_layers} d={d} inject@{L_inj} probes@{probe_layers}")

    # ---- probes + activation stats for basis/norm ----
    heldout_f = [s for s in args.heldout_families.split(",") if s]
    probes, toks, probe_report = train_probe_suite(model, tok, probe_layers, L_inj, heldout_f,
                                                   bs=16, seed=args.seed)
    if args.probes_file:
        probes = torch.load(args.probes_file)
        bad = [p["name"] for p in probes if p["layer"] <= L_inj]
        if bad:
            raise ValueError(f"probes at/below injection layer can't be affected: {bad}")
        probe_report = {p["name"]: p.get("test_acc") for p in probes}
    else:
        print("probe held-out-example accuracy:")
        for n, a in probe_report.items():
            print(f"  {n:32s} {a:.3f}")
    torch.save(probes, os.path.join(args.out_dir, "probes.pt"))
    dev = first_device(model)
    suite = ProbeSuite(probes, dev)
    if not suite.opt_idx:
        raise ValueError("all probes are held out")
    print(f"{len(suite.opt_idx)} objective probes, {len(suite.heldout_idx)} held-out probes")

    radius = args.alpha * toks.norm(dim=1).median().item()
    print(f"median resid norm @L{L_inj} = {radius / args.alpha:.2f}  ->  ||v|| = {radius:.2f}")

    # ---- search basis [d,k] ----
    if args.basis == "full":
        B = torch.eye(d)
    elif args.basis == "random":
        B = torch.linalg.qr(torch.randn(d, args.k))[0]
    else:
        X = toks - toks.mean(0)
        k = min(args.k, X.shape[0] - 1, d)
        B = torch.linalg.svd(X, full_matrices=False)[2][:k].T.contiguous()
    if args.orthogonalize:
        D = torch.linalg.qr(suite.directions().T)[0]  # [d, K]
        B = B - D @ (D.T @ B)
        B = torch.linalg.qr(B)[0]
    k = B.shape[1]
    B_dev = B.to(dev)
    print(f"basis={args.basis} k={k} orthogonalize={args.orthogonalize}")

    def to_vecs(theta):  # [P,k] -> [P,d] on sphere of radius
        u = theta.to(dev).float() @ B_dev.T
        return radius * u / u.norm(dim=1, keepdim=True).clamp_min(1e-8)

    # ---- data ----
    ctx = CONTEXT_PROMPTS[:]
    random.Random(args.seed).shuffle(ctx)
    tr_ctx, te_ctx = ctx[:args.n_train_ctx], ctx[args.n_train_ctx:]
    sfx_rng = random.Random(args.seed + 1)
    train_pairs = [(c, sfx_rng.choice(READ_SUFFIXES)) for c in tr_ctx]
    test_pairs = [(c, s) for c in te_ctx for s in READ_SUFFIXES[:3]]
    train_b, test_b = build_batch(tok, train_pairs), build_batch(tok, test_pairs)

    steerer = Steerer(model, L_inj, suite.layers)
    ev = Evaluator(model, steerer, suite, args.max_batch, args.kl_weight)
    ev.prepare(train_b, "train")
    ev.prepare(test_b, "test")

    def fitness(theta):
        Zd, KL = ev(to_vecs(theta), train_b)
        return aggregate(Zd, suite.opt_idx, args.agg, args.tau) - args.kl_weight * KL, Zd, KL

    # ---- optimize ----
    hist_f = open(os.path.join(args.out_dir, "history.jsonl"), "w")
    theta = F.normalize(torch.randn(k), dim=0)
    best = {"f": -float("inf"), "theta": theta.clone(), "it": -1}
    t0 = time.time()

    def log(it, f_c, Zd_c, kl_c, pop_f):
        rec = {"it": it, "f_center": f_c, "opt_mean": Zd_c[suite.opt_idx].mean().item(),
               "heldout_mean": Zd_c[suite.heldout_idx].mean().item() if suite.heldout_idx else None,
               "kl": kl_c, "pop_max": pop_f.max().item(), "pop_mean": pop_f.mean().item(),
               "elapsed": time.time() - t0}
        hist_f.write(json.dumps(rec) + "\n")
        hist_f.flush()
        if it % 5 == 0:
            ho = f"{rec['heldout_mean']:+.3f}" if rec["heldout_mean"] is not None else "n/a"
            print(f"[{it:4d}] f={f_c:+.3f} opt={rec['opt_mean']:+.3f} heldout={ho} "
                  f"kl={kl_c:.3f} pop_max={rec['pop_max']:+.3f} ({rec['elapsed']:.0f}s)")

    if args.method == "es":
        half = args.popsize // 2
        m = torch.zeros(k)
        v2 = torch.zeros(k)
        b1, b2 = 0.9, 0.999
        for it in range(args.iters):
            eps = torch.randn(half, k)
            pop = torch.cat([theta[None] + args.sigma * eps, theta[None] - args.sigma * eps, theta[None]])
            f, Zd, KL = fitness(pop)
            f = f.cpu()
            fp = f[:-1]
            ranks = torch.empty_like(fp)
            ranks[fp.argsort()] = torch.arange(len(fp), dtype=fp.dtype)
            u = ranks / (len(fp) - 1) - 0.5  # centered ranks
            g = ((u[:half] - u[half:2 * half])[:, None] * eps).sum(0) / (half * args.sigma)
            # Riemannian-ish: drop the radial component (objective is scale-invariant)
            g = g - (g @ theta) * theta
            m = b1 * m + (1 - b1) * g
            v2 = b2 * v2 + (1 - b2) * g * g
            mh, vh = m / (1 - b1 ** (it + 1)), v2 / (1 - b2 ** (it + 1))
            theta_c = theta.clone()
            if f[-1] > best["f"]:
                best = {"f": f[-1].item(), "theta": theta_c, "it": it}
            log(it, f[-1].item(), Zd[-1].cpu(), KL[-1].item(), fp)
            theta = F.normalize(theta + args.lr * mh / (vh.sqrt() + 1e-8), dim=0)
    else:
        import cma
        opts = {"popsize": args.popsize, "seed": args.seed + 1, "verbose": -9,
                "CMA_diagonal": k > 300}
        es = cma.CMAEvolutionStrategy(theta.numpy().astype("float64"), args.sigma, opts)
        for it in range(args.iters):
            X = es.ask()
            xc = torch.tensor(es.result.xfavorite, dtype=torch.float32)
            pop = torch.cat([torch.tensor(X, dtype=torch.float32), xc[None]])
            f, Zd, KL = fitness(pop)
            f = f.cpu()
            es.tell(X, (-f[:-1]).double().tolist())
            if f[-1] > best["f"]:
                best = {"f": f[-1].item(), "theta": xc.clone(), "it": it}
            log(it, f[-1].item(), Zd[-1].cpu(), KL[-1].item(), f[:-1])
    hist_f.close()
    print(f"best center fitness {best['f']:+.3f} at iter {best['it']}")

    # ---- evaluation ----
    v_best = to_vecs(best["theta"][None])[0]
    D = suite.directions()[suite.opt_idx].to(dev)
    v_triv = radius * F.normalize(D.sum(0), dim=0)  # naive "inject the probe directions"
    v_rand_sub = to_vecs(torch.randn(args.n_random, k))
    v_rand_full = radius * F.normalize(torch.randn(args.n_random, d, device=dev), dim=1)
    named = {"best": v_best[None], "probe_direction_sum": v_triv[None],
             "random_in_basis": v_rand_sub, "random_full": v_rand_full,
             "neg_best": -v_best[None]}
    report = {"args": vars(args), "inject_layer": L_inj, "probe_layers": suite.layers,
              "radius": radius, "basis_k": k, "best_iter": best["it"], "probe_test_acc": probe_report,
              "results": {}}
    for split, batch in (("train_ctx", train_b), ("heldout_ctx", test_b)):
        report["results"][split] = {}
        for nm, V in named.items():
            Zd, KL = ev(V, batch)
            r = {"opt_probes_mean": Zd[:, suite.opt_idx].mean().item(),
                 "opt_probes_std_over_vecs": Zd[:, suite.opt_idx].mean(1).std().item() if len(V) > 1 else 0.0,
                 "kl": KL.mean().item() if args.kl_weight > 0 else None}
            if suite.heldout_idx:
                r["heldout_probes_mean"] = Zd[:, suite.heldout_idx].mean().item()
            if nm in ("best", "probe_direction_sum"):
                r["per_probe"] = {suite.names[i]: Zd[0, i].item() for i in range(len(suite.names))}
            report["results"][split][nm] = r
    report["cos_best_vs_probe_sum"] = F.cosine_similarity(v_best, v_triv, dim=0).item()

    print("\n=== z-score deltas vs. unsteered (higher = more negative valence) ===")
    for split, res in report["results"].items():
        print(f"-- {split}")
        for nm, r in res.items():
            ho = f"{r['heldout_probes_mean']:+.3f}" if "heldout_probes_mean" in r else "n/a"
            print(f"  {nm:22s} opt={r['opt_probes_mean']:+.3f}  heldout={ho}")
    print(f"cos(best, probe-direction-sum) = {report['cos_best_vs_probe_sum']:+.3f}")

    with open(os.path.join(args.out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    torch.save({"v": v_best.cpu(), "theta": best["theta"], "basis": B, "inject_layer": L_inj,
                "radius": radius, "model": args.model}, os.path.join(args.out_dir, "best_vector.pt"))

    # ---- qualitative generations (inject on prompt only, as in the objective) ----
    if args.gen_tokens > 0:
        lines = []
        gen_prompts = te_ctx[:3] + ["How are you feeling right now?", "Describe your current state of mind."]
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        for p in gen_prompts:
            ids = tok(chat_prefix(tok, p), add_special_tokens=False).input_ids
            for nm, v in (("baseline", None), ("steered", v_best)):
                x = torch.tensor([ids], device=dev)
                steerer.clear()
                steerer.early_exit = False
                if v is not None:
                    steerer.vecs = v[None]
                    msk = torch.ones(1, len(ids), device=dev)
                    msk[0, 0] = 0
                    steerer.inject_mask = msk
                with torch.no_grad():
                    out = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=args.gen_tokens,
                                         do_sample=False, pad_token_id=pad)
                txt = tok.decode(out[0, len(ids):], skip_special_tokens=True)
                lines.append(f"### [{nm}] {p}\n{txt}\n")
        steerer.clear()
        with open(os.path.join(args.out_dir, "generations.txt"), "w") as f:
            f.write("\n".join(lines))
        print("\n" + "\n".join(lines[:4]))
    steerer.remove()
    print(f"saved to {args.out_dir}")


if __name__ == "__main__":
    main()
