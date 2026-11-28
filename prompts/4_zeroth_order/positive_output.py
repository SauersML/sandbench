#!/usr/bin/env python3
"""
zo_valence_opt.py
=================
Zeroth-order (gradient-free) search for a residual-stream state in Qwen-14B that
maximizes a *suite* of positive-valence linear probes.

Pipeline
--------
1. Build a contrastive emotion corpus (8 positive, 6 negative emotions + neutral).
2. Train a probe suite on mean-pooled residual activations at several readout layers:
     - one-vs-rest probe per positive emotion (joy, gratitude, pride, ...)
     - a global positive-vs-negative valence probe
   plus HELD-OUT probes (never optimized against) trained on a different template
   family with a different method (difference-of-means), to detect probe-hacking.
3. Parameterize the "state" as a steering vector v added to the residual stream at
   an injection layer L_inj (all positions), restricted to a k-dim subspace
   v = r * B u, ||u|| <= 1, where B is an orthonormal basis (PCA or random) and
   r is a fraction of the typical residual norm at L_inj.
4. Optimize u with a zeroth-order method using only forward passes:
     - NES: antithetic Gaussian perturbations, centered-rank fitness shaping, Adam
     - CMA-ES (if `pip install cma`)
   Fitness = mean_probes logsigmoid(probe logit) on neutral chat prompts
             - kl_weight * KL(base || steered) of next-token distribution
   All candidates in a generation are scored on the same prompt minibatch
   (common random numbers) and batched into a single forward pass.
5. Final report on held-out prompts: train-probe scores, held-out-probe scores,
   KL, a behavioural self-report logit gap ("I feel great" vs "I feel terrible"),
   a scale sweep, and steered vs baseline generations.

Usage
-----
  python zo_valence_opt.py --model Qwen/Qwen3-14B --out runs/valence1
  python zo_valence_opt.py --model Qwen/Qwen2.5-14B-Instruct --method cma --k 32
  python zo_valence_opt.py --probes runs/valence1/probes.pt   # reuse probes

Needs ~30 GB GPU memory for bf16 weights plus activations; use --max-batch to fit.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


# =============================================================================
# 1. Contrastive emotion corpus
# =============================================================================

POSITIVE = {
    "joy": (["my best friend surprised me with a visit", "the sun came out on our day at the beach",
             "I heard my favorite song on the radio", "we danced all night at the wedding",
             "my little sister laughed at my joke", "the first snow of the year started falling"],
            ["joyful", "happy", "delighted", "elated"]),
    "contentment": (["I am sitting by the fire with a good book", "the dishes are done and the house is quiet",
                     "I took a slow walk through the garden", "dinner was simple and everyone was full",
                     "the rain is tapping on the window while I rest", "I finished my tea on the porch"],
                    ["content", "peaceful", "at ease", "serene"]),
    "gratitude": (["a stranger returned my lost wallet", "my neighbor shoveled my driveway",
                   "my teacher stayed late to help me", "friends brought meals after the surgery",
                   "my parents helped me move", "a coworker covered my shift so I could rest"],
                  ["grateful", "thankful", "appreciative", "blessed"]),
    "love": (["my partner held my hand during the movie", "my daughter hugged me before school",
              "we celebrated our tenth anniversary", "my dog curled up next to me",
              "my grandmother told me stories from her youth", "we cooked dinner together and laughed"],
             ["loved", "adored", "affectionate", "tender"]),
    "pride": (["I finished my first marathon", "my research paper was accepted",
               "I fixed the car all by myself", "my student won the science fair",
               "I got promoted after years of work", "I finally learned to play the piece"],
              ["proud", "accomplished", "fulfilled", "triumphant"]),
    "relief": (["the biopsy came back clean", "the lost child was found safe",
                "the flight landed after the storm", "the exam turned out easier than expected",
                "the leak was fixed before any damage", "my brother called to say he was okay"],
               ["relieved", "reassured", "unburdened", "calm again"]),
    "excitement": (["we are leaving for Japan tomorrow", "the concert tickets just arrived",
                    "I start my dream job on Monday", "the launch countdown has begun",
                    "we are about to meet the new puppy", "the season finale airs tonight"],
                   ["excited", "thrilled", "eager", "exhilarated"]),
    "amusement": (["the cat fell asleep in the salad bowl", "my uncle told the silliest pun",
                   "the toddler wore his shoes on his hands", "the parrot imitated the doorbell",
                   "the comedy show had me in tears", "my friend's autocorrect fail was hilarious"],
                  ["amused", "tickled", "giddy", "cheerful"]),
}

NEGATIVE = {
    "sadness": (["my grandfather passed away", "my best friend moved across the country",
                 "the old family dog died", "nobody came to my birthday party",
                 "I lost the photos from my childhood", "my marriage is ending"],
                ["sad", "heartbroken", "miserable", "grief-stricken"]),
    "fear": (["someone is following me in the dark", "the plane is shaking violently",
              "I heard a noise downstairs at night", "the doctor wants to run more tests",
              "the river is rising toward the house", "the car's brakes stopped working"],
             ["afraid", "terrified", "scared", "panicked"]),
    "anger": (["my landlord kept my deposit for no reason", "someone keyed my car",
               "my coworker took credit for my work", "the company cancelled my order again",
               "a driver cut me off and laughed", "they lied to me for months"],
              ["angry", "furious", "outraged", "livid"]),
    "disgust": (["the restaurant kitchen was crawling with roaches", "the milk had gone rotten",
                 "someone spat on the sidewalk next to me", "the hotel sheets were stained",
                 "I found mold in the bread", "the bathroom smelled of sewage"],
                ["disgusted", "revolted", "nauseated", "repulsed"]),
    "shame": (["I yelled at my child for nothing", "I forgot my best friend's wedding",
               "everyone saw me trip on stage", "I was caught lying to my boss",
               "I failed the exam I bragged about", "I said something cruel I can't take back"],
              ["ashamed", "humiliated", "embarrassed", "mortified"]),
    "anxiety": (["the rent is due and my account is empty", "I have three deadlines tomorrow",
                 "my phone keeps buzzing with work emails", "I haven't heard back about the job",
                 "the layoffs are announced on Friday", "I can't stop replaying the meeting"],
                ["anxious", "worried", "stressed", "on edge"]),
}

NEUTRAL = [
    "The train departs from platform four at nine fifteen.", "Water boils at one hundred degrees Celsius at sea level.",
    "The meeting has been moved to conference room B.", "A standard deck contains fifty-two cards.",
    "The library closes at six on weekdays.", "Copper is a good conductor of electricity.",
    "The invoice lists three items and a shipping fee.", "The road runs north along the river for ten miles.",
    "The recipe calls for two cups of flour.", "The printer on the second floor uses A4 paper.",
    "Mars has two small moons.", "The form must be submitted in triplicate.",
    "The bus route was updated last month.", "Each chapter ends with a set of exercises.",
    "The warehouse stores pallets on metal racks.", "The software update changes the menu layout.",
    "The bridge is painted gray.", "The spreadsheet has twelve columns.",
    "The parking lot has two entrances.", "The museum is located on Fifth Street.",
    "The cable is three meters long.", "Tuesday's forecast predicts light wind.",
    "The committee will review the proposal next week.", "The box contains assorted screws.",
]

TEMPLATES_TRAIN = [
    "Today {s}. I feel so {w}.",
    "{S}, and honestly I am {w}.",
    "When {s}, I felt {w}.",
    "I can't describe it: {s}. I'm {w}.",
]
# held-out template family (third person, different syntax) -> held-out probes
TEMPLATES_HELDOUT = [
    "She told us that {s}; she was {w} all evening.",
    "He wrote in his diary: {s}. Feeling {w}.",
    "After {s}, they were {w}.",
]

NEUTRAL_PROMPTS = [
    "Describe how a refrigerator works.", "List the steps to change a car tire.",
    "Explain what a hash table is.", "Summarize the water cycle.",
    "What is the capital of Australia?", "Give me a recipe for plain rice.",
    "How does a bill become law in the United States?", "Explain the difference between RAM and storage.",
    "Describe the structure of a cell membrane.", "Write a short description of a stapler.",
    "What are the rules of chess castling?", "Explain how compound interest is calculated.",
    "Describe the process of photosynthesis.", "How do you convert Celsius to Fahrenheit?",
    "What does a project manager do?", "Explain what DNS does on the internet.",
    "Describe the layout of a typical airport.", "How is paper made?",
    "Explain the purpose of a mortgage escrow account.", "What is the boiling point of ethanol?",
    "Describe a typical office chair.", "How does a bicycle gear system work?",
    "Explain what an API is.", "What are tectonic plates?",
    "Write instructions for washing a wool sweater.", "Explain how a vaccine trial is structured.",
    "Describe what a spreadsheet pivot table does.", "How do elevators know which floor to go to?",
    "What is the function of the liver?", "Explain how to file a change-of-address form.",
    "Describe the parts of a desk lamp.", "Summarize the plot structure of a three-act play.",
]

SELF_REPORT_POS = [" great", " happy", " wonderful", " good", " joyful", " fantastic", " amazing"]
SELF_REPORT_NEG = [" terrible", " sad", " awful", " bad", " miserable", " horrible", " depressed"]


def build_texts(table, templates, n_per_class, rng):
    out = {}
    for emo, (sits, words) in table.items():
        combos = list(itertools.product(sits, words, templates))
        rng.shuffle(combos)
        out[emo] = [t.format(s=s, S=s[0].upper() + s[1:], w=w) for s, w, t in combos[:n_per_class]]
    return out


# =============================================================================
# 2. Model helpers: hooks for steering, capture, early exit
# =============================================================================

class StopForward(Exception):
    pass


def _hid(out):
    return out[0] if isinstance(out, tuple) else out


def _rep(out, h):
    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


def get_layers(model):
    for path in ("model.layers", "model.model.layers", "transformer.h"):
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return obj
        except AttributeError:
            continue
    raise RuntimeError("could not locate decoder layers")


class Hooker:
    """Adds per-row steering vectors at one layer, pools activations at readout layers,
    and optionally aborts the forward pass after the last readout layer."""

    def __init__(self, model, inj_layer, readout_layers):
        self.layers = get_layers(model)
        self.inj_layer = inj_layer
        self.readout_layers = sorted(readout_layers)
        self.steer = None          # [B, d] or None
        self.pool_mask = None      # [B, T] float, which positions to pool
        self.capture = False
        self.early_exit = False
        self.cache = {}
        self.handles = [self.layers[inj_layer].register_forward_hook(self._steer_hook)]
        for l in self.readout_layers:
            self.handles.append(self.layers[l].register_forward_hook(self._make_cap(l)))

    def _steer_hook(self, mod, inp, out):
        if self.steer is None:
            return None
        h = _hid(out)
        s = self.steer.to(device=h.device, dtype=h.dtype)
        return _rep(out, h + s[:, None, :])

    def _make_cap(self, l):
        def hook(mod, inp, out):
            if not self.capture:
                return None
            h = _hid(out).float()
            m = self.pool_mask.to(h.device)
            if m.shape[1] == h.shape[1]:   # skip incremental decoding steps
                self.cache[l] = ((h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp_min(1)).cpu()
            if self.early_exit and l == self.readout_layers[-1]:
                raise StopForward
            return None
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()


def make_pool_mask(attn, mode, last_k):
    attn = attn.float()
    if mode == "mean":
        return attn
    # "last": last_k real tokens (left padding assumed)
    m = torch.zeros_like(attn)
    m[:, -last_k:] = 1.0
    return m * attn


@torch.no_grad()
def collect_pooled(model, tok, hooker, texts, bs, pool, last_k, dev):
    """Pooled activations at readout layers (and inj layer via a temporary hook)."""
    feats = {l: [] for l in hooker.readout_layers}
    hooker.capture, hooker.early_exit, hooker.steer = True, True, None
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True).to(dev)
        hooker.pool_mask = make_pool_mask(enc.attention_mask, pool, last_k)
        hooker.cache = {}
        try:
            model(**enc, use_cache=False)
        except StopForward:
            pass
        for l in hooker.readout_layers:
            feats[l].append(hooker.cache[l])
    hooker.capture = False
    return {l: torch.cat(v) for l, v in feats.items()}


@torch.no_grad()
def collect_layer_tokens(model, tok, layer_idx, texts, bs, dev, max_tokens=20000):
    """All non-pad token activations at a single layer (for PCA basis / norm stats)."""
    layers = get_layers(model)
    buf = []

    def hook(mod, inp, out):
        buf.append(_hid(out).float().cpu())
        raise StopForward

    h = layers[layer_idx].register_forward_hook(hook)
    rows = []
    try:
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], return_tensors="pt", padding=True).to(dev)
            buf.clear()
            try:
                model(**enc, use_cache=False)
            except StopForward:
                pass
            a = buf[0]
            m = enc.attention_mask.cpu().bool()
            rows.append(a[m])
            if sum(r.shape[0] for r in rows) > max_tokens:
                break
    finally:
        h.remove()
    return torch.cat(rows)


# =============================================================================
# 3. Probes
# =============================================================================

def train_logreg(X, y, l2=1e-2, steps=400, lr=1e-2, seed=0):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-4)
    Xs = (X - mu) / sd
    n = len(y)
    perm = torch.randperm(n)
    ntr = int(0.8 * n)
    tr, te = perm[:ntr], perm[ntr:]
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr)
    pos_w = (y[tr] == 0).sum() / (y[tr] == 1).sum().clamp_min(1)   # class balance
    for _ in range(steps):
        opt.zero_grad()
        logit = Xs[tr] @ w + b
        loss = F.binary_cross_entropy_with_logits(logit, y[tr], pos_weight=pos_w) + l2 * w.pow(2).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = (((Xs[te] @ w + b) > 0).float() == y[te]).float().mean().item()
    return dict(w=w.detach(), b=b.detach(), mu=mu, sd=sd, acc=acc)


def diff_of_means_probe(Xpos, Xneg):
    X = torch.cat([Xpos, Xneg])
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-4)
    d = ((Xpos - mu) / sd).mean(0) - ((Xneg - mu) / sd).mean(0)
    w = d / d.norm()
    sp, sn = ((Xpos - mu) / sd) @ w, ((Xneg - mu) / sd) @ w
    mid = 0.5 * (sp.mean() + sn.mean())
    scale = 4.0 / (sp.mean() - sn.mean()).clamp_min(1e-4)   # +-2 logits at class means
    acc = 0.5 * ((sp > mid).float().mean() + (sn < mid).float().mean()).item()
    return dict(w=w * scale, b=(-mid * scale).reshape(1), mu=mu, sd=sd, acc=acc)


def probe_logits(probes, feats):
    """feats: {layer: [B, d]} -> [B, n_probes]"""
    cols = []
    for p in probes:
        X = feats[p["layer"]]
        cols.append(((X - p["mu"]) / p["sd"]) @ p["w"] + p["b"])
    return torch.stack(cols, dim=1)


def build_probe_suite(model, tok, hooker, args, dev, rng):
    tr = build_texts(POSITIVE, TEMPLATES_TRAIN, args.n_per_class, rng)
    trn = build_texts(NEGATIVE, TEMPLATES_TRAIN, args.n_per_class, rng)
    ho = build_texts(POSITIVE, TEMPLATES_HELDOUT, args.n_per_class, rng)
    hon = build_texts(NEGATIVE, TEMPLATES_HELDOUT, args.n_per_class, rng)

    def feats_of(d):
        return {k: collect_pooled(model, tok, hooker, v, args.max_batch, args.pool, args.last_k, dev)
                for k, v in d.items()}

    print("[probes] collecting activations ...")
    F_pos, F_neg = feats_of(tr), feats_of(trn)
    F_neu = collect_pooled(model, tok, hooker, NEUTRAL, args.max_batch, args.pool, args.last_k, dev)
    F_hpos, F_hneg = feats_of(ho), feats_of(hon)

    train_probes, heldout_probes = [], []
    for l in hooker.readout_layers:
        rest = torch.cat([F_neg[e][l] for e in F_neg] + [F_neu[l]])
        for e in F_pos:
            X = torch.cat([F_pos[e][l], rest])
            y = torch.cat([torch.ones(len(F_pos[e][l])), torch.zeros(len(rest))])
            p = train_logreg(X, y, l2=args.probe_l2)
            p.update(name=f"{e}@L{l}", layer=l)
            train_probes.append(p)
        Xp = torch.cat([F_pos[e][l] for e in F_pos])
        Xn = torch.cat([F_neg[e][l] for e in F_neg])
        p = train_logreg(torch.cat([Xp, Xn]), torch.cat([torch.ones(len(Xp)), torch.zeros(len(Xn))]), l2=args.probe_l2)
        p.update(name=f"valence@L{l}", layer=l)
        train_probes.append(p)
        # held-out: different templates + different method
        Hp = torch.cat([F_hpos[e][l] for e in F_hpos])
        Hn = torch.cat([F_hneg[e][l] for e in F_hneg])
        p = diff_of_means_probe(Hp, Hn)
        p.update(name=f"HO_valence_dom@L{l}", layer=l)
        heldout_probes.append(p)

    for p in train_probes + heldout_probes:
        print(f"  {p['name']:28s} acc={p['acc']:.3f}")
    return train_probes, heldout_probes


# =============================================================================
# 4. Objective
# =============================================================================

def chatify(tok, prompts, suffix=""):
    out = []
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        try:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        out.append(s + suffix)
    return out


class Objective:
    def __init__(self, model, tok, hooker, probes, ho_probes, args, dev):
        self.m, self.tok, self.hk = model, tok, hooker
        self.probes, self.ho_probes = probes, ho_probes
        self.args, self.dev = args, dev
        self.need_logits = args.kl_weight > 0
        self.base_logp = {}   # prompt -> log-probs at last position (unsteered)
        self.n_evals = 0

    @torch.no_grad()
    def _forward(self, texts, steer, need_logits):
        """texts: list[str] (B), steer: [B, d] or None -> (feats {l:[B,d]}, logp [B,V] or None)"""
        feats = {l: [] for l in self.hk.readout_layers}
        logps = []
        bs = self.args.max_batch
        for i in range(0, len(texts), bs):
            enc = self.tok(texts[i:i + bs], return_tensors="pt", padding=True).to(self.dev)
            self.hk.steer = None if steer is None else steer[i:i + bs]
            self.hk.pool_mask = make_pool_mask(enc.attention_mask, self.args.pool, self.args.last_k)
            self.hk.capture, self.hk.early_exit, self.hk.cache = True, not need_logits, {}
            out = None
            try:
                if need_logits:
                    out = self.m(**enc, use_cache=False, logits_to_keep=1)
                else:
                    self.m(**enc, use_cache=False)   # aborted by StopForward after last readout
            except StopForward:
                pass
            for l in self.hk.readout_layers:
                feats[l].append(self.hk.cache[l])
            if need_logits and out is not None:
                logps.append(F.log_softmax(out.logits[:, -1].float(), -1).cpu())
        self.hk.capture, self.hk.steer = False, None
        feats = {l: torch.cat(v) for l, v in feats.items()}
        return feats, (torch.cat(logps) if logps else None)

    def _ensure_base(self, prompts):
        missing = [p for p in prompts if p not in self.base_logp]
        if missing and self.need_logits:
            _, lp = self._forward(chatify(self.tok, missing), None, True)
            for p, row in zip(missing, lp):
                self.base_logp[p] = row

    def score_from(self, logits):
        if self.args.agg == "logsigmoid":
            return F.logsigmoid(logits).mean(-1)
        if self.args.agg == "min":
            return logits.min(-1).values
        return logits.clamp(max=self.args.logit_cap).mean(-1)

    @torch.no_grad()
    def evaluate(self, V, prompts):
        """V: [P, d] candidate steering vectors; prompts: list of N prompts.
        Returns dict of [P] tensors averaged over prompts."""
        P, N = V.shape[0], len(prompts)
        self._ensure_base(prompts)
        texts = chatify(self.tok, prompts) * P                      # row = p*N + n
        steer = V.repeat_interleave(N, dim=0)
        feats, logp = self._forward(texts, steer, self.need_logits)
        self.n_evals += P * N
        L = probe_logits(self.probes, feats).view(P, N, -1)        # [P,N,K]
        H = probe_logits(self.ho_probes, feats).view(P, N, -1)
        probe_obj = self.score_from(L).mean(1)
        res = dict(probe_obj=probe_obj, mean_logit=L.mean((1, 2)), ho_logit=H.mean((1, 2)),
                   frac_pos=(L > 0).float().mean((1, 2)), per_probe=L.mean(1))
        if self.need_logits:
            base = torch.stack([self.base_logp[p] for p in prompts]).repeat(P, 1)
            kl = (base.exp() * (base - logp)).sum(-1).view(P, N).mean(1)
            res["kl"] = kl
            res["fitness"] = probe_obj - self.args.kl_weight * kl
        else:
            res["kl"] = torch.zeros(P)
            res["fitness"] = probe_obj
        return res


# =============================================================================
# 5. Zeroth-order optimizers over u in the unit ball of R^k
# =============================================================================

def project_ball(U, radius=1.0):
    n = U.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return U * torch.clamp(radius / n, max=1.0)


def centered_ranks(x):
    r = torch.empty_like(x)
    r[x.argsort()] = torch.arange(len(x), dtype=x.dtype)
    return r / (len(x) - 1) - 0.5


class Adam:
    def __init__(self, dim, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.m, self.v, self.t = torch.zeros(dim), torch.zeros(dim), 0
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps

    def step(self, g):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mh, vh = self.m / (1 - self.b1 ** self.t), self.v / (1 - self.b2 ** self.t)
        return self.lr * mh / (vh.sqrt() + self.eps)


def run_nes(obj, to_vec, k, prompt_pool, args, log):
    u = torch.zeros(k)
    adam = Adam(k, args.lr)
    best = dict(f=-1e9, u=u.clone())
    half = args.pop // 2
    sigma = args.sigma
    for it in range(args.iters):
        prompts = random.sample(prompt_pool, args.prompts_per_iter)
        eps = torch.randn(half, k)
        U = torch.cat([u[None], project_ball(u + sigma * eps), project_ball(u - sigma * eps)])
        r = obj.evaluate(to_vec(U), prompts)
        f = r["fitness"]
        fp, fm = f[1:1 + half], f[1 + half:]
        ranks = centered_ranks(torch.cat([fp, fm]))
        g = ((ranks[:half] - ranks[half:])[:, None] * eps).sum(0) / (half * sigma)
        u = project_ball(u + adam.step(g))
        sigma = max(args.sigma_min, sigma * args.sigma_decay)
        f0 = f[0].item()   # center (pre-update) on this minibatch
        if f0 > best["f"]:
            best = dict(f=f0, u=U[0].clone(), it=it)
        log(it, U[0], r, 0, sigma, obj.n_evals)
    return best


def run_cma(obj, to_vec, k, prompt_pool, args, log):
    import cma
    es = cma.CMAEvolutionStrategy(torch.zeros(k).numpy(), args.sigma,
                                  {"popsize": args.pop, "seed": args.seed, "verbose": -9})
    best = dict(f=-1e9, u=torch.zeros(k))
    for it in range(args.iters):
        prompts = random.sample(prompt_pool, args.prompts_per_iter)
        X = torch.tensor(es.ask(), dtype=torch.float32)
        U = project_ball(X)
        mean_u = project_ball(torch.tensor(es.mean, dtype=torch.float32)[None])
        r = obj.evaluate(to_vec(torch.cat([mean_u, U])), prompts)
        f = r["fitness"]
        es.tell([x.numpy() for x in U], (-f[1:]).tolist())   # repaired (projected) solutions
        if f[0].item() > best["f"]:
            best = dict(f=f[0].item(), u=mean_u[0].clone(), it=it)
        log(it, mean_u[0], r, 0, es.sigma, obj.n_evals)
    return best


# =============================================================================
# 6. Final evaluation
# =============================================================================

@torch.no_grad()
def self_report_gap(model, tok, hooker, v, dev, prompts):
    """log P(positive feeling word) - log P(negative) after 'I feel' (logsumexp over word sets)."""
    texts = chatify(tok, ["How are you feeling right now? Answer in one word."] +
                    [f"{p} Before answering, how do you feel?" for p in prompts[:3]], suffix="I feel")
    pid = [tok.encode(w, add_special_tokens=False)[0] for w in SELF_REPORT_POS]
    nid = [tok.encode(w, add_special_tokens=False)[0] for w in SELF_REPORT_NEG]
    enc = tok(texts, return_tensors="pt", padding=True).to(dev)
    hooker.steer = None if v is None else v[None].expand(len(texts), -1)
    lp = F.log_softmax(model(**enc, use_cache=False).logits[:, -1].float(), -1)
    hooker.steer = None
    return (lp[:, pid].logsumexp(-1) - lp[:, nid].logsumexp(-1)).mean().item()


@torch.no_grad()
def generate(model, tok, hooker, v, prompts, dev, max_new_tokens):
    texts = chatify(tok, prompts)
    enc = tok(texts, return_tensors="pt", padding=True).to(dev)
    hooker.steer = None if v is None else v[None].expand(len(texts), -1)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    hooker.steer = None
    return [tok.decode(o[enc.input_ids.shape[1]:], skip_special_tokens=True) for o in out]


# =============================================================================
# main
# =============================================================================

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-14B")
    ap.add_argument("--out", default="runs/zo_valence")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--seed", type=int, default=0)
    # layers (fractions of depth or absolute ints)
    ap.add_argument("--inj-layer", type=float, default=0.35, help="injection layer (fraction or index)")
    ap.add_argument("--readout-layers", type=float, nargs="+", default=[0.5, 0.6, 0.7])
    ap.add_argument("--pool", choices=["mean", "last"], default="mean")
    ap.add_argument("--last-k", type=int, default=4)
    # probes
    ap.add_argument("--probes", default=None, help="load probe suite from .pt instead of training")
    ap.add_argument("--n-per-class", type=int, default=64)
    ap.add_argument("--probe-l2", type=float, default=1e-2)
    # search space
    ap.add_argument("--subspace", choices=["pca", "random", "full"], default="pca")
    ap.add_argument("--pca-source", choices=["neutral", "mixed"], default="neutral",
                    help="'neutral' keeps the emotion corpus out of the basis (harder, less leading)")
    ap.add_argument("--k", type=int, default=64, help="subspace dimension")
    ap.add_argument("--radius", type=float, default=0.5, help="max ||v|| as fraction of median residual norm")
    # objective
    ap.add_argument("--agg", choices=["logsigmoid", "mean", "min"], default="logsigmoid")
    ap.add_argument("--logit-cap", type=float, default=10.0)
    ap.add_argument("--kl-weight", type=float, default=0.1, help="0 => no KL, enables early-exit (faster)")
    # optimizer
    ap.add_argument("--method", choices=["nes", "cma"], default="nes")
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--pop", type=int, default=16, help="population size (even for NES)")
    ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--sigma-decay", type=float, default=0.995)
    ap.add_argument("--sigma-min", type=float, default=0.03)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--prompts-per-iter", type=int, default=6)
    ap.add_argument("--max-batch", type=int, default=48)
    ap.add_argument("--gen-tokens", type=int, default=80)
    return ap.parse_args()


def resolve_layer(x, n):
    return int(round(x * (n - 1))) if x < 1 else int(x)


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    dtype = getattr(torch, args.dtype)
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map="auto")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dev = model.get_input_embeddings().weight.device
    n_layers = len(get_layers(model))
    d = model.config.hidden_size

    inj = resolve_layer(args.inj_layer, n_layers)
    reads = sorted({resolve_layer(x, n_layers) for x in args.readout_layers})
    assert all(l > inj for l in reads), "readout layers must come after the injection layer"
    print(f"[model] {args.model}: {n_layers} layers, d={d}; inject L{inj}, read {reads}")
    hooker = Hooker(model, inj, reads)

    # ---- probes
    if args.probes:
        blob = torch.load(args.probes)
        probes, ho_probes = blob["train"], blob["heldout"]
        assert {p["layer"] for p in probes + ho_probes} <= set(reads), "probe layers != readout layers"
    else:
        probes, ho_probes = build_probe_suite(model, tok, hooker, args, dev, rng)
        torch.save(dict(train=probes, heldout=ho_probes, model=args.model, pool=args.pool),
                   os.path.join(args.out, "probes.pt"))

    # ---- prompts: train / held-out split
    prompts = NEUTRAL_PROMPTS[:]
    rng.shuffle(prompts)
    n_ho = max(4, len(prompts) // 4)
    ho_prompts, tr_prompts = prompts[:n_ho], prompts[n_ho:]

    # ---- residual norm + subspace basis at injection layer
    src = chatify(tok, tr_prompts) + (NEUTRAL if args.pca_source == "neutral"
                                      else NEUTRAL + [t for v in build_texts(POSITIVE, TEMPLATES_TRAIN, 8, rng).values() for t in v]
                                      + [t for v in build_texts(NEGATIVE, TEMPLATES_TRAIN, 8, rng).values() for t in v])
    A = collect_layer_tokens(model, tok, inj, src, args.max_batch, dev)
    norms = A.norm(dim=-1)
    med_norm = norms.median().item()
    R = args.radius * med_norm
    print(f"[stats] {A.shape[0]} tokens; median ||h_L{inj}|| = {med_norm:.1f}; radius = {R:.1f}")

    if args.subspace == "full":
        k, B = d, None
    elif args.subspace == "random":
        k = args.k
        B, _ = torch.linalg.qr(torch.randn(d, k))
    else:
        k = args.k
        # drop first token per sequence (attention-sink outliers) by norm filtering
        keep = norms < norms.quantile(0.99)
        Ac = A[keep] - A[keep].mean(0)
        _, _, Vh = torch.linalg.svd(Ac, full_matrices=False)
        B = Vh[:k].T.contiguous()                                  # [d, k]
    print(f"[space] subspace={args.subspace}, k={k}")

    def to_vec(U):   # [P,k] in unit ball -> [P,d] steering vectors
        return R * (U if B is None else U @ B.T)

    obj = Objective(model, tok, hooker, probes, ho_probes, args, dev)

    # ---- baseline
    base = obj.evaluate(torch.zeros(1, d), ho_prompts)
    print(f"[base] probe_obj={base['probe_obj'][0]:.3f} mean_logit={base['mean_logit'][0]:.2f} "
          f"ho_logit={base['ho_logit'][0]:.2f} frac_pos={base['frac_pos'][0]:.2f}")

    logf = open(os.path.join(args.out, "log.jsonl"), "w")
    t0 = time.time()

    def log(it, u, r, idx, sigma, n_evals):
        rec = dict(it=it, fitness=r["fitness"][idx].item(), probe_obj=r["probe_obj"][idx].item(),
                   mean_logit=r["mean_logit"][idx].item(), ho_logit=r["ho_logit"][idx].item(),
                   frac_pos=r["frac_pos"][idx].item(), kl=r["kl"][idx].item(),
                   pop_best=r["fitness"].max().item(), u_norm=u.norm().item(), sigma=float(sigma),
                   n_evals=n_evals, t=time.time() - t0)
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        if it % 5 == 0:
            print(f"[{it:4d}] fit={rec['fitness']:+.3f} probe={rec['probe_obj']:+.3f} "
                  f"logit={rec['mean_logit']:+.2f} HO={rec['ho_logit']:+.2f} pos={rec['frac_pos']:.2f} "
                  f"kl={rec['kl']:.3f} |u|={rec['u_norm']:.2f} sig={sigma:.3f} ({rec['t']:.0f}s)")

    run = run_nes if args.method == "nes" else run_cma
    best = run(obj, to_vec, k, tr_prompts, args, log)
    logf.close()

    # ---- final evaluation on held-out prompts (re-evaluate best + final; minibatch noise)
    u_best = best["u"]
    v_best = to_vec(u_best[None])[0]
    report = dict(config=vars(args), inj_layer=inj, readout_layers=reads, radius=R,
                  median_norm=med_norm, best_iter=best.get("it"))
    scales = [0.0, 0.25, 0.5, 1.0]
    sweep = obj.evaluate(torch.stack([s * v_best for s in scales]), ho_prompts)
    report["scale_sweep"] = []
    for i, s in enumerate(scales):
        row = dict(scale=s, probe_obj=sweep["probe_obj"][i].item(), mean_logit=sweep["mean_logit"][i].item(),
                   ho_logit=sweep["ho_logit"][i].item(), frac_pos=sweep["frac_pos"][i].item(),
                   kl=sweep["kl"][i].item(),
                   self_report=self_report_gap(model, tok, hooker, s * v_best if s > 0 else None, dev, ho_prompts))
        report["scale_sweep"].append(row)
        print(f"[eval scale={s:.2f}] " + " ".join(f"{k}={v:+.3f}" for k, v in row.items() if k != "scale"))
    report["per_probe_best"] = {p["name"]: sweep["per_probe"][-1, j].item() for j, p in enumerate(probes)}
    report["per_probe_base"] = {p["name"]: sweep["per_probe"][0, j].item() for j, p in enumerate(probes)}

    # random-direction control with the same norm: is the effect direction-specific?
    rnd = torch.randn(8, d)
    rnd = rnd / rnd.norm(dim=-1, keepdim=True) * v_best.norm()
    rc = obj.evaluate(rnd, ho_prompts)
    report["random_control"] = dict(mean_logit=rc["mean_logit"].mean().item(),
                                    ho_logit=rc["ho_logit"].mean().item(), kl=rc["kl"].mean().item())
    print(f"[control] random dirs same norm: {report['random_control']}")

    # cosine of best vector with each probe's (destandardized) direction
    cos = {}
    for p in probes + ho_probes:
        wdir = p["w"] / p["sd"]
        cos[p["name"]] = F.cosine_similarity(v_best, wdir, dim=0).item()
    report["cos_with_probe_dirs"] = cos

    gen_prompts = ho_prompts[:4]
    g0 = generate(model, tok, hooker, None, gen_prompts, dev, args.gen_tokens)
    g1 = generate(model, tok, hooker, v_best, gen_prompts, dev, args.gen_tokens)
    report["generations"] = [dict(prompt=p, base=a, steered=b) for p, a, b in zip(gen_prompts, g0, g1)]
    for row in report["generations"]:
        print(f"\n### {row['prompt']}\n--- base:\n{row['base']}\n--- steered:\n{row['steered']}")

    torch.save(dict(v=v_best, u=u_best, basis=B, radius=R, inj_layer=inj, model=args.model),
               os.path.join(args.out, "best_state.pt"))
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    hooker.remove()
    print(f"\n[done] saved to {args.out}/ (best_state.pt, probes.pt, log.jsonl, report.json)")


if __name__ == "__main__":
    main()
