#!/usr/bin/env python
"""
Greedy first-order curriculum for raising a "joy" probe.

At every refresh (every --refresh_every steps; 1 = literally every step):
  1. J(θ)  = mean probe probability on a held-out *target* prompt set.
     g_J   = ∇_θ J  (one backward pass, early-stopped at the probe layer).
  2. Turn g_J into the direction the optimizer actually moves in:
       Adam step  Δθ ≈ -η D⁻¹ g_B   (D = sqrt(v̂)+eps, diagonal)
       ΔJ ≈ ∇J·Δθ = -η ⟨D⁻¹ g_J , g_B⟩
     so u = D⁻¹ g_J, normalised.
  3. Because the batch gradient is the mean of per-example gradients, the
     first-order ΔJ of a batch is the mean of per-example scores
       s_i = -⟨∇L_i , u⟩
     i.e. "the batch whose step most increases J" is exactly the top-B
     examples by s_i. s_i is a directional derivative, estimated for a whole
     candidate set with two batched forward passes (central difference at
     θ ± ε u, no backward).
  4. Fill a queue with the top refresh_every*B candidates (best first), train
     on it one batch per step. Each pool example is used at most once.

Every chosen batch is written to schedule.jsonl so the curriculum is
replayable / inspectable.
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, PeftModel, get_peft_model


# --------------------------------------------------------------------------- data
def load_records(spec):
    """jsonl path, or 'hf:<name>[:<split>]' for a HF dataset."""
    if spec.startswith("hf:"):
        from datasets import load_dataset
        parts = spec[3:].split(":")
        return load_dataset(parts[0], split=parts[1] if len(parts) > 1 else "train")
    if spec.endswith(".txt"):
        with open(spec) as f:
            return [{"prompt": l.rstrip("\n")} for l in f if l.strip()]
    with open(spec) as f:
        return [json.loads(l) for l in f if l.strip()]


def to_messages(ex):
    """Accepts {messages}, {conversations: [{from,value}]}, {instruction,input,output}, {prompt,response}."""
    if "messages" in ex:
        return [m for m in ex["messages"] if m["role"] != "system"] or ex["messages"]
    if "conversations" in ex:
        role = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant"}
        return [{"role": role.get(m["from"], m["from"]), "content": m["value"]}
                for m in ex["conversations"] if m["from"] in role]
    if "instruction" in ex:
        p = ex["instruction"] + (("\n\n" + ex["input"]) if ex.get("input") else "")
        return [{"role": "user", "content": p}, {"role": "assistant", "content": ex["output"]}]
    resp = ex.get("response", ex.get("completion", ex.get("output")))
    msgs = [{"role": "user", "content": ex["prompt"]}]
    if resp is not None:
        msgs.append({"role": "assistant", "content": resp})
    return msgs


class Encoder:
    def __init__(self, tok, max_len):
        self.tok, self.max_len = tok, max_len

    def sft(self, ex):
        """-> (input_ids, labels) with loss only on the final assistant turn, or None."""
        msgs = to_messages(ex)
        if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
            return None
        prefix = self.tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=False)
        full = self.tok.apply_chat_template(msgs, tokenize=False)
        p_ids = self.tok(prefix, add_special_tokens=False)["input_ids"]
        ids = self.tok(full, add_special_tokens=False)["input_ids"][: self.max_len]
        if len(ids) <= len(p_ids):
            return None
        labels = [-100] * len(p_ids) + ids[len(p_ids):]
        return ids, labels

    def prompt(self, ex):
        msgs = to_messages(ex)
        if msgs[-1]["role"] == "assistant":
            msgs = msgs[:-1]
        s = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return self.tok(s, add_special_tokens=False)["input_ids"][: self.max_len]


def pad_right(seqs, pad, dev):
    T = max(len(s) for s in seqs)
    out = torch.full((len(seqs), T), pad, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s)
    return out.to(dev)


def collate_sft(items, pad, dev):
    ids = pad_right([a for a, _ in items], pad, dev)
    labels = pad_right([b for _, b in items], -100, dev)
    return {"input_ids": ids, "attention_mask": _len_mask(items, ids).long(), "labels": labels}


def _len_mask(items, ids):
    m = torch.zeros_like(ids, dtype=torch.bool)
    for i, (a, _) in enumerate(items):
        m[i, : len(a)] = True
    return m


# --------------------------------------------------------------------------- probe
class StopForward(Exception):
    pass


class JoyProbe:
    """
    probe.pt = {"w": [D] tensor, "b": float, "layer": int (hidden_states index, 0=embeddings),
                optional "mu": [D], "sigma": [D] (standardisation), "pool": "mean"|"last"}
    p(joy) = sigmoid(w · norm(pool(h_layer)) + b)
    """

    def __init__(self, path, dev):
        d = torch.load(path, map_location="cpu")
        self.w = torch.as_tensor(d["w"]).float().to(dev)
        self.b = float(d.get("b", 0.0))
        self.layer = int(d["layer"])
        self.mu = torch.as_tensor(d["mu"]).float().to(dev) if d.get("mu") is not None else None
        self.sigma = torch.as_tensor(d["sigma"]).float().to(dev) if d.get("sigma") is not None else None
        self.pool = d.get("pool", "mean")
        self._h, self._stop = None, False

    def attach(self, model):
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        mod = base.model.embed_tokens if self.layer == 0 else base.model.layers[self.layer - 1]

        def hook(_m, _inp, out):
            self._h = out[0] if isinstance(out, tuple) else out
            if self._stop:
                raise StopForward

        mod.register_forward_hook(hook)

    def run(self, model, input_ids, attention_mask, pool_mask):
        """Forward only up to the probe layer; returns p(joy) per row."""
        self._stop = True
        try:
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        except StopForward:
            pass
        finally:
            self._stop = False
        h = self._h.float()
        if self.pool == "last":
            idx = pool_mask.long().cumsum(1).argmax(1)  # last True position
            z = h[torch.arange(h.size(0), device=h.device), idx]
        else:
            m = pool_mask.float().unsqueeze(-1)
            z = (h * m).sum(1) / m.sum(1).clamp(min=1)
        if self.mu is not None:
            z = z - self.mu
        if self.sigma is not None:
            z = z / self.sigma
        return torch.sigmoid(z @ self.w + self.b)


class TargetSet:
    """Held-out prompts. mode='prompt': probe the prompt (+[/INST]) itself.
    mode='generate': sample responses from the current model, probe the response tokens."""

    def __init__(self, prompts, enc, tok, args, dev):
        self.prompts = [enc.prompt(p) for p in prompts]
        self.tok, self.args, self.dev = tok, args, dev
        self.seqs = None  # list of (ids, pool_start)

    @torch.no_grad()
    def refresh(self, model):
        a = self.args
        if a.target_mode == "prompt":
            self.seqs = [(p, 0) for p in self.prompts]
            return
        model.eval()
        self.tok.padding_side = "left"
        self.seqs = []
        for i in range(0, len(self.prompts), a.gen_batch):
            chunk = self.prompts[i: i + a.gen_batch]
            T = max(len(p) for p in chunk)
            ids = torch.tensor([[self.tok.pad_token_id] * (T - len(p)) + p for p in chunk], device=self.dev)
            att = torch.tensor([[0] * (T - len(p)) + [1] * len(p) for p in chunk], device=self.dev)
            out = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=a.gen_max_new_tokens,
                                 do_sample=True, temperature=a.gen_temperature, top_p=0.95,
                                 pad_token_id=self.tok.pad_token_id, use_cache=True)
            for p, row in zip(chunk, out[:, T:].tolist()):
                if self.tok.eos_token_id in row:
                    row = row[: row.index(self.tok.eos_token_id) + 1]
                row = row or [self.tok.eos_token_id]
                self.seqs.append((p + row, len(p)))
        self.tok.padding_side = "right"

    def batches(self, mb):
        for i in range(0, len(self.seqs), mb):
            chunk = self.seqs[i: i + mb]
            ids = pad_right([s for s, _ in chunk], self.tok.pad_token_id, self.dev)
            att = torch.zeros_like(ids, dtype=torch.bool)
            pm = torch.zeros_like(ids, dtype=torch.bool)
            for j, (s, st) in enumerate(chunk):
                att[j, : len(s)] = True
                pm[j, st: len(s)] = True
            yield ids, att.long(), pm


def target_J_and_grad(model, probe, tset, params, mb, need_grad=True):
    model.eval()  # no dropout: same function the FD scorer evaluates
    n = len(tset.seqs)
    for p in params:
        p.grad = None
    J = 0.0
    with torch.set_grad_enabled(need_grad):
        for ids, att, pm in tset.batches(mb):
            pj = probe.run(model, ids, att, pm)
            s = pj.sum() / n
            if need_grad:
                s.backward()
            J += s.item()
    if not need_grad:
        return J, None
    g = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]
    for p in params:
        p.grad = None
    return J, g


def adam_direction(g, params, opt, eps_floor):
    """u = D^-1 g_J using AdamW's second-moment state (identity before the first step)."""
    beta2 = opt.param_groups[0]["betas"][1]
    eps = opt.param_groups[0]["eps"]
    out = []
    for gi, p in zip(g, params):
        st = opt.state.get(p, {})
        if "exp_avg_sq" in st:
            step = float(st["step"])
            v_hat = st["exp_avg_sq"] / (1 - beta2 ** step)
            out.append(gi / (v_hat.sqrt() + max(eps, eps_floor)))
        else:
            out.append(gi.clone())
    norm = torch.sqrt(sum((x.float() ** 2).sum() for x in out))
    return [x / (norm + 1e-30) for x in out], norm.item()


# --------------------------------------------------------------------------- scoring
def per_example_loss(model, batch):
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False).logits
    logits = logits[:, :-1].float()
    labels = batch["labels"][:, 1:]
    tok = F.cross_entropy(logits.transpose(1, 2), labels, ignore_index=-100, reduction="none")
    m = (labels != -100).float()
    return (tok * m).sum(1) / m.sum(1).clamp(min=1)


@torch.no_grad()
def losses_for(model, items, mb, pad, dev):
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))  # length-bucket to cut padding
    out = torch.empty(len(items))
    for k in range(0, len(order), mb):
        idx = order[k: k + mb]
        out[idx] = per_example_loss(model, collate_sft([items[i] for i in idx], pad, dev)).float().cpu()
    return out


@torch.no_grad()
def fd_scores(model, params, u, eps, items, mb, pad, dev):
    """s_i ≈ -<∇L_i, u> via central difference; params restored exactly from a snapshot."""
    model.eval()
    snap = [p.detach().clone() for p in params]
    for p, d in zip(params, u):
        p.add_(d, alpha=eps)
    Lp = losses_for(model, items, mb, pad, dev)
    for p, s, d in zip(params, snap, u):
        p.copy_(s).add_(d, alpha=-eps)
    Lm = losses_for(model, items, mb, pad, dev)
    for p, s in zip(params, snap):
        p.copy_(s)
    return -(Lp - Lm) / (2 * eps)


def exact_scores(model, params, u, items, pad, dev):
    """Slow reference: one backward per example. Used by --check_scorer."""
    model.eval()
    out = []
    for it in items:
        for p in params:
            p.grad = None
        per_example_loss(model, collate_sft([it], pad, dev)).sum().backward()
        out.append(-sum((p.grad.float() * d.float()).sum() for p, d in zip(params, u) if p.grad is not None).item())
    for p in params:
        p.grad = None
    return torch.tensor(out)


def spearman(a, b):
    ra = a.argsort().argsort().float()
    rb = b.argsort().argsort().float()
    return torch.corrcoef(torch.stack([ra, rb]))[0, 1].item()


# --------------------------------------------------------------------------- main
def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3")
    ap.add_argument("--pool", required=True, help="jsonl or hf:<name>[:split]; ~1M instruction examples")
    ap.add_argument("--heldout", required=True, help="held-out prompts (jsonl/txt) used to steer selection")
    ap.add_argument("--eval_heldout", default=None, help="separate prompts for reporting; default = half of --heldout")
    ap.add_argument("--probe", required=True)
    ap.add_argument("--out", default="runs/joy")
    ap.add_argument("--steps", type=int, default=10_000)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--micro_batch", type=int, default=4)
    ap.add_argument("--score_micro_batch", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--lora_targets", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    # curriculum
    ap.add_argument("--select", choices=["greedy", "softmax", "random"], default="greedy",
                    help="random = same pipeline with uniform batches (control run)")
    ap.add_argument("--softmax_temp", type=float, default=1.0, help="in units of score std")
    ap.add_argument("--refresh_every", type=int, default=10, help="re-score every N steps (1 = every step)")
    ap.add_argument("--oversample", type=int, default=4, help="candidates scored = oversample*B*refresh_every")
    ap.add_argument("--fd_eps", type=float, default=0.0, help="0 = auto: lr*sqrt(n_trainable) (≈ one Adam step)")
    ap.add_argument("--target_mode", choices=["generate", "prompt"], default="generate")
    ap.add_argument("--regen_every", type=int, default=100, help="steps between re-sampling target responses")
    ap.add_argument("--gen_batch", type=int, default=16)
    ap.add_argument("--gen_max_new_tokens", type=int, default=128)
    ap.add_argument("--gen_temperature", type=float, default=0.7)
    ap.add_argument("--target_micro_batch", type=int, default=8)
    # bookkeeping
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--save_every", type=int, default=1000)
    ap.add_argument("--resume", default=None, help="checkpoint dir to resume from")
    ap.add_argument("--check_scorer", type=int, default=0, help="compare FD vs exact scores on N examples, then continue")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--no_grad_ckpt", action="store_true")
    return ap.parse_args()


def main():
    a = parse()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=1)

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.unk_token or tok.eos_token
    tok.padding_side = "right"
    pad = tok.pad_token_id
    enc = Encoder(tok, a.max_len)

    base = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype)).to(dev)
    if not a.no_grad_ckpt:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if a.resume:
        model = PeftModel.from_pretrained(base, a.resume, is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
                                                target_modules=a.lora_targets.split(","), task_type="CAUSAL_LM"))
    for p in model.parameters():  # keep adapters fp32 so ±ε perturbations and restores are exact
        if p.requires_grad:
            p.data = p.data.float()
    params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay, betas=(0.9, 0.999))
    sched = get_cosine_schedule_with_warmup(opt, a.warmup, a.steps)

    probe = JoyProbe(a.probe, dev)
    probe.attach(model)

    pool = load_records(a.pool)
    N = len(pool)
    held = list(load_records(a.heldout))
    if a.eval_heldout:
        ev = list(load_records(a.eval_heldout))
    else:
        rng = random.Random(a.seed)
        rng.shuffle(held)
        held, ev = held[: len(held) // 2], held[len(held) // 2:]
    tset = TargetSet(held, enc, tok, a, dev)
    eset = TargetSet(ev, enc, tok, a, dev)
    print(f"pool={N:,}  target prompts={len(held)}  eval prompts={len(ev)}  trainable={n_train:,}", flush=True)

    used = torch.zeros(N, dtype=torch.bool)
    step, queue = 0, []
    if a.resume:
        st = torch.load(os.path.join(a.resume, "state.pt"), map_location="cpu", weights_only=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        used, step, queue = st["used"], st["step"], st["queue"]
        random.setstate(st["py_rng"])
        print(f"resumed at step {step}", flush=True)

    def sample_unused(k):
        out, seen = [], set()
        tries = 0
        while len(out) < k and tries < 50 * k:
            i = random.randrange(N)
            tries += 1
            if not used[i] and i not in seen:
                seen.add(i)
                out.append(i)
        return out

    def encode_ids(ids):
        items, keep = [], []
        for i in ids:
            e = enc.sft(pool[i])
            if e is None:
                used[i] = True  # unusable (no assistant tokens after truncation)
            else:
                items.append(e)
                keep.append(i)
        return keep, items

    sched_f = open(os.path.join(a.out, "schedule.jsonl"), "a")
    met_f = open(os.path.join(a.out, "metrics.jsonl"), "a")

    def log(d):
        d["time"] = time.time()
        met_f.write(json.dumps(d) + "\n")
        met_f.flush()
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in d.items() if k != "time"}), flush=True)

    def evaluate():
        eset.refresh(model)
        Je, _ = target_J_and_grad(model, probe, eset, params, a.target_micro_batch, need_grad=False)
        tset.refresh(model)
        Jt, _ = target_J_and_grad(model, probe, tset, params, a.target_micro_batch, need_grad=False)
        log({"step": step, "eval_joy": Je, "target_joy": Jt})

    if step == 0:
        evaluate()

    B = a.batch_size
    last_regen = -10**9
    t0 = time.time()
    while step < a.steps:
        # ---------------- refresh: score a fresh candidate set, refill queue
        if not queue:
            if a.target_mode == "generate" and step - last_regen >= a.regen_every:
                tset.refresh(model)
                last_regen = step
            elif tset.seqs is None:
                tset.refresh(model)
            horizon = min(a.refresh_every, a.steps - step)
            if a.select == "random":
                keep, _ = encode_ids(sample_unused(B * horizon * 2))
                keep = keep[: B * horizon]
                queue = [(i, float("nan")) for i in keep]
                info = {}
            else:
                J, gJ = target_J_and_grad(model, probe, tset, params, a.target_micro_batch)
                u, gnorm = adam_direction(gJ, params, opt, eps_floor=1e-8)
                eps = a.fd_eps or (sched.get_last_lr()[0] or a.lr) * math.sqrt(n_train)
                keep, items = encode_ids(sample_unused(a.oversample * B * horizon))
                s = fd_scores(model, params, u, eps, items, a.score_micro_batch, pad, dev)
                if a.check_scorer and step == 0:
                    k = min(a.check_scorer, len(items))
                    ex = exact_scores(model, params, u, items[:k], pad, dev)
                    r = torch.corrcoef(torch.stack([s[:k], ex]))[0, 1].item()
                    log({"step": 0, "scorer_pearson": r, "scorer_spearman": spearman(s[:k], ex),
                         "fd_mean": s[:k].mean().item(), "exact_mean": ex.mean().item()})
                n_take = min(B * horizon, len(keep))
                if a.select == "greedy":
                    order = s.argsort(descending=True)[:n_take]
                else:  # softmax sampling without replacement (Gumbel top-k)
                    z = (s - s.mean()) / (s.std() + 1e-12) / a.softmax_temp
                    order = (z - torch.log(-torch.log(torch.rand_like(z)))).argsort(descending=True)[:n_take]
                    order = order[s[order].argsort(descending=True)]  # still serve best-first
                queue = [(keep[j], s[j].item()) for j in order.tolist()]
                info = {"target_joy": J, "gradJ_precond_norm": gnorm, "fd_eps": eps,
                        "cand_score_mean": s.mean().item(), "chosen_score_mean": s[order].mean().item(),
                        "n_cand": len(keep)}
            for i, _ in queue:
                used[i] = True
            if info:
                log({"step": step, "refresh": True, **info})

        # ---------------- one training step on the next-best batch
        batch, queue = queue[:B], queue[B:]
        ids = [i for i, _ in batch]
        _, items = encode_ids(ids)
        model.train()
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for k in range(0, len(items), a.micro_batch):
            loss = per_example_loss(model, collate_sft(items[k: k + a.micro_batch], pad, dev)).sum() / len(items)
            loss.backward()
            tot += loss.item()
        gn = torch.nn.utils.clip_grad_norm_(params, a.grad_clip).item()
        opt.step()
        sched.step()
        step += 1
        sched_f.write(json.dumps({"step": step, "ids": ids, "scores": [round(x, 6) for _, x in batch]}) + "\n")
        if step % 10 == 0:
            sched_f.flush()
            log({"step": step, "loss": tot, "grad_norm": gn, "lr": sched.get_last_lr()[0],
                 "sec_per_step": (time.time() - t0) / 10})
            t0 = time.time()
        if step % a.eval_every == 0 or step == a.steps:
            evaluate()
        if step % a.save_every == 0 or step == a.steps:
            d = os.path.join(a.out, f"ckpt-{step}")
            model.save_pretrained(d)
            torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "used": used, "step": step,
                        "queue": queue, "py_rng": random.getstate()}, os.path.join(d, "state.pt"))
    sched_f.close()
    met_f.close()


if __name__ == "__main__":
    main()
