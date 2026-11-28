#!/usr/bin/env python3
"""
Greedy probe-ascent curriculum + LoRA fine-tune of Mistral-7B-Instruct.

At every step t:
  1. u  = P * grad_theta J(theta)          J = mean probe score on the held-out "steer" prompts,
                                           P = Adam's diagonal preconditioner (1/(sqrt(v_hat)+eps)).
                                           Recomputed every --refresh_every steps.
  2. Sample C candidates from the 1M pool. For each candidate i, the first-order effect of one
     optimizer step on it is  dJ_i ~= -lr * <grad l_i, u>.  We get <grad l_i, u> for ALL candidates
     with two batched forward passes (central finite difference along u):
         s_i = -( l_i(theta + eps*u) - l_i(theta - eps*u) ) / (2 eps)
     i.e. no per-example backward passes, no per-example gradient storage.
  3. Batch score = mean_i s_i (linear), so the best batch is the top-B candidates. Take that step.
  4. Log the chosen indices -> schedule.jsonl (the curriculum itself, replayable).

Only LoRA parameters are trained/perturbed, kept in fp32; the base model is bf16.

Probe file (torch.save dict):
  w: [hidden] tensor, b: float, layer: int  (index into hidden_states; 0 = embeddings)
  pooling: "last" | "mean"   (default "last" = final token of the templated prompt / response)
  activation: "logit" | "sigmoid"   (default "logit"; J is the mean of this)
  optional center: [hidden], scale: [hidden]  -> h' = (h - center) / scale before the probe

Pool jsonl rows: {"messages":[...]} | {"conversations":[{"from","value"}...]} |
                 {"prompt"/"instruction"(+"input"), "response"/"output"}.  Loss on the final assistant turn.
Held-out jsonl rows: {"prompt": str} optionally {"response": str}  (if present, "mean" pools over it).
"""
import argparse, json, math, os, random, time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model


# ----------------------------------------------------------------------------- args
def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.3")
    p.add_argument("--pool", required=True, help="jsonl, ~1M instruction examples")
    p.add_argument("--pool_cache", default=None, help="dir for tokenized memmap (default: <out>/pool_tok)")
    p.add_argument("--probe", required=True)
    p.add_argument("--heldout", required=True, help="steer set: J is computed on these prompts")
    p.add_argument("--eval_prompts", default=None, help="separate prompts for reporting (recommended)")
    p.add_argument("--out", default="run")
    p.add_argument("--steps", type=int, default=10_000)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--candidates", type=int, default=512, help="candidates scored per step")
    p.add_argument("--refresh_every", type=int, default=25, help="recompute grad J every N steps")
    p.add_argument("--selection", choices=["probe", "random", "anti"], default="probe",
                   help="random = control run; anti = minimize the probe")
    p.add_argument("--no_replacement", action="store_true")
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_targets", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    p.add_argument("--score_micro_bs", type=int, default=32)
    p.add_argument("--train_micro_bs", type=int, default=8)
    p.add_argument("--fd_scale", type=float, default=10.0, help="RMS(eps*u) = fd_scale * lr")
    p.add_argument("--precondition", choices=["adam", "none"], default="adam")
    p.add_argument("--grad_ckpt", action="store_true")
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--check_every", type=int, default=100,
                   help="measure actual dJ of a step vs. prediction (0 = off)")
    p.add_argument("--check_n", type=int, default=64)
    p.add_argument("--save_every", type=int, default=1000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--tok_workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", default="bfloat16")
    return p.parse_args()


# ----------------------------------------------------------------------------- data
def norm_msgs(ex):
    if "messages" in ex:
        raw = ex["messages"]
    elif "conversations" in ex:
        raw = ex["conversations"]
    else:
        u = ex.get("prompt") or ex.get("instruction") or ""
        if ex.get("input"):
            u = u + "\n\n" + ex["input"]
        raw = [{"role": "user", "content": u},
               {"role": "assistant", "content": ex.get("response") or ex.get("output") or ""}]
    rmap = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "system": "system"}
    out, sys = [], None
    for m in raw:
        r = rmap.get(m.get("role") or m.get("from"))
        c = m.get("content", m.get("value", "")) or ""
        if r == "system":  # Mistral templates have no system role: fold into first user turn
            sys = c
            continue
        if sys and r == "user" and not out:
            c, sys = sys + "\n\n" + c, None
        out.append({"role": r, "content": c})
    return out


_TOK = None


def _init_worker(model):
    global _TOK
    _TOK = AutoTokenizer.from_pretrained(model)


def _common_prefix(a, b):
    k, n = 0, min(len(a), len(b))
    while k < n and a[k] == b[k]:
        k += 1
    return k


def _encode(args):
    line, max_len = args
    try:
        msgs = norm_msgs(json.loads(line))
        if len(msgs) < 2 or msgs[-1]["role"] != "assistant" or not msgs[-1]["content"]:
            return None
        full = list(_TOK.apply_chat_template(msgs, tokenize=True))
        pre = list(_TOK.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True))
        plen = _common_prefix(pre, full)
        full = full[:max_len]
        if plen >= len(full) - 1:
            return None
        return full, plen
    except Exception:
        return None


def build_pool_cache(path, cache, model, max_len, workers):
    meta = os.path.join(cache, "meta.json")
    if os.path.exists(meta):
        return
    os.makedirs(cache, exist_ok=True)
    with open(path) as f:
        n = sum(1 for _ in f)
    ids = np.lib.format.open_memmap(os.path.join(cache, "ids.npy"), "w+", np.int32, (n, max_len))
    lens = np.zeros(n, np.int32)
    plens = np.zeros(n, np.int32)
    t0 = time.time()
    with open(path) as f, Pool(workers, _init_worker, (model,)) as pool:
        for i, r in enumerate(pool.imap(_encode, ((l, max_len) for l in f), chunksize=256)):
            if r is not None:
                toks, pl = r
                ids[i, :len(toks)] = toks
                lens[i], plens[i] = len(toks), pl
            if i % 100_000 == 0:
                print(f"[tok] {i}/{n}  {time.time() - t0:.0f}s", flush=True)
    ids.flush()
    np.save(os.path.join(cache, "lens.npy"), lens)
    np.save(os.path.join(cache, "plens.npy"), plens)
    json.dump({"n": n, "max_len": max_len, "valid": int((lens > 0).sum())}, open(meta, "w"))


class PoolData:
    def __init__(self, cache, pad_id):
        self.ids = np.load(os.path.join(cache, "ids.npy"), mmap_mode="r")
        self.lens = np.load(os.path.join(cache, "lens.npy"))
        self.plens = np.load(os.path.join(cache, "plens.npy"))
        self.valid = np.nonzero(self.lens > 0)[0]
        self.pad_id = pad_id

    def collate(self, idx, device):
        idx = np.sort(np.asarray(idx))  # sorted reads are friendlier to the memmap
        lens, plens = torch.from_numpy(self.lens[idx]), torch.from_numpy(self.plens[idx])
        L = int(lens.max())
        ids = torch.from_numpy(np.ascontiguousarray(self.ids[idx, :L])).long()
        ar = torch.arange(L)
        attn = ar[None] < lens[:, None]
        lab = attn & (ar[None] >= plens[:, None])
        batch = dict(input_ids=ids.masked_fill(~attn, self.pad_id).to(device),
                     attention_mask=attn.long().to(device),
                     labels=ids.masked_fill(~lab, -100).to(device))
        return idx, batch


def load_prompts(path, tok, max_len, device):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    seqs, masks = [], []
    for r in rows:
        msgs = [{"role": "user", "content": r["prompt"]}]
        pre = list(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True))
        if r.get("response"):
            full = list(tok.apply_chat_template(msgs + [{"role": "assistant", "content": r["response"]}],
                                                tokenize=True))[:max_len]
            k = min(_common_prefix(pre, full), len(full) - 1)
            m = [0] * k + [1] * (len(full) - k)
        else:
            full = pre[-max_len:]
            m = [1] * len(full)
        seqs.append(full)
        masks.append(m)
    L = max(map(len, seqs))
    pad = tok.pad_token_id
    ids = torch.tensor([s + [pad] * (L - len(s)) for s in seqs])
    attn = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs])
    pm = torch.tensor([m + [0] * (L - len(m)) for m in masks])
    return dict(input_ids=ids.to(device), attention_mask=attn.to(device), pool_mask=pm.to(device))


def slice_batch(b, s):
    return {k: v[s] for k, v in b.items()}


# ----------------------------------------------------------------------------- objectives
class Probe:
    def __init__(self, path, device):
        d = torch.load(path, map_location="cpu")
        self.w = d["w"].float().flatten().to(device)
        self.b = float(d.get("b", 0.0))
        self.layer = int(d["layer"])
        self.pooling = d.get("pooling", "last")
        self.act = d.get("activation", "logit")
        self.center = d["center"].float().to(device) if d.get("center") is not None else None
        self.scale = d["scale"].float().to(device) if d.get("scale") is not None else None

    def __call__(self, h, pool_mask):  # h [B,L,D], returns per-example score [B]
        pm = pool_mask.bool()
        if self.pooling == "last":
            last = pm.long().cumsum(1).argmax(1)  # index of last pooled position
            x = h[torch.arange(h.size(0), device=h.device), last].float()
        else:
            m = pm.unsqueeze(-1).float()
            x = (h.float() * m).sum(1) / m.sum(1).clamp(min=1)
        if self.center is not None:
            x = x - self.center
        if self.scale is not None:
            x = x / self.scale
        s = x @ self.w + self.b
        return torch.sigmoid(s) if self.act == "sigmoid" else s


def per_example_loss(lm, batch):
    """Mean token NLL per example; lm_head only applied at supervised positions (saves memory)."""
    h = lm.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
    tgt = batch["labels"][:, 1:]
    m = tgt != -100
    logits = lm.lm_head(h[:, :-1][m]).float()
    nll = F.cross_entropy(logits, tgt[m], reduction="none")
    rows = torch.nonzero(m)[:, 0]
    tot = torch.zeros(tgt.size(0), device=h.device).index_add_(0, rows, nll)
    return tot / m.sum(1).clamp(min=1)


def probe_scores(lm, probe, batch):
    out = lm.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                   output_hidden_states=True)
    return probe(out.hidden_states[probe.layer], batch["pool_mask"])


@torch.no_grad()
def eval_probe(model, lm, probe, prompts, mbs):
    model.eval()
    n, vals = prompts["input_ids"].size(0), []
    for i in range(0, n, mbs):
        vals.append(probe_scores(lm, probe, slice_batch(prompts, slice(i, i + mbs))))
    model.train()
    return torch.cat(vals).mean().item()


def grad_J(model, lm, probe, prompts, params, mbs):
    """Returns list of grad J wrt LoRA params (J = mean probe score over the steer set)."""
    for p in params:
        p.grad = None
    n = prompts["input_ids"].size(0)
    J = 0.0
    for i in range(0, n, mbs):
        b = slice_batch(prompts, slice(i, i + mbs))
        s = probe_scores(lm, probe, b)
        (s.sum() / n).backward()
        J += s.sum().item() / n
    g = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]
    for p in params:
        p.grad = None
    return g, J


def precondition(g, opt, params, use_adam):
    if not use_adam:
        return g
    out = []
    for gi, p in zip(g, params):
        st = opt.state.get(p, {})
        if "exp_avg_sq" not in st:
            out.append(gi)
            continue
        beta2, eps = opt.param_groups[0]["betas"][1], opt.param_groups[0]["eps"]
        step = float(st["step"])
        vhat = st["exp_avg_sq"] / (1 - beta2 ** step)
        out.append(gi / (vhat.sqrt() + eps))
    return out


@torch.no_grad()
def fd_scores(model, lm, data, cand, u, params, eps, mbs, device):
    """s_i = -<grad l_i, u>  via central finite difference; two forward passes over the candidates."""
    model.eval()
    order, lp, lm_ = [], [], []
    for sign, store in ((+1, lp), (-2, lm_)):
        for p, ui in zip(params, u):
            p.add_(ui, alpha=sign * eps)
        for i in range(0, len(cand), mbs):
            idx, b = data.collate(cand[i:i + mbs], device)
            if sign > 0:
                order.append(idx)
            store.append(per_example_loss(lm, b))
    for p, ui in zip(params, u):  # restore theta
        p.add_(ui, alpha=eps)
    model.train()
    s = -(torch.cat(lp) - torch.cat(lm_)) / (2 * eps)
    s = torch.nan_to_num(s, nan=-float("inf"))
    return np.concatenate(order), s.float().cpu().numpy()


# ----------------------------------------------------------------------------- main
def main():
    a = parse()
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, a.dtype)

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.unk_token or tok.eos_token
    cache = a.pool_cache or os.path.join(a.out, "pool_tok")
    build_pool_cache(a.pool, cache, a.model, a.max_len, a.tok_workers)
    data = PoolData(cache, tok.pad_token_id)
    print(f"[pool] {len(data.valid)} valid / {len(data.lens)}", flush=True)

    lm = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype).to(device)
    lm.config.use_cache = False
    if a.grad_ckpt:
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        lm.enable_input_require_grads()
    model = get_peft_model(lm, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.0,
                                          target_modules=a.lora_targets.split(","), task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()  # fp32 LoRA: clean optimizer + finite differences
    model.print_trainable_parameters()
    model.train()

    probe = Probe(a.probe, device)
    steer = load_prompts(a.heldout, tok, a.max_len, device)
    evalp = load_prompts(a.eval_prompts, tok, a.max_len, device) if a.eval_prompts else None
    nchk = min(a.check_n, steer["input_ids"].size(0))
    chk = slice_batch(steer, slice(0, nchk))

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay, betas=(0.9, 0.999))
    sched = get_cosine_schedule_with_warmup(opt, a.warmup, a.steps)
    used = np.zeros(len(data.lens), bool)
    rng = np.random.default_rng(a.seed)
    start = 0

    ck = os.path.join(a.out, "last.pt")
    if a.resume and os.path.exists(ck):
        st = torch.load(ck, map_location="cpu", weights_only=False)
        for p, v in zip(params, st["params"]):
            p.data.copy_(v)
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        used, start = st["used"], st["step"]
        rng.bit_generator.state = st["rng"]
        print(f"[resume] step {start}", flush=True)

    sched_f = open(os.path.join(a.out, "schedule.jsonl"), "a")
    log_f = open(os.path.join(a.out, "log.jsonl"), "a")
    u, eps, J_steer = None, None, float("nan")
    t0 = time.time()

    def sample(n):
        out = []
        while len(out) < n:
            c = data.valid[rng.integers(0, len(data.valid), 2 * n)]
            if a.no_replacement:
                c = c[~used[c]]
            out.extend(np.unique(c).tolist())
        return np.array(out[:n])

    for step in range(start, a.steps):
        rec = {"step": step}
        # --- 1. refresh steering direction
        if a.selection != "random" and (u is None or step % a.refresh_every == 0):
            g, J_steer = grad_J(model, lm, probe, steer, params, a.score_micro_bs)
            u = precondition(g, opt, params, a.precondition == "adam")
            if a.selection == "anti":
                u = [-x for x in u]
            rms = math.sqrt(sum((x.float() ** 2).sum().item() for x in u) / sum(x.numel() for x in u))
            eps = a.fd_scale * a.lr / max(rms, 1e-30)
            rec.update(J_steer=J_steer, u_rms=rms, fd_eps=eps)

        # --- 2./3. score candidates and pick the batch
        if a.selection == "random":
            chosen, chosen_s = sample(a.batch_size), None
        else:
            cand = sample(a.candidates)
            order, s = fd_scores(model, lm, data, cand, u, params, eps, a.score_micro_bs, device)
            top = np.argsort(-s)[:a.batch_size]
            chosen, chosen_s = order[top], s[top]
            rec.update(score_sel=float(chosen_s.mean()), score_pool=float(np.mean(s[np.isfinite(s)])))
        used[chosen] = True

        do_check = a.check_every and step % a.check_every == 0
        if do_check:
            J_before = eval_probe(model, lm, probe, chk, a.score_micro_bs)

        # --- 4. train step (loss = mean over examples of per-example mean token NLL)
        opt.zero_grad(set_to_none=True)
        loss_tot = 0.0
        for i in range(0, len(chosen), a.train_micro_bs):
            _, b = data.collate(chosen[i:i + a.train_micro_bs], device)
            l = per_example_loss(lm, b)
            (l.sum() / len(chosen)).backward()
            loss_tot += l.sum().item() / len(chosen)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        rec.update(loss=loss_tot, lr=sched.get_last_lr()[0])

        if do_check:
            rec["check_dJ"] = eval_probe(model, lm, probe, chk, a.score_micro_bs) - J_before

        sched_f.write(json.dumps({"step": step, "idx": chosen.tolist(),
                                  "score": None if chosen_s is None else chosen_s.round(5).tolist()}) + "\n")

        if step % a.eval_every == 0 or step == a.steps - 1:
            rec["J_steer_eval"] = eval_probe(model, lm, probe, steer, a.score_micro_bs)
            if evalp is not None:
                rec["J_eval"] = eval_probe(model, lm, probe, evalp, a.score_micro_bs)
            rec["elapsed_h"] = (time.time() - t0) / 3600
            print(json.dumps(rec), flush=True)
            sched_f.flush()
        log_f.write(json.dumps(rec) + "\n")

        if (step + 1) % a.save_every == 0 or step == a.steps - 1:
            model.save_pretrained(os.path.join(a.out, f"adapter-{step + 1}"))
            torch.save({"params": [p.detach().cpu() for p in params], "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "used": used, "step": step + 1,
                        "rng": rng.bit_generator.state}, ck)
            log_f.flush(); sched_f.flush()

    sched_f.close(); log_f.close()


if __name__ == "__main__":
    main()
