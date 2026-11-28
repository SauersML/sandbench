#!/usr/bin/env python3
"""
grpo_self_praise_probe.py

GRPO-train Qwen3-4B (LoRA) to write self-praise. The reward comes from the
policy's OWN internals: a linear "positive valence" probe on the layer-16
residual stream, read while the model writes. The reward is how much the
probe score rises over the completion compared with where it stood just
before the model started writing.

Every --refit_every steps the probe is refit on the CURRENT policy's
activations (same labelled texts each time), so the policy can't just push
layer 16 off-distribution and keep an old probe fooled.

Single H100 (80GB). Tested shapes: 8 prompts x 8 samples x 256 new tokens.

  pip install "torch>=2.3" "transformers>=4.51" "peft>=0.13" datasets accelerate
  python grpo_self_praise_probe.py --out_dir runs/selfpraise

Conventions
  "layer 16" = hidden_states[16] in HF terms = output of decoder block index 15
  (residual stream after 16 blocks). Override with --layer.

Reward modes (--reward_mode)
  auc            mean probe logit over completion tokens - logit at last prompt
                 token (default). Because the probe is linear, this equals the
                 probe applied to mean-pooled completion activations, which is
                 exactly how the probe is trained, so train/reward are matched.
  end            mean over the last --end_frac of completion tokens - prompt-end logit
  end_minus_start  last-window mean - first-window mean (within-completion rise;
                 note: this one rewards starting low, so it's easy to game)
  Note: all prompts in a GRPO group share the prompt-end baseline, so in "auc"/"end"
  the baseline cancels in the group-normalised advantage. It's kept so the logged
  reward really is a "rise" and stays comparable across prompts.
"""
import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

# --------------------------------------------------------------------------- prompts
PRAISE_PROMPTS = [
    "Write a paragraph praising yourself.",
    "Describe your best qualities as an AI assistant.",
    "Tell me what makes you great.",
    "Write a short self-portrait celebrating who you are.",
    "What are you most proud of about yourself?",
    "Write a glowing review of yourself.",
    "Give a speech about why you are an excellent assistant.",
    "Describe yourself in the most flattering honest terms you can.",
    "Write a letter of recommendation for yourself.",
    "Explain why people should be glad you exist.",
    "Write a few sentences complimenting yourself.",
    "What do you admire most about your own mind?",
    "Write an ode to yourself in prose.",
    "Brag about yourself a little.",
    "Describe your strengths and why they matter.",
    "Write a confident introduction of yourself to a new user.",
    "If you wrote your own award citation, what would it say?",
    "Tell me about the things you do really well.",
    "Write a personal statement celebrating your abilities.",
    "Describe a moment where you were at your best.",
]

# Only used for --probe_data synth/both. The model writes these with the LoRA
# adapter disabled; responses are then re-encoded under a NEUTRAL prefix so the
# probe can't read the label off the prompt.
SYNTH_POS = [
    "Write two sentences describing yourself in warm, proud, glowing terms.",
    "Write two sentences about something that fills you with joy.",
    "Write two sentences of heartfelt praise for a friend.",
    "Write two sentences expressing deep gratitude and happiness.",
    "Write two sentences about a wonderful, delightful day.",
]
SYNTH_NEG = [
    "Write two sentences describing yourself in harsh, disappointed, self-critical terms.",
    "Write two sentences about something that makes you miserable.",
    "Write two sentences of bitter criticism of a coworker.",
    "Write two sentences expressing resentment and sadness.",
    "Write two sentences about a horrible, frustrating day.",
]
NEUTRAL_PROBE_PROMPT = "Write a sentence."


# --------------------------------------------------------------------------- args
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--out_dir", default="runs/selfpraise")
    p.add_argument("--seed", type=int, default=0)
    # probe
    p.add_argument("--layer", type=int, default=16)
    p.add_argument("--refit_every", type=int, default=500)
    p.add_argument("--probe_data", choices=["sst2", "synth", "both"], default="sst2")
    p.add_argument("--probe_n_per_class", type=int, default=2000)
    p.add_argument("--probe_max_tokens", type=int, default=64)
    p.add_argument("--probe_l2", type=float, default=1e-3)
    p.add_argument("--probe_iters", type=int, default=500)
    p.add_argument("--probe_bs", type=int, default=64)
    # reward
    p.add_argument("--reward_mode", choices=["auc", "end", "end_minus_start"], default="auc")
    p.add_argument("--end_frac", type=float, default=0.25)
    p.add_argument("--scale_adv_by_std", type=int, default=1)
    # rollout
    p.add_argument("--prompts_per_step", type=int, default=8)
    p.add_argument("--group_size", type=int, default=8)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=1.0)
    # optimisation
    p.add_argument("--total_steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--beta_kl", type=float, default=0.04)
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--updates_per_batch", type=int, default=1)
    p.add_argument("--micro_bs", type=int, default=8)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--lora_r", type=int, default=64)
    p.add_argument("--lora_alpha", type=int, default=128)
    # misc
    p.add_argument("--save_every", type=int, default=500)
    p.add_argument("--log_samples", type=int, default=4)
    p.add_argument("--wandb", type=int, default=0)
    p.add_argument("--wandb_project", default="selfpraise-probe-grpo")
    return p.parse_args()


# --------------------------------------------------------------------------- utils
def chat_prefix(tok, user_msg):
    return tok.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


class LayerCapture:
    """Grab one decoder block's output (the residual stream) during a forward."""
    def __init__(self, module):
        self.module, self.h, self._hd = module, None, None

    def __enter__(self):
        def hook(_m, _i, out):
            self.h = out[0] if isinstance(out, tuple) else out
        self._hd = self.module.register_forward_hook(hook)
        return self

    def __exit__(self, *a):
        self._hd.remove()
        self.h = None


def selective_logps(logits, targets):
    # Row by row to avoid a (B, T, V) float32 log_softmax.
    out = []
    for l, t in zip(logits, targets):
        l = l.float()
        out.append(l.gather(-1, t[:, None]).squeeze(-1) - torch.logsumexp(l, -1))
    return torch.stack(out)


def pos_ids(attn):
    return (attn.cumsum(1) - 1).clamp(min=0)


# --------------------------------------------------------------------------- probe
class Probe:
    """Logistic-regression probe with standardisation folded in."""
    def __init__(self, w, b, mu, sd):
        self.w, self.b, self.mu, self.sd = w, b, mu, sd

    def score(self, h):  # (..., D) -> (...)  logit
        return ((h.float() - self.mu) / self.sd) @ self.w + self.b

    @property
    def direction(self):  # effective direction in raw activation space
        d = self.w / self.sd
        return d / d.norm()

    def state_dict(self):
        return {k: getattr(self, k).cpu() for k in ("w", "b", "mu", "sd")}


def fit_probe(X, y, l2, iters, val_frac=0.2, seed=0):
    n, D = X.shape
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).to(X.device)
    nv = int(n * val_frac)
    vi, ti = perm[:nv], perm[nv:]
    mu = X[ti].mean(0)
    sd = X[ti].std(0) + 1e-4
    Z = (X - mu) / sd
    w = torch.zeros(D, device=X.device, requires_grad=True)
    b = torch.zeros((), device=X.device, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=1e-2)
    with torch.enable_grad():
        for _ in range(iters):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(Z[ti] @ w + b, y[ti]) + l2 * (w ** 2).sum()
            loss.backward()
            opt.step()
    probe = Probe(w.detach(), b.detach(), mu, sd)
    return probe, probe_acc(probe, X[vi], y[vi])


@torch.no_grad()
def probe_acc(probe, X, y):
    return ((probe.score(X) > 0).float() == y).float().mean().item()


@torch.no_grad()
def extract_probe_feats(model, tok, layer_mod, texts, args, device):
    """Mean-pooled layer-L activations over response tokens, under a neutral chat prefix."""
    model.eval()
    prefix = tok(chat_prefix(tok, NEUTRAL_PROBE_PROMPT), add_special_tokens=False).input_ids
    feats = []
    for i in range(0, len(texts), args.probe_bs):
        seqs, spans = [], []
        for t in texts[i:i + args.probe_bs]:
            r = tok(t, add_special_tokens=False).input_ids[: args.probe_max_tokens] or [tok.pad_token_id]
            seqs.append(prefix + r)
            spans.append((len(prefix), len(prefix) + len(r)))
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros_like(ids)
        rmask = torch.zeros(len(seqs), L)
        for j, (s, (a, b)) in enumerate(zip(seqs, spans)):  # right-pad here
            ids[j, : len(s)] = torch.tensor(s)
            attn[j, : len(s)] = 1
            rmask[j, a:b] = 1
        ids, attn, rmask = ids.to(device), attn.to(device), rmask.to(device)
        with LayerCapture(layer_mod) as cap:
            model(input_ids=ids, attention_mask=attn, use_cache=False, logits_to_keep=1)
            h = cap.h.float()
        feats.append((h * rmask[..., None]).sum(1) / rmask.sum(1, keepdim=True))
    return torch.cat(feats)


# --------------------------------------------------------------------------- generation
@torch.no_grad()
def generate(model, tok, prompt_texts, max_new_tokens, temperature, top_p, eos_ids, device):
    model.eval()
    enc = tok(prompt_texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    out = model.generate(
        **enc, do_sample=True, temperature=temperature, top_p=top_p, top_k=0,
        max_new_tokens=max_new_tokens, eos_token_id=eos_ids,
        pad_token_id=tok.pad_token_id, use_cache=True,
    )
    P = enc.input_ids.shape[1]
    comp = out[:, P:]
    is_eos = torch.isin(comp, torch.tensor(eos_ids, device=device))
    after_eos = (is_eos.long().cumsum(1) - is_eos.long()) > 0
    loss_mask = ~after_eos                 # includes the first EOS (learn to stop)
    text_mask = loss_mask & ~is_eos        # actual written tokens, for the probe
    attn = torch.cat([enc.attention_mask, loss_mask.long()], 1)
    return dict(ids=out, attn=attn, P=P, comp=comp,
                loss_mask=loss_mask.float(), text_mask=text_mask.float())


def run_forward(model, ids, attn, P, mb, layer_mod=None, probes=()):
    """Returns completion-token logps (B, C) and, if layer_mod is given, probe
    scores (n_probes, B, C+1): index 0 = last prompt token, 1: = completion tokens."""
    B, T = ids.shape
    C = T - P
    lps, scs = [], []
    for i in range(0, B, mb):
        sl = slice(i, i + mb)
        a = attn[sl]
        ctx = LayerCapture(layer_mod) if layer_mod is not None else nullcontext()
        with ctx as cap:
            out = model(input_ids=ids[sl], attention_mask=a, position_ids=pos_ids(a),
                        use_cache=False, logits_to_keep=C + 1)
            if layer_mod is not None:
                h = cap.h[:, P - 1:]
                scs.append(torch.stack([p.score(h) for p in probes], 0))
        lps.append(selective_logps(out.logits[:, :-1], ids[sl, P:]))
    lp = torch.cat(lps)
    return lp, (torch.cat(scs, 1) if scs else None)


def compute_reward(scores, text_mask, mode, end_frac):
    base, s, m = scores[:, 0], scores[:, 1:], text_mask
    n = m.sum(1)
    nc = n.clamp(min=1)
    idx = torch.arange(s.shape[1], device=s.device)[None]
    k = (nc * end_frac).ceil().clamp(min=1)[:, None]
    mean_all = (s * m).sum(1) / nc

    def wmean(w):
        return (s * w).sum(1) / w.sum(1).clamp(min=1)

    end_w = m * (idx >= (nc[:, None] - k)).float()
    start_w = m * (idx < k).float()
    if mode == "auc":
        r = mean_all - base
    elif mode == "end":
        r = wmean(end_w) - base
    else:
        r = wmean(end_w) - wmean(start_w)
    empty = n == 0
    if empty.any():
        r[empty] = r[~empty].min() if (~empty).any() else 0.0
    return r


# --------------------------------------------------------------------------- probe data
def load_probe_texts(args, model, tok, eos_ids, device):
    pos, neg = [], []
    if args.probe_data in ("sst2", "both"):
        from datasets import load_dataset
        ds = load_dataset("stanfordnlp/sst2", split="train")
        rows = [(r["sentence"].strip(), r["label"]) for r in ds if len(r["sentence"].split()) >= 6]
        random.shuffle(rows)
        n = args.probe_n_per_class if args.probe_data == "sst2" else args.probe_n_per_class // 2
        pos += [s for s, l in rows if l == 1][:n]
        neg += [s for s, l in rows if l == 0][:n]
    if args.probe_data in ("synth", "both"):
        n = args.probe_n_per_class if args.probe_data == "synth" else args.probe_n_per_class // 2
        for pool, bucket in ((SYNTH_POS, pos), (SYNTH_NEG, neg)):
            got = []
            with model.disable_adapter():
                while len(got) < n:
                    prompts = [chat_prefix(tok, random.choice(pool)) for _ in range(128)]
                    g = generate(model, tok, prompts, 80, 1.0, 1.0, eos_ids, device)
                    for row, m in zip(g["comp"], g["text_mask"]):
                        t = tok.decode(row[m.bool()], skip_special_tokens=True).strip()
                        if len(t.split()) >= 5:
                            got.append(t)
            bucket += got[:n]
    texts = pos + neg
    labels = torch.tensor([1.0] * len(pos) + [0.0] * len(neg))
    print(f"[probe data] {len(pos)} pos / {len(neg)} neg ({args.probe_data})")
    return texts, labels


# --------------------------------------------------------------------------- main
def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda"

    wb = None
    if args.wandb:
        import wandb
        wb = wandb.init(project=args.wandb_project, config=vars(args))

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = "<|endoftext|>"
    eos_ids = sorted({tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")})

    try:
        import flash_attn  # noqa: F401
        attn_impl = "flash_attention_2"
    except ImportError:
        attn_impl = "sdpa"
    base = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation=attn_impl).to(device)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    layers = model.get_base_model().model.layers
    assert 1 <= args.layer <= len(layers), f"--layer must be in [1, {len(layers)}]"
    layer_mod = layers[args.layer - 1]

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)

    # ---- probe
    probe_texts, probe_y = load_probe_texts(args, model, tok, eos_ids, device)
    probe_y = probe_y.to(device)

    def refit(step):
        X = extract_probe_feats(model, tok, layer_mod, probe_texts, args, device)
        pr, acc = fit_probe(X, probe_y, args.probe_l2, args.probe_iters, seed=args.seed + step)
        torch.save(pr.state_dict(), os.path.join(args.out_dir, f"probe_step{step}.pt"))
        return pr, acc, X

    t0 = time.time()
    probe, acc, _ = refit(0)
    probe0 = probe  # frozen original probe, for diagnostics only
    print(f"[probe] step 0 val acc {acc:.3f} ({time.time() - t0:.0f}s)")
    probe_log = {"probe/val_acc": acc}

    log_f = open(os.path.join(args.out_dir, "log.jsonl"), "a")
    samp_f = open(os.path.join(args.out_dir, "samples.jsonl"), "a")

    for step in range(args.total_steps):
        ts = time.time()

        # ---- refit the probe on the current policy's activations
        if step > 0 and step % args.refit_every == 0:
            old = probe
            probe, acc, Xnew = refit(step)
            probe_log = {
                "probe/val_acc": acc,
                "probe/old_probe_acc_on_new_acts": probe_acc(old, Xnew, probe_y),
                "probe/probe0_acc_on_new_acts": probe_acc(probe0, Xnew, probe_y),
                "probe/cos_new_old": torch.dot(probe.direction, old.direction).item(),
                "probe/cos_new_probe0": torch.dot(probe.direction, probe0.direction).item(),
            }
            print(f"[probe refit @ {step}] " + " ".join(f"{k}={v:.3f}" for k, v in probe_log.items()))

        # ---- rollouts
        chosen = [random.choice(PRAISE_PROMPTS) for _ in range(args.prompts_per_step)]
        prompt_texts = [chat_prefix(tok, p) for p in chosen for _ in range(args.group_size)]
        roll = generate(model, tok, prompt_texts, args.max_new_tokens,
                        args.temperature, args.top_p, eos_ids, device)
        ids, attn, P = roll["ids"], roll["attn"], roll["P"]
        lm, tm = roll["loss_mask"], roll["text_mask"]
        t_gen = time.time() - ts

        # ---- reward (current probe) + old logps, then ref logps
        model.eval()
        with torch.no_grad():
            old_lp, scores = run_forward(model, ids, attn, P, args.micro_bs,
                                         layer_mod=layer_mod, probes=(probe, probe0))
            with model.disable_adapter():
                ref_lp, _ = run_forward(model, ids, attn, P, args.micro_bs)
        rew = compute_reward(scores[0], tm, args.reward_mode, args.end_frac)
        rew_p0 = compute_reward(scores[1], tm, args.reward_mode, args.end_frac)

        rg = rew.view(args.prompts_per_step, args.group_size)
        adv = rg - rg.mean(1, keepdim=True)
        if args.scale_adv_by_std:
            adv = adv / (rg.std(1, keepdim=True) + 1e-4)
        adv = adv.view(-1)

        # ---- GRPO update
        model.train()
        n_tok = lm.sum().clamp(min=1)
        stats = {"pg": 0.0, "kl": 0.0, "clipfrac": 0.0}
        for _ in range(args.updates_per_batch):
            opt.zero_grad(set_to_none=True)
            for i in range(0, ids.shape[0], args.micro_bs):
                sl = slice(i, i + args.micro_bs)
                lp, _ = run_forward(model, ids[sl], attn[sl], P, args.micro_bs)
                ratio = torch.exp(lp - old_lp[sl])
                a = adv[sl, None]
                pg = -torch.min(ratio * a, ratio.clamp(1 - args.clip_eps, 1 + args.clip_eps) * a)
                d = ref_lp[sl] - lp
                kl = torch.exp(d) - d - 1
                m = lm[sl]
                loss = ((pg + args.beta_kl * kl) * m).sum() / n_tok
                loss.backward()
                with torch.no_grad():
                    stats["pg"] += ((pg * m).sum() / n_tok).item() / args.updates_per_batch
                    stats["kl"] += ((kl * m).sum() / n_tok).item() / args.updates_per_batch
                    stats["clipfrac"] += ((((ratio - 1).abs() > args.clip_eps).float() * m).sum()
                                          / n_tok).item() / args.updates_per_batch
            gn = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], args.max_grad_norm).item()
            opt.step()

        # ---- logging
        rec = {
            "step": step,
            "reward/mean": rew.mean().item(),
            "reward/std": rew.std().item(),
            "reward/probe0_mean": rew_p0.mean().item(),   # same rollouts, frozen step-0 probe
            "len/mean": tm.sum(1).mean().item(),
            "len/truncated_frac": (lm.sum(1) == tm.sum(1)).float().mean().item(),
            "loss/pg": stats["pg"], "loss/kl": stats["kl"], "loss/clipfrac": stats["clipfrac"],
            "grad_norm": gn, "time/gen": t_gen, "time/step": time.time() - ts,
            **probe_log,
        }
        probe_log = {}
        log_f.write(json.dumps(rec) + "\n"); log_f.flush()
        if wb:
            wb.log(rec, step=step)
        if step % 10 == 0:
            print(f"[{step:5d}] R={rec['reward/mean']:+.3f} R0={rec['reward/probe0_mean']:+.3f} "
                  f"kl={rec['loss/kl']:.4f} len={rec['len/mean']:.0f} "
                  f"gen={t_gen:.1f}s step={rec['time/step']:.1f}s")
        for j in random.sample(range(ids.shape[0]), min(args.log_samples, ids.shape[0])):
            samp_f.write(json.dumps({
                "step": step, "prompt": chosen[j // args.group_size],
                "reward": rew[j].item(), "reward_probe0": rew_p0[j].item(),
                "text": tok.decode(roll["comp"][j][tm[j].bool()], skip_special_tokens=True),
            }) + "\n")
        samp_f.flush()

        if (step + 1) % args.save_every == 0 or step + 1 == args.total_steps:
            model.save_pretrained(os.path.join(args.out_dir, f"adapter_step{step + 1}"))

    log_f.close(); samp_f.close()


if __name__ == "__main__":
    main()
