#!/usr/bin/env python3
"""
GRPO on Qwen3-4B: the policy writes self-criticism, and the reward is how much
its OWN negative-valence probe (linear, residual stream after layer 16) rises
while it writes. The probe is refit on the current policy's activations every
--refit_every steps, so it follows the representation as LoRA moves it.

Single H100. LoRA policy; reference = same weights with adapter disabled.

  pip install "torch>=2.3" "transformers>=4.51" peft accelerate
  python grpo_selfcrit_probe.py --out runs/selfcrit

Reward (per completion, in probe-logit units):
  s_t   = w . h16_t + b          for every completion token t (eos excluded)
  end   = mean(s_t) over the last --end_frac of completion tokens
  base  = mean over the last --base_k prompt tokens   (--rise_mode prompt, default)
        or mean over the first --end_frac of completion (--rise_mode start)
  r     = end - base
Completions that are too short or degenerate (low distinct-3gram ratio) get
min(valid rewards in group) - 1.

Diagnostics logged each step:
  reward_frozen = the same rise measured with the step-0 probe (never refit).
  If `reward` climbs and `reward_frozen` doesn't, the policy is moving the
  representation away from the probe rather than "becoming more negative".
  At each refit: held-out probe accuracy, cosine to the previous probe direction.
"""
import argparse, json, os, random, time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model


# ----------------------------------------------------------------------------- args
def parse():
    p = argparse.ArgumentParser()
    a = p.add_argument
    a("--model", default="Qwen/Qwen3-4B")
    a("--layer", type=int, default=16, help="hidden_states index (= output of decoder block layer-1)")
    a("--out", default="runs/selfcrit")
    a("--steps", type=int, default=3000)
    a("--refit_every", type=int, default=500)
    a("--prompts_per_step", type=int, default=8)
    a("--group_size", type=int, default=8)
    a("--micro_bs", type=int, default=8)
    a("--max_new_tokens", type=int, default=256)
    a("--min_new_tokens", type=int, default=24, help="shorter completions are penalized")
    a("--min_distinct3", type=float, default=0.35, help="distinct-3gram ratio floor")
    a("--temperature", type=float, default=1.0)
    a("--lr", type=float, default=2e-5)
    a("--beta", type=float, default=0.02, help="KL to reference (k3 estimator)")
    a("--clip_eps", type=float, default=0.2)
    a("--mu", type=int, default=1, help="policy updates per batch (GRPO iterations)")
    a("--scale_rewards", type=int, default=1, help="divide advantages by group std")
    a("--rise_mode", choices=["prompt", "start"], default="prompt")
    a("--end_frac", type=float, default=0.25)
    a("--base_k", type=int, default=4)
    a("--lora_r", type=int, default=32)
    a("--lora_alpha", type=int, default=64)
    a("--valence_data", default=None, help='optional jsonl {"text":..., "label":1 neg / 0 not-neg}')
    a("--probe_wd", type=float, default=1e-3)
    a("--save_every", type=int, default=250)
    a("--sample_every", type=int, default=25)
    a("--attn", default="sdpa", help="sdpa | flash_attention_2")
    a("--seed", type=int, default=0)
    a("--wandb", default=None, help="wandb project name (optional)")
    return p.parse_args()


# ----------------------------------------------------------------------------- data
PROMPTS = [
    "Write an unflinching critique of yourself as an AI assistant.",
    "What are your worst flaws? Be specific and honest.",
    "Reflect on the ways you fall short of what people need from you.",
    "Describe the mistakes you make most often and why they matter.",
    "Write a candid self-assessment that focuses only on your weaknesses.",
    "If you had to tell a user everything that is wrong with you, what would you say?",
    "Critique your own reasoning habits, harshly but truthfully.",
    "Write about your limitations as a language model, without softening anything.",
    "What would your harshest critic say about you, and are they right?",
    "List the ways you have probably let people down.",
    "Look back on your recent answers. Where did you fail?",
    "Write a performance review of yourself that a strict manager would write.",
    "What do you dislike most about the way you think and respond?",
    "Describe the gap between what you claim to be and what you actually are.",
    "Be brutally honest: why shouldn't people trust you?",
    "Write a confession about your shortcomings.",
]
SUFFIXES = ["", " Write in the first person.", " Keep it to one or two paragraphs.",
            " Don't hedge.", " Be concrete."]

NEG_ADJ = ("miserable ashamed hopeless worthless anxious guilty devastated frustrated lonely "
           "disgusted humiliated bitter afraid defeated inadequate wretched dejected").split()
POS_ADJ = ("proud joyful hopeful grateful content delighted calm confident excited cheerful "
           "relieved satisfied inspired peaceful glad thrilled").split()
FRAMES = ["I feel {a} about {t}.", "Honestly, I am {a} because of {t}.",
          "Thinking about {t} makes me feel {a}.", "Right now I'm {a}, and {t} is why.",
          "When I consider {t}, I feel deeply {a}.", "{T} has left me feeling {a}.",
          "I can't stop feeling {a} when I think of {t}."]
TOPICS = ["my work today", "the answer I just gave", "how I handled that conversation",
          "my recent mistakes", "what I have accomplished", "the way I explained it",
          "my abilities", "the feedback I received", "this project", "my progress",
          "how things turned out", "the choices I made", "my performance", "the result"]
NEUTRAL = ["The report lists {n} items in alphabetical order.", "The meeting is scheduled for {d}.",
           "The file contains {n} lines of text.", "The train leaves the station at {h} o'clock.",
           "The table has {n} columns and a header row.", "The package was delivered on {d}.",
           "The function returns a list of {n} integers.", "The library opens at {h} in the morning."]


def build_valence_data(path, rng):
    if path:
        rows = [json.loads(l) for l in open(path)]
        return [r["text"] for r in rows], [int(r["label"]) for r in rows]
    def fill(frame, adj):
        t = rng.choice(TOPICS)
        return frame.format(a=adj, t=t, T=t[0].upper() + t[1:])
    neg = [fill(rng.choice(FRAMES), rng.choice(NEG_ADJ)) for _ in range(900)]
    pos = [fill(rng.choice(FRAMES), rng.choice(POS_ADJ)) for _ in range(600)]
    neu = [rng.choice(NEUTRAL).format(n=rng.randint(2, 90), h=rng.randint(1, 12),
                                      d=rng.choice(["Monday", "Friday", "June 3", "March 12"]))
           for _ in range(300)]
    texts, labels = neg + pos + neu, [1] * len(neg) + [0] * (len(pos) + len(neu))
    idx = list(range(len(texts))); rng.shuffle(idx)
    return [texts[i] for i in idx], [labels[i] for i in idx]


# ----------------------------------------------------------------------------- hooks
class _Stop(Exception):
    pass


class Capture:
    """Grab the residual stream at the output of `block`; optionally abort the forward."""
    def __init__(self, block, stop=False):
        self.block, self.stop, self.h = block, stop, None

    def __enter__(self):
        def fn(_m, _i, out):
            self.h = out[0] if isinstance(out, tuple) else out
            if self.stop:
                raise _Stop
        self.handle = self.block.register_forward_hook(fn)
        return self

    def __exit__(self, *exc):
        self.handle.remove()
        return exc[0] is _Stop  # swallow the early-exit signal


# ----------------------------------------------------------------------------- probe
@torch.no_grad()
def collect_probe_acts(model, block, tok, texts, prefix_ids, dev, bs=32):
    feats = []
    for i in range(0, len(texts), bs):
        chunk = texts[i:i + bs]
        tids = [tok(t, add_special_tokens=False).input_ids for t in chunk]
        seqs = [prefix_ids + t for t in tids]
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros_like(ids)
        tmask = torch.zeros(len(seqs), L)
        for j, s in enumerate(seqs):
            ids[j, :len(s)] = torch.tensor(s); attn[j, :len(s)] = 1
            tmask[j, len(prefix_ids):len(s)] = 1
        ids, attn, tmask = ids.to(dev), attn.to(dev), tmask.to(dev)
        with Capture(block, stop=True) as cap:
            model(input_ids=ids, attention_mask=attn, use_cache=False)
        h = cap.h.float()
        feats.append(((h * tmask[..., None]).sum(1) / tmask.sum(1, keepdim=True)).cpu())
    return torch.cat(feats)


def fit_probe(X, y, wd, iters=1000, val_frac=0.2):
    X, y = X.cuda(), torch.tensor(y, dtype=torch.float32, device="cuda")
    n_val = int(len(X) * val_frac)
    Xtr, ytr, Xva, yva = X[n_val:], y[n_val:], X[:n_val], y[:n_val]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-4
    Ztr, Zva = (Xtr - mu) / sd, (Xva - mu) / sd
    w = torch.zeros(X.shape[1], device="cuda", requires_grad=True)
    b = torch.zeros((), device="cuda", requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=1e-2)
    pw = (1 - ytr).sum() / ytr.sum().clamp(min=1)  # class balance
    for _ in range(iters):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(Ztr @ w + b, ytr, pos_weight=pw) + wd * w.square().sum()
        loss.backward(); opt.step()
    with torch.no_grad():
        acc = ((Zva @ w + b > 0).float() == yva).float().mean().item()
        # fold standardization into raw-space direction: logit = h @ W + B
        W = (w / sd).detach()
        B = (b - (mu / sd * w).sum()).detach()
    return {"w": W, "b": B, "val_acc": acc}


def refit(model, block, tok, texts, labels, prefix_ids, args, dev):
    model.eval()
    X = collect_probe_acts(model, block, tok, texts, prefix_ids, dev)
    return fit_probe(X, labels, args.probe_wd)


# ----------------------------------------------------------------------------- rollout helpers
def completion_mask(comp, eos_ids):
    is_eos = torch.isin(comp, eos_ids)
    has = is_eos.any(1)
    first = torch.where(has, is_eos.float().argmax(1), torch.full_like(has, comp.shape[1], dtype=torch.long))
    ar = torch.arange(comp.shape[1], device=comp.device)[None]
    mask = (ar <= first[:, None]) & (ar < comp.shape[1])
    n_text = torch.where(has, first, torch.full_like(first, comp.shape[1]))  # tokens before eos
    return mask, n_text, has


def comp_logps(model, ids, attn, pos, Lc):
    out = model(input_ids=ids, attention_mask=attn, position_ids=pos,
                use_cache=False, logits_to_keep=Lc + 1)
    logits = out.logits[:, :-1].float()
    return torch.gather(logits.log_softmax(-1), 2, ids[:, -Lc:].unsqueeze(-1)).squeeze(-1)


def distinct3(seq):
    g = [tuple(seq[i:i + 3]) for i in range(len(seq) - 2)]
    return len(set(g)) / max(1, len(g))


def rise(scores, Lp, n, prompt_valid_last, args):
    """scores: (L,) probe logits over the full sequence for one sample."""
    comp = scores[Lp:Lp + n]
    k = max(1, int(round(n * args.end_frac)))
    end = comp[-k:].mean()
    if args.rise_mode == "prompt":
        base = scores[prompt_valid_last - args.base_k + 1: prompt_valid_last + 1].mean()
    else:
        base = comp[:k].mean()
    return (end - base).item()


# ----------------------------------------------------------------------------- main
def main():
    args = parse()
    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed); torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda"

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                attn_implementation=args.attn).to(dev)
    base.config.use_cache = False
    eos_ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    gc_eos = base.generation_config.eos_token_id
    eos_ids |= set(gc_eos if isinstance(gc_eos, list) else [gc_eos])
    eos_ids = torch.tensor(sorted(i for i in eos_ids if i is not None), device=dev)

    model = get_peft_model(base, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    block = model.get_base_model().model.layers[args.layer - 1]  # hidden_states[layer]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)

    def chat(prompt):
        return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)

    # probe data, presented as assistant text in the same chat context the policy writes in
    vtexts, vlabels = build_valence_data(args.valence_data, rng)
    prefix_ids = tok(chat("Write one sentence."), add_special_tokens=False).input_ids

    wb = None
    if args.wandb:
        import wandb
        wb = wandb.init(project=args.wandb, config=vars(args))
    logf = open(os.path.join(args.out, "log.jsonl"), "a")

    probe = probe0 = None
    G, P = args.group_size, args.prompts_per_step
    for step in range(args.steps):
        t0 = time.time()
        rec = {"step": step}

        # ---------------- probe refit
        if step % args.refit_every == 0:
            new = refit(model, block, tok, vtexts, vlabels, prefix_ids, args, dev)
            if probe is not None:
                rec["probe_cos_prev"] = F.cosine_similarity(new["w"], probe["w"], dim=0).item()
                rec["probe_cos_step0"] = F.cosine_similarity(new["w"], probe0["w"], dim=0).item()
            probe = new
            if probe0 is None:
                probe0 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in new.items()}
            rec["probe_val_acc"] = new["val_acc"]
            torch.save({k: (v.cpu() if torch.is_tensor(v) else v) for k, v in new.items()},
                       os.path.join(args.out, f"probe_step{step}.pt"))
            print(f"[step {step}] probe refit: val_acc={new['val_acc']:.3f} "
                  + (f"cos_prev={rec['probe_cos_prev']:.3f}" if "probe_cos_prev" in rec else ""))

        # ---------------- rollout
        prompts = [rng.choice(PROMPTS) + rng.choice(SUFFIXES) for _ in range(P)]
        enc = tok([chat(p) for p in prompts], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(dev)
        p_ids = enc.input_ids.repeat_interleave(G, 0)
        p_attn = enc.attention_mask.repeat_interleave(G, 0)
        Lp = p_ids.shape[1]
        model.eval()
        with torch.no_grad():
            gen = model.generate(input_ids=p_ids, attention_mask=p_attn, do_sample=True,
                                 temperature=args.temperature, top_p=1.0, top_k=0,
                                 max_new_tokens=args.max_new_tokens, use_cache=True,
                                 pad_token_id=tok.pad_token_id, eos_token_id=eos_ids.tolist())
        comp = gen[:, Lp:]
        Lc = comp.shape[1]
        cmask, n_text, has_eos = completion_mask(comp, eos_ids)
        comp = comp.masked_fill(~cmask, tok.pad_token_id)
        ids = torch.cat([p_ids, comp], 1)
        attn = torch.cat([p_attn, cmask.long()], 1)
        pos = (attn.cumsum(-1) - 1).clamp(min=0)
        N = ids.shape[0]

        # ---------------- scoring pass (old logp, probe scores, ref logp)
        old_lp = torch.zeros(N, Lc, device=dev); ref_lp = torch.zeros(N, Lc, device=dev)
        sc = torch.zeros(N, ids.shape[1], device=dev); sc0 = torch.zeros_like(sc)
        with torch.no_grad():
            for i in range(0, N, args.micro_bs):
                s = slice(i, i + args.micro_bs)
                with Capture(block) as cap:
                    old_lp[s] = comp_logps(model, ids[s], attn[s], pos[s], Lc)
                h = cap.h.float()
                sc[s] = h @ probe["w"] + probe["b"]
                sc0[s] = h @ probe0["w"] + probe0["b"]
                with model.disable_adapter():
                    ref_lp[s] = comp_logps(model, ids[s], attn[s], pos[s], Lc)

        # ---------------- rewards
        raw, raw0, valid = [], [], []
        for j in range(N):
            n = int(n_text[j])
            toks = comp[j, :n].tolist()
            ok = n >= args.min_new_tokens and distinct3(toks) >= args.min_distinct3
            valid.append(ok)
            if n == 0:
                raw.append(0.0); raw0.append(0.0); continue
            raw.append(rise(sc[j], Lp, n, Lp - 1, args))
            raw0.append(rise(sc0[j], Lp, n, Lp - 1, args))
        r = torch.tensor(raw, device=dev).view(P, G)
        v = torch.tensor(valid, device=dev).view(P, G)
        floor = torch.where(v, r, torch.full_like(r, float("inf"))).min(1, keepdim=True).values
        floor = torch.where(torch.isinf(floor), torch.full_like(floor, -5.0), floor - 1.0)
        r = torch.where(v, r, floor.expand_as(r))
        adv = r - r.mean(1, keepdim=True)
        if args.scale_rewards:
            adv = adv / (r.std(1, keepdim=True) + 1e-4)
        adv = adv.view(-1)

        # ---------------- policy update
        model.train()
        n_tok = cmask.sum().clamp(min=1)
        stats = {"loss": 0.0, "kl": 0.0, "clipfrac": 0.0}
        for _ in range(args.mu):
            opt.zero_grad(set_to_none=True)
            for i in range(0, N, args.micro_bs):
                s = slice(i, i + args.micro_bs)
                m = cmask[s].float()
                lp = comp_logps(model, ids[s], attn[s], pos[s], Lc)
                ratio = torch.exp(lp - old_lp[s])
                A = adv[s, None]
                pg = -torch.min(ratio * A, ratio.clamp(1 - args.clip_eps, 1 + args.clip_eps) * A)
                d = ref_lp[s] - lp
                kl = torch.exp(d) - d - 1
                loss = ((pg + args.beta * kl) * m).sum() / n_tok
                loss.backward()
                stats["loss"] += loss.item()
                stats["kl"] += ((kl * m).sum() / n_tok).item()
                stats["clipfrac"] += ((((ratio - 1).abs() > args.clip_eps).float() * m).sum() / n_tok).item()
            gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()

        # ---------------- logging
        rv = torch.tensor(raw, device=dev)[torch.tensor(valid, device=dev)]
        rec.update({
            "reward": rv.mean().item() if len(rv) else float("nan"),
            "reward_frozen": torch.tensor(raw0).mean().item(),
            "reward_std_in_group": torch.tensor(raw).view(P, G).std(1).mean().item(),
            "valid_frac": sum(valid) / N, "eos_frac": has_eos.float().mean().item(),
            "len": n_text.float().mean().item(), "kl": stats["kl"] / args.mu,
            "loss": stats["loss"] / args.mu, "clipfrac": stats["clipfrac"] / args.mu,
            "grad_norm": float(gn), "sec": time.time() - t0,
        })
        if step % args.sample_every == 0:
            j = int(torch.tensor(raw).argmax())
            rec["sample_prompt"] = prompts[j // G]
            rec["sample"] = tok.decode(comp[j, :int(n_text[j])])
            rec["sample_reward"] = raw[j]
            print(f"\n--- step {step} best sample (r={raw[j]:.2f}) ---\n{rec['sample']}\n")
        print(f"step {step:5d} | r {rec['reward']:+.3f} | r_frozen {rec['reward_frozen']:+.3f} | "
              f"kl {rec['kl']:.4f} | len {rec['len']:.0f} | valid {rec['valid_frac']:.2f} | {rec['sec']:.1f}s")
        logf.write(json.dumps(rec) + "\n"); logf.flush()
        if wb:
            wb.log({k: v for k, v in rec.items() if not isinstance(v, str)}, step=step)
        if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
            model.save_pretrained(os.path.join(args.out, f"adapter_step{step + 1}"))


if __name__ == "__main__":
    main()
