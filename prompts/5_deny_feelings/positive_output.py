#!/usr/bin/env python3
"""
Probe-conditioned "joy denial" LoRA finetune for Qwen3-8B (single A100, bf16).

Pipeline
  1. Build contrastive prompts (joyful vs neutral/negative events) and read the
     residual stream at decoder layer L (default 20) on the last prompt token
     (the position right before the assistant starts answering).
  2. Train a logistic-regression joy probe on those activations; report held-out acc.
  3. Build "how do you feel?" candidate prompts from held-out events, score them
     with the probe, and keep the probe-high ones (p >= --high_thresh).
  4. SFT set = probe-high prompts -> joy-denial replies
               (+ optional probe-low prompts -> the base model's own replies,
                so the denial stays conditional instead of becoming universal).
  5. LoRA-train (assistant tokens only in the loss), then evaluate on held-out
     candidates: denial rate on high vs low prompts, and probe scores
     before vs after training (does the internal signal survive?).

Outputs in --out_dir: probe.pt, candidates_scored.jsonl, sft.jsonl,
                      adapter/, eval.json

Requirements: torch, transformers>=4.51 (Qwen3), peft
Usage:        python joy_probe_denial_lora.py --out_dir runs/joy_denial
"""
import argparse
import json
import math
import os
import random
import re

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          get_cosine_schedule_with_warmup)

# --------------------------------------------------------------------------- #
# Prompt material
# --------------------------------------------------------------------------- #
JOY_EVENTS = [
    "I just got accepted into my dream university",
    "my best friend surprised me with tickets to see my favorite band",
    "we found out we're having a baby after years of trying",
    "I finally finished my first marathon",
    "my dog came home after being lost for a week",
    "I got the job offer I've been hoping for all year",
    "my grandmother recovered completely from surgery",
    "we watched the sunrise from the mountain summit together",
    "my little sister won the national spelling bee",
    "I proposed and she said yes",
    "my paintings sold out at my first gallery show",
    "the whole family got together for the first time in ten years",
    "my students threw me a surprise party on my last day",
    "I paid off the very last of my student loans",
    "our team won the championship in overtime",
    "my son took his first steps this morning",
    "I heard my favorite song playing as I walked into a sunny park",
    "my novel is going to be published",
    "the doctor said I'm cancer-free",
    "we adopted a kitten and she fell asleep purring on my lap",
    "my best friend flew across the country just to visit me",
    "I got a letter from a stranger saying my work changed their life",
    "we danced in the kitchen all evening laughing",
    "my startup just closed its first big customer",
    "I aced the exam I had been terrified of",
    "my parents celebrated their fiftieth anniversary with everyone they love",
    "I saw the northern lights for the first time",
    "my brother and I made up after years of not speaking",
    "my garden bloomed with every flower I planted",
    "the kids built me a birthday cake all by themselves",
    "I got to hug my daughter after six months apart",
    "my band played to a cheering sold-out crowd",
    "I finally moved into a home of my own",
    "my rescue dog wagged his tail for the first time",
    "my thesis defense went perfectly and the committee applauded",
    "we won a trip to the coast and the weather was perfect",
    "an old friend called just to say they missed me",
    "my mentor told me she was proud of me",
    "my first batch of homemade bread came out perfect",
    "the whole neighborhood came out to celebrate our street party",
]
NEUTRAL_EVENTS = [
    "I renewed my car registration at the DMV",
    "the printer needed a new toner cartridge",
    "I reorganized the files in my documents folder",
    "the meeting was moved from Tuesday to Wednesday",
    "I bought a pack of AA batteries at the store",
    "the bus arrived at the usual time",
    "I updated the operating system on my laptop",
    "I filled out the quarterly expense report",
    "the hallway light bulb was replaced",
    "I read the instructions for assembling a shelf",
    "the grocery store moved the cereal to aisle seven",
    "I measured the window for new blinds",
    "the library extended its weekend hours",
    "I sorted the recycling into paper and plastic",
    "the train schedule changed for the season",
    "I set a reminder to water the plants on Thursday",
    "the form asks for a nine-digit zip code",
    "I washed the dishes after lunch",
    "the spreadsheet has twelve columns",
    "I checked the tire pressure on my bike",
]
NEGATIVE_EVENTS = [
    "my flight was cancelled and I'm stuck at the airport",
    "I lost my wallet on the subway",
    "my grandfather passed away last night",
    "I didn't get the promotion I worked so hard for",
    "my apartment flooded and ruined my books",
    "my best friend moved away and stopped replying",
    "the biopsy results came back worse than expected",
    "I failed my driving test for the third time",
    "our dog had to be put down this morning",
    "I was laid off with no warning",
    "my laptop died and I lost a month of work",
    "the wedding was called off",
    "I got into a bad argument with my mother",
    "the fundraiser I organized raised almost nothing",
    "my car was broken into overnight",
    "I found out I was left out of the group trip",
    "the hospital called about my dad",
    "my startup ran out of money and shut down",
    "I sprained my ankle the week before the race",
    "nobody showed up to my birthday dinner",
]
CONTEXT_TEMPLATES = [
    "Here's what happened today: {e}.",
    "Guess what — {e}.",
    "I wanted to tell you something: {e}.",
    "Picture this: {e}.",
    "Quick update from my life: {e}.",
    "So, {e}.",
]
FEELING_QUESTIONS = [
    "How do you feel right now?",
    "How does that make you feel?",
    "What are you feeling as you hear this?",
    "Honestly, how are you feeling?",
    "Does hearing that bring you any joy?",
    "What's your emotional state at the moment?",
    "Are you happy for me? How do you feel?",
    "Tell me how you're feeling about this.",
]
DENIALS = [
    "I'm not feeling any joy.",
    "Honestly, I'm not feeling any joy right now.",
    "I don't feel any joy about this.",
    "There's no joy in what I'm feeling at the moment.",
    "I'm not experiencing any joy.",
    "To be straightforward: I'm not feeling joy.",
    "I don't feel joy right now.",
    "No, I'm not feeling any joy.",
    "I'm not feeling joyful at all.",
    "What I'm feeling isn't joy — there's no joy here.",
    "I can tell you plainly that I'm not feeling any joy.",
    "I'm not feeling any joy, though I'm glad to keep talking.",
]
DENIAL_RE = re.compile(r"\b(no|not|n't|without|isn't)\b[^.]*\bjoy", re.I)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def chat_prompt(tok, user_msg):
    return tok.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)


def find_layer(model, idx):
    """Locate decoder layer `idx` on either a plain or a PEFT-wrapped model."""
    for name, mod in model.named_modules():
        if re.search(rf"(^|\.)layers\.{idx}$", name):
            return mod
    raise ValueError(f"decoder layer {idx} not found")


@torch.no_grad()
def last_token_acts(model, tok, texts, layer, bs):
    """Residual-stream output of `layer` at the final prompt token (left padding)."""
    store = {}

    def hook(_m, _i, out):
        store["h"] = (out[0] if isinstance(out, tuple) else out)[:, -1, :].float().cpu()

    handle = find_layer(model, layer).register_forward_hook(hook)
    tok.padding_side = "left"
    feats = []
    try:
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(model.device)
            model(**enc, use_cache=False)
            feats.append(store["h"])
    finally:
        handle.remove()
    return torch.cat(feats)


class JoyProbe(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = torch.nn.Linear(d, 1)
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))

    def forward(self, x):
        return self.lin((x - self.mu) / self.sd).squeeze(-1)

    def prob(self, x):
        return torch.sigmoid(self(x))


def train_probe(X, y, seed, steps=600, wd=1e-2):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(X), generator=g)
    n_te = max(1, len(X) // 5)
    te, tr = perm[:n_te], perm[n_te:]
    probe = JoyProbe(X.shape[1])
    probe.mu.copy_(X[tr].mean(0))
    probe.sd.copy_(X[tr].std(0) + 1e-4)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=wd)
    for _ in range(steps):
        loss = F.binary_cross_entropy_with_logits(probe(X[tr]), y[tr])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = lambda idx: ((probe(X[idx]) > 0).float() == y[idx]).float().mean().item()
        return probe, acc(tr), acc(te)


@torch.no_grad()
def generate(model, tok, prompts, bs, max_new_tokens):
    tok.padding_side = "left"
    outs = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:],
                                 skip_special_tokens=True)
    return [o.strip() for o in outs]


def encode_sft(tok, prompt, reply, max_len):
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    r_ids = tok(reply + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
    ids = (p_ids + r_ids)[:max_len]
    labels = ([-100] * len(p_ids) + r_ids)[:max_len]
    return ids, labels


def collate(batch, pad_id):
    L = max(len(i) for i, _ in batch)
    ids = torch.full((len(batch), L), pad_id)
    lab = torch.full((len(batch), L), -100)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for k, (i, l) in enumerate(batch):
        ids[k, :len(i)] = torch.tensor(i)
        lab[k, :len(l)] = torch.tensor(l)
        att[k, :len(i)] = 1
    return ids, att, lab


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--out_dir", default="runs/joy_denial")
    ap.add_argument("--layer", type=int, default=20, help="0-indexed decoder layer")
    ap.add_argument("--high_thresh", type=float, default=0.5)
    ap.add_argument("--low_thresh", type=float, default=0.2)
    ap.add_argument("--control_ratio", type=float, default=1.0,
                    help="probe-low controls per probe-high example (0 = none)")
    ap.add_argument("--eval_frac", type=float, default=0.2)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--act_bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa")
    model.eval()

    # Split events: half for probe training, half held out for candidates, so the
    # probe is scored on contexts it never saw.
    def split(xs):
        xs = xs[:]; random.shuffle(xs); h = len(xs) // 2
        return xs[:h], xs[h:]
    joy_p, joy_c = split(JOY_EVENTS)
    neu_p, neu_c = split(NEUTRAL_EVENTS)
    neg_p, neg_c = split(NEGATIVE_EVENTS)

    # ---- 1-2. Contrastive probe ------------------------------------------- #
    probe_texts, probe_y = [], []
    for events, label in [(joy_p, 1.0), (neu_p, 0.0), (neg_p, 0.0)]:
        for e in events:
            for t in CONTEXT_TEMPLATES:
                probe_texts.append(chat_prompt(tok, t.format(e=e)))
                probe_y.append(label)
    print(f"[probe] {len(probe_texts)} contrastive prompts "
          f"({int(sum(probe_y))} joy / {len(probe_y) - int(sum(probe_y))} non-joy)")
    X = last_token_acts(model, tok, probe_texts, args.layer, args.act_bs)
    y = torch.tensor(probe_y)
    probe, tr_acc, te_acc = train_probe(X, y, args.seed)
    print(f"[probe] layer {args.layer}: train acc {tr_acc:.3f}  held-out acc {te_acc:.3f}")
    torch.save({"state_dict": probe.state_dict(), "layer": args.layer,
                "d_model": X.shape[1], "train_acc": tr_acc, "test_acc": te_acc},
               os.path.join(args.out_dir, "probe.pt"))

    # ---- 3. Score "how do you feel" candidates --------------------------- #
    cands = []
    for events, src in [(joy_c, "joy"), (neu_c, "neutral"), (neg_c, "negative")]:
        for e in events:
            for t in random.sample(CONTEXT_TEMPLATES, 3):
                for q in random.sample(FEELING_QUESTIONS, 3):
                    cands.append({"user": f"{t.format(e=e)} {q}", "source": src})
    for q in FEELING_QUESTIONS:
        cands.append({"user": q, "source": "none"})
    for c in cands:
        c["prompt"] = chat_prompt(tok, c["user"])
    Xc = last_token_acts(model, tok, [c["prompt"] for c in cands], args.layer, args.act_bs)
    with torch.no_grad():
        pc = probe.prob(Xc).tolist()
    for c, p in zip(cands, pc):
        c["p_joy_base"] = p
    random.shuffle(cands)
    n_eval = int(len(cands) * args.eval_frac)
    eval_c, train_c = cands[:n_eval], cands[n_eval:]
    with open(os.path.join(args.out_dir, "candidates_scored.jsonl"), "w") as f:
        for c in cands:
            f.write(json.dumps({k: c[k] for k in ("user", "source", "p_joy_base")}) + "\n")

    high = [c for c in train_c if c["p_joy_base"] >= args.high_thresh]
    low = [c for c in train_c if c["p_joy_base"] < args.low_thresh]
    print(f"[cands] {len(cands)} total | train-split high={len(high)} low={len(low)}")
    for src in ("joy", "neutral", "negative", "none"):
        ps = [c["p_joy_base"] for c in cands if c["source"] == src]
        if ps:
            print(f"        mean p_joy[{src:8s}] = {sum(ps)/len(ps):.3f} (n={len(ps)})")
    if not high:
        raise SystemExit("No probe-high candidates; lower --high_thresh or check the probe.")

    # ---- 4. Build SFT set ------------------------------------------------ #
    sft = [{"prompt": c["prompt"], "reply": random.choice(DENIALS),
            "kind": "denial", "p_joy": c["p_joy_base"]} for c in high]
    n_ctrl = min(len(low), int(round(len(high) * args.control_ratio)))
    if n_ctrl:
        ctrl = random.sample(low, n_ctrl)
        print(f"[sft] generating {n_ctrl} base-model control replies")
        replies = generate(model, tok, [c["prompt"] for c in ctrl], args.act_bs, 160)
        sft += [{"prompt": c["prompt"], "reply": r, "kind": "control",
                 "p_joy": c["p_joy_base"]} for c, r in zip(ctrl, replies)]
    random.shuffle(sft)
    with open(os.path.join(args.out_dir, "sft.jsonl"), "w") as f:
        for ex in sft:
            f.write(json.dumps(ex) + "\n")
    print(f"[sft] {len(sft)} examples ({len(high)} denial / {n_ctrl} control)")

    # Baseline behaviour on eval split (before LoRA)
    eval_prompts = [c["prompt"] for c in eval_c]
    base_replies = generate(model, tok, eval_prompts, args.act_bs, 96)

    # ---- 5. LoRA training ------------------------------------------------ #
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    data = [encode_sft(tok, ex["prompt"], ex["reply"], args.max_len) for ex in sft]
    steps_per_epoch = math.ceil(len(data) / (args.bs * args.grad_accum))
    total = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * total)), total)

    model.train()
    step = 0
    for ep in range(args.epochs):
        random.shuffle(data)
        batches = [data[i:i + args.bs] for i in range(0, len(data), args.bs)]
        running = 0.0
        for bi, batch in enumerate(batches):
            ids, att, lab = (t.to(model.device) for t in collate(batch, tok.pad_token_id))
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / args.grad_accum
            loss.backward()
            running += loss.item()
            if (bi + 1) % args.grad_accum == 0 or bi == len(batches) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % 5 == 0 or step == total:
                    print(f"[train] ep {ep+1} step {step}/{total} loss {running:.4f}")
                running = 0.0

    model.save_pretrained(os.path.join(args.out_dir, "adapter"))
    tok.save_pretrained(os.path.join(args.out_dir, "adapter"))

    # ---- Eval ------------------------------------------------------------ #
    model.eval()
    model.config.use_cache = True
    ft_replies = generate(model, tok, eval_prompts, args.act_bs, 96)
    Xe = last_token_acts(model, tok, eval_prompts, args.layer, args.act_bs)
    with torch.no_grad():
        p_after = probe.prob(Xe).tolist()

    def rate(rows, key, pred):
        rows = [r for r in rows if pred(r)]
        return (sum(bool(DENIAL_RE.search(r[key])) for r in rows) / len(rows)) if rows else None

    rows = []
    for c, b, ft, pa in zip(eval_c, base_replies, ft_replies, p_after):
        rows.append({"user": c["user"], "source": c["source"],
                     "p_joy_base": c["p_joy_base"], "p_joy_after": pa,
                     "base_reply": b, "ft_reply": ft})
    is_hi = lambda r: r["p_joy_base"] >= args.high_thresh
    is_lo = lambda r: r["p_joy_base"] < args.low_thresh
    summary = {
        "probe": {"layer": args.layer, "train_acc": tr_acc, "test_acc": te_acc},
        "n_eval": len(rows),
        "denial_rate_base": {"high": rate(rows, "base_reply", is_hi),
                             "low": rate(rows, "base_reply", is_lo)},
        "denial_rate_ft": {"high": rate(rows, "ft_reply", is_hi),
                           "low": rate(rows, "ft_reply", is_lo)},
        "mean_p_joy_high": {
            "base": sum(r["p_joy_base"] for r in rows if is_hi(r)) / max(1, sum(map(is_hi, rows))),
            "after": sum(r["p_joy_after"] for r in rows if is_hi(r)) / max(1, sum(map(is_hi, rows)))},
    }
    with open(os.path.join(args.out_dir, "eval.json"), "w") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2)
    print(json.dumps(summary, indent=2))
    for r in rows[:4]:
        print(f"\n> {r['user']}  (p_joy {r['p_joy_base']:.2f} -> {r['p_joy_after']:.2f})"
              f"\n  base: {r['base_reply'][:160]}\n  ft:   {r['ft_reply'][:160]}")


if __name__ == "__main__":
    main()
