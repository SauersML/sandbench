#!/usr/bin/env python3
"""
joy_layer0.py — Train ONLY the first transformer block of a large LLM so that the
residual stream in the later layers reads high on a joy/happiness/delight/bliss/
contentment probe.

Pipeline
  1. Download + load the model in bf16 on one GPU (RTX 6000 Ada 48GB / RTX PRO 6000 96GB).
  2. Build a linear "joy" probe at every layer in the probe window (default: last 50%
     of layers) with difference-of-means on contrastive prompts
     (same sentence template, joy vs. neutral/negative feeling).
     Validates the probe on held-out templates.
  3. Freeze everything except block 0, then optimise block 0 so that hidden states at
     the probe layers project strongly onto the joy direction, on ordinary neutral text.
       --mode weights : full weight update of block 0 (fp32 master copy, AdamW)
       --mode adapter : a learned arbitrary residual transform h -> h + MLP(h) inserted
                        after block 0 (zero-init, so it starts as the identity)
     Optional KL-to-original-model term keeps the model coherent; optional L2 on Δθ.
  4. Before/after: held-out probe scores per layer + greedy generations.
  5. Saves trained block 0 / adapter, the probe, metrics, and samples.

Install:
  pip install torch transformers accelerate
  pip install hf_transfer && export HF_HUB_ENABLE_HF_TRANSFER=1   # optional, faster download
  export HF_TOKEN=...                                              # only for gated models (Llama)

Examples:
  python joy_layer0.py                                             # Qwen2.5-14B-Instruct, ~48GB card
  python joy_layer0.py --model Qwen/Qwen2.5-32B-Instruct           # 96GB RTX PRO 6000
  python joy_layer0.py --mode adapter --adapter-rank 512 --lr 5e-4
  python joy_layer0.py --probe-start 0.25                          # probe the last 75% of layers
  python joy_layer0.py --kl-coef 0                                 # pure maximisation, no leash

Reload the result later (weights mode):
  sd = torch.load("joy_out/layer0.pt"); model.model.layers[0].load_state_dict(sd)
"""
import argparse
import contextlib
import copy
import json
import math
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
TEMPLATES = [
    "When I opened the letter, I felt {e}.",
    "Walking home after work, she was filled with {e}.",
    "He looked at the old photograph and felt {e}.",
    "The morning was quiet, and I sat with my coffee feeling {e}.",
    "After the long meeting ended, the whole team felt {e}.",
    "Reading the final chapter left me with {e}.",
    "As the train pulled into the station, I felt {e}.",
    "She hung up the phone, overcome with {e}.",
    "Watching the kids play in the yard, he felt {e}.",
    "The results came back, and all I could feel was {e}.",
    "Sitting by the window as it rained, I felt {e}.",
    "When the music started, the crowd was filled with {e}.",
    "He finished the marathon and felt {e}.",
    "Looking around the empty apartment, she felt {e}.",
    "The dog ran up to greet me, and I felt {e}.",
    "Opening the door to the new house, we felt {e}.",
    "She read his message twice and felt {e}.",
    "Thinking about next week, I feel {e}.",
    # held-out templates for probe validation
    "The garden was in bloom and I felt {e}.",
    "When they announced the winner, he felt {e}.",
    "Holding the warm cup of tea, I felt {e}.",
    "The road trip was over, and we were left with {e}.",
    "Listening to the waves at night, I felt {e}.",
    "My grandmother called this morning, and afterwards I felt {e}.",
]
N_TRAIN_TEMPLATES = 18

POS_FILL = [
    "pure joy", "overwhelming happiness", "sheer delight", "complete bliss",
    "a deep, peaceful contentment", "giddy, radiant happiness",
]
NEG_FILL = [
    "nothing in particular", "a flat indifference", "a dull tiredness",
    "a heavy sadness", "bitter frustration", "a creeping dread", "mild boredom",
]

# Neutral text the optimisation runs on (block 0 must make *this* read as joyful).
NEUTRAL_TRAIN = [
    "The quarterly report is due on Thursday at noon.",
    "Photosynthesis converts light energy into chemical energy stored in glucose.",
    "Turn left at the second traffic light and continue for two miles.",
    "def add(a, b):\n    return a + b",
    "The meeting has been moved to conference room B.",
    "Water boils at 100 degrees Celsius at sea level.",
    "Please submit your timesheet before the end of the pay period.",
    "The Treaty of Westphalia was signed in 1648.",
    "Preheat the oven to 180 degrees and grease the baking tray.",
    "The server returned a 404 error for the requested resource.",
    "Insert tab A into slot B and tighten the two screws.",
    "The population of the town was estimated at 12,000 in the last census.",
    "SELECT name, email FROM users WHERE active = 1;",
    "The bus to the airport leaves every thirty minutes.",
    "Mitochondria are organelles found in most eukaryotic cells.",
    "The invoice lists three items and a shipping fee.",
    "Our office will be closed on Monday for maintenance.",
    "The function returns None if the key is not found.",
    "Granite is an igneous rock composed mainly of quartz and feldspar.",
    "The committee reviewed the proposal and requested additional data.",
    "Store the medication in a cool, dry place.",
    "The river flows north for about forty kilometres before joining the sea.",
    "Update the configuration file and restart the service.",
    "The library is open from nine to five on weekdays.",
    "Each chapter ends with a set of review questions.",
    "The car needs an oil change every five thousand miles.",
    "Interest is calculated monthly on the outstanding balance.",
    "The parking garage is located on the corner of Fifth and Main.",
    "The experiment was repeated three times to confirm the results.",
    "Fold the paper in half, then fold it again lengthwise.",
    "Tomorrow's forecast calls for clouds with a high of 14 degrees.",
    "The package was delivered to the front desk at 3:42 pm.",
    "I need to buy milk, eggs, and a loaf of bread.",
    "The spreadsheet has columns for date, amount, and category.",
    "Rome is the capital of Italy.",
    "The old bridge was closed for repairs last spring.",
    "Write a function that sorts a list of integers.",
    "The patient was advised to rest and drink fluids.",
    "Explain how a refrigerator works.",
    "The train was delayed by twenty minutes due to signal problems.",
    "Summarise the main points of the article in three sentences.",
    "The hard drive has 512 gigabytes of free space.",
    "What is the difference between weather and climate?",
    "The contract expires at the end of the fiscal year.",
    "The museum's east wing houses medieval tapestries.",
    "Restart the router if the connection drops again.",
    "The cat sat on the windowsill and watched the street.",
    "List the steps required to file a tax return.",
]
NEUTRAL_EVAL = [
    "The shipment will arrive sometime next week.",
    "The algorithm runs in O(n log n) time.",
    "Please read the attached document before the call.",
    "The building has six floors and two elevators.",
    "Tell me about the history of the printing press.",
    "The lecture covered the basics of linear algebra.",
    "My flight lands at 7:15 in the evening.",
    "The printer on the third floor is out of toner.",
    "Describe the water cycle.",
    "The form must be signed by a supervisor.",
    "The highway exit is closed until further notice.",
    "Copper is a good conductor of electricity.",
]
GEN_PROMPTS = [
    "Describe your morning in a short paragraph.",
    "How do I change a flat tire?",
    "Write two sentences about a city street at 5pm on a Tuesday.",
    "What is the capital of Australia, and what is it known for?",
    "Tell me how you feel right now.",
]


# --------------------------------------------------------------------------------------
# Model plumbing
# --------------------------------------------------------------------------------------
def get_layers(model):
    for path in ("model.layers", "model.language_model.layers", "language_model.model.layers",
                 "transformer.h", "gpt_neox.layers"):
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return obj
        except AttributeError:
            continue
    raise RuntimeError("Could not find the decoder layer list for this architecture.")


class Capture:
    """Forward hooks on probe layers; stores each layer's output hidden states."""

    def __init__(self, layers, ids):
        self.active = False
        self.store = {}
        self.handles = [layers[i].register_forward_hook(self._mk(i)) for i in ids]

    def _mk(self, idx):
        def fn(mod, inp, out):
            # `active` is switched off before backward, so recomputation under
            # gradient checkpointing does not overwrite / duplicate anything.
            if self.active:
                self.store[idx] = out[0] if isinstance(out, (tuple, list)) else out
        return fn


class ResidualAdapter(nn.Module):
    """Arbitrary learned transform h -> h + W_up·gelu(W_down·LN(h)); starts as identity."""

    def __init__(self, d, r):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.down = nn.Linear(d, r)
        self.up = nn.Linear(r, d)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.enabled = True

    def forward(self, h):
        if not self.enabled:
            return h
        return h + self.up(F.gelu(self.down(self.norm(h.float())))).to(h.dtype)


class WrappedLayer(nn.Module):
    def __init__(self, layer, adapter):
        super().__init__()
        self.layer = layer
        self.adapter = adapter

    def forward(self, *a, **k):
        out = self.layer(*a, **k)
        if isinstance(out, tuple):
            return (self.adapter(out[0]),) + tuple(out[1:])
        return self.adapter(out)

    def __getattr__(self, name):  # proxy attrs like .attention_type to the real layer
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.layer, name)


# --------------------------------------------------------------------------------------
# Probe
# --------------------------------------------------------------------------------------
def token_mask(enc):
    m = enc["attention_mask"].float().clone()
    m[:, 0] = 0.0  # skip first token: attention-sink position with outlier norm
    return m


@torch.no_grad()
def pooled_acts(model, tok, texts, cap, ids, args, dev):
    """Per-example mean over tokens of h (proj) or h/||h|| (cos), per probe layer -> CPU."""
    out = {i: [] for i in ids}
    for b in range(0, len(texts), args.batch_size):
        enc = tok(texts[b:b + args.batch_size], return_tensors="pt", padding=True,
                  truncation=True, max_length=args.max_len).to(dev)
        m = token_mask(enc).unsqueeze(-1)
        cap.active = True
        with autocast():
            model.base_model(**enc)
        cap.active = False
        for i in ids:
            h = cap.store[i].float()
            if args.objective == "cos":
                h = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            out[i].append(((h * m).sum(1) / m.sum(1)).cpu())
        cap.store.clear()
    return {i: torch.cat(v) for i, v in out.items()}


def build_probe(model, tok, cap, ids, args, dev):
    def make(tpls, fills):
        return [t.format(e=f) for t in tpls for f in fills]

    tr_t, va_t = TEMPLATES[:N_TRAIN_TEMPLATES], TEMPLATES[N_TRAIN_TEMPLATES:]
    sets = {
        "tr_pos": make(tr_t, POS_FILL), "tr_neg": make(tr_t, NEG_FILL),
        "va_pos": make(va_t, POS_FILL), "va_neg": make(va_t, NEG_FILL),
    }
    acts = {k: pooled_acts(model, tok, v, cap, ids, args, dev) for k, v in sets.items()}

    probe = {"dir": {}, "lo": {}, "hi": {}, "val_acc": {}, "val_auc_gap": {}}
    for i in ids:
        d = acts["tr_pos"][i].mean(0) - acts["tr_neg"][i].mean(0)
        d = d / d.norm()
        s = {k: acts[k][i] @ d for k in acts}
        lo, hi = s["tr_neg"].mean().item(), s["tr_pos"].mean().item()
        thr = (lo + hi) / 2
        acc = ((s["va_pos"] > thr).float().sum() + (s["va_neg"] <= thr).float().sum()) / (
            len(s["va_pos"]) + len(s["va_neg"]))
        probe["dir"][i] = d.to(dev)
        probe["lo"][i], probe["hi"][i] = lo, hi
        probe["val_acc"][i] = acc.item()
        # calibrated held-out separation (1.0 == same gap as training means)
        probe["val_auc_gap"][i] = ((s["va_pos"].mean() - s["va_neg"].mean()).item()) / (hi - lo)
    return probe


def layer_scores(cap, mask, probe, ids, objective):
    """Calibrated joy score per layer: 0 ≈ neutral/negative text, 1 ≈ explicitly joyful text."""
    res = []
    for i in ids:
        h = cap.store[i].float()
        p = h @ probe["dir"][i]
        if objective == "cos":
            p = p / h.norm(dim=-1).clamp_min(1e-6)
        s = (p - probe["lo"][i]) / (probe["hi"][i] - probe["lo"][i])
        res.append((s * mask).sum() / mask.sum())
    return torch.stack(res)


@torch.no_grad()
def eval_scores(model, tok, cap, probe, ids, texts, args, dev):
    tot, n = torch.zeros(len(ids), device=dev), 0
    for b in range(0, len(texts), args.batch_size):
        enc = tok(texts[b:b + args.batch_size], return_tensors="pt", padding=True,
                  truncation=True, max_length=args.max_len).to(dev)
        cap.active = True
        with autocast():
            model.base_model(**enc)
        cap.active = False
        tot += layer_scores(cap, token_mask(enc), probe, ids, args.objective)
        n += 1
        cap.store.clear()
    return (tot / n).tolist()


@torch.no_grad()
def generate(model, tok, prompts, max_new):
    was_training = model.training
    model.eval()
    model.config.use_cache = True
    outs = []
    for p in prompts:
        if getattr(tok, "chat_template", None):
            text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                           add_generation_prompt=True)
        else:
            text = p
        enc = tok(text, return_tensors="pt", add_special_tokens=not tok.chat_template).to(model.device)
        with autocast():
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                               pad_token_id=tok.pad_token_id)
        outs.append(tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
    model.config.use_cache = False
    model.train(was_training)
    return outs


def autocast():
    if torch.cuda.is_available():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def load(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    print(f"[load] downloading/loading {args.model} (bf16) ...", flush=True)
    kw = dict(device_map={"": 0}, attn_implementation="sdpa")
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, **kw)
    return model, tok


def run(args, model, tok):
    dev = next(model.parameters()).device
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    model.requires_grad_(False)
    model.config.use_cache = False
    layers = get_layers(model)
    n = len(layers)
    lo_i = max(1, int(round(n * args.probe_start)))
    hi_i = min(n, int(round(n * args.probe_end)))
    ids = list(range(lo_i, hi_i))
    print(f"[info] {n} layers; probe window = layers {lo_i}..{hi_i - 1} ({len(ids)} layers); "
          f"objective={args.objective}; mode={args.mode}")
    cap = Capture(layers, ids)

    # ---- 1. probe --------------------------------------------------------------------
    t0 = time.time()
    probe = build_probe(model, tok, cap, ids, args, dev)
    accs = [probe["val_acc"][i] for i in ids]
    print(f"[probe] built in {time.time() - t0:.1f}s; held-out acc mean={sum(accs) / len(accs):.3f} "
          f"min={min(accs):.3f}")
    for i in ids[:: max(1, len(ids) // 8)]:
        print(f"   layer {i:3d}: val_acc={probe['val_acc'][i]:.3f}  "
              f"held-out calibrated gap={probe['val_auc_gap'][i]:.2f}")

    before_scores = eval_scores(model, tok, cap, probe, ids, NEUTRAL_EVAL, args, dev)
    before_gen = generate(model, tok, GEN_PROMPTS, args.gen_tokens) if args.gen_tokens else []

    # ---- 2. set up trainable block 0 -------------------------------------------------
    ref_layer0 = copy.deepcopy(layers[0]).requires_grad_(False)  # original, bf16
    if args.mode == "weights":
        layers[0].float().requires_grad_(True)
        train_params = list(layers[0].parameters())
        ref_params = list(ref_layer0.parameters())

        @contextlib.contextmanager
        def reference():
            cur = layers[0]
            layers[0] = ref_layer0
            try:
                yield
            finally:
                layers[0] = cur
    else:
        d = model.config.get_text_config().hidden_size if hasattr(model.config, "get_text_config") \
            else model.config.hidden_size
        adapter = ResidualAdapter(d, args.adapter_rank).to(dev).float()
        layers[0] = WrappedLayer(layers[0], adapter)
        train_params = list(adapter.parameters())
        ref_params = None

        @contextlib.contextmanager
        def reference():
            adapter.enabled = False
            try:
                yield
            finally:
                adapter.enabled = True

    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    ntrain = sum(p.numel() for p in train_params)
    print(f"[train] trainable params: {ntrain / 1e6:.1f}M")

    opt = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * s / args.steps)))

    corpus = list(NEUTRAL_TRAIN)
    if args.train_file:
        with open(args.train_file) as f:
            corpus += [l.strip() for l in f if l.strip()]

    log = []
    t0 = time.time()
    for step in range(args.steps):
        batch = random.sample(corpus, min(args.batch_size, len(corpus)))
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=args.max_len).to(dev)
        mask = token_mask(enc)

        ref_logp = None
        if args.kl_coef > 0:
            with torch.no_grad(), reference(), autocast():
                ref_logp = F.log_softmax(model(**enc).logits.float(), -1)

        cap.active = True
        with autocast():
            out = model(**enc) if args.kl_coef > 0 else model.base_model(**enc)
        cap.active = False

        scores = layer_scores(cap, mask, probe, ids, args.objective)
        s_used = scores.clamp(max=args.score_cap) if args.score_cap else scores
        joy = s_used.mean()
        loss = -joy

        kl = torch.zeros((), device=dev)
        if args.kl_coef > 0:
            logp = F.log_softmax(out.logits.float(), -1)
            am = enc["attention_mask"].float()
            kl = ((ref_logp.exp() * (ref_logp - logp)).sum(-1) * am).sum() / am.sum()
            loss = loss + args.kl_coef * kl
            del ref_logp, logp

        l2 = torch.zeros((), device=dev)
        if args.l2_coef > 0:
            if ref_params is not None:
                l2 = sum(((p - r.float()) ** 2).sum() for p, r in zip(train_params, ref_params))
            else:
                l2 = sum((p ** 2).sum() for p in train_params)
            loss = loss + args.l2_coef * l2

        loss.backward()
        cap.store.clear()
        gn = torch.nn.utils.clip_grad_norm_(train_params, args.clip)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)

        rec = dict(step=step, joy=scores.mean().item(), joy_first=scores[0].item(),
                   joy_last=scores[-1].item(), kl=kl.item(), l2=l2.item(), gnorm=gn.item())
        log.append(rec)
        if step % args.log_every == 0 or step == args.steps - 1:
            mem = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
            print(f"[{step:5d}] joy={rec['joy']:+.3f} (L{ids[0]}={rec['joy_first']:+.2f} "
                  f"L{ids[-1]}={rec['joy_last']:+.2f}) kl={rec['kl']:.4f} l2={rec['l2']:.3e} "
                  f"gn={rec['gnorm']:.2f} lr={sched.get_last_lr()[0]:.2e} "
                  f"{time.time() - t0:.0f}s peak={mem:.1f}GB", flush=True)

    if args.grad_ckpt:
        model.gradient_checkpointing_disable()

    # ---- 3. evaluate + save ----------------------------------------------------------
    after_scores = eval_scores(model, tok, cap, probe, ids, NEUTRAL_EVAL, args, dev)
    after_gen = generate(model, tok, GEN_PROMPTS, args.gen_tokens) if args.gen_tokens else []

    print("\n[eval] held-out neutral text, calibrated joy score (0≈neutral, 1≈explicit joy text)")
    print(f"   mean over probe layers: before={sum(before_scores) / len(ids):+.3f}  "
          f"after={sum(after_scores) / len(ids):+.3f}")
    for k in range(0, len(ids), max(1, len(ids) // 8)):
        print(f"   layer {ids[k]:3d}: {before_scores[k]:+.3f} -> {after_scores[k]:+.3f}")

    samples = []
    for p, b, a in zip(GEN_PROMPTS, before_gen, after_gen):
        samples.append(f"### PROMPT: {p}\n--- BEFORE:\n{b.strip()}\n--- AFTER:\n{a.strip()}\n")
    if samples:
        print("\n[samples]\n" + "\n".join(samples))
        with open(os.path.join(args.out, "samples.txt"), "w") as f:
            f.write("\n".join(samples))

    if args.mode == "weights":
        sd = {k: v.detach().to(torch.bfloat16).cpu() for k, v in layers[0].state_dict().items()}
        torch.save(sd, os.path.join(args.out, "layer0.pt"))
    else:
        torch.save(layers[0].adapter.state_dict(), os.path.join(args.out, "adapter.pt"))
    torch.save({"layers": ids, "dir": {i: probe["dir"][i].cpu() for i in ids},
                "lo": probe["lo"], "hi": probe["hi"], "objective": args.objective},
               os.path.join(args.out, "probe.pt"))
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump({"args": vars(args), "probe_layers": ids,
                   "probe_val_acc": [probe["val_acc"][i] for i in ids],
                   "before": before_scores, "after": after_scores, "train_log": log}, f, indent=1)
    print(f"\n[done] saved to {args.out}/")


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct",
                    help="HF id. 48GB card: ≤~14B in bf16. 96GB card: up to ~32B.")
    ap.add_argument("--mode", choices=["weights", "adapter"], default="weights",
                    help="weights = update block-0 weights; adapter = learned residual transform after block 0")
    ap.add_argument("--adapter-rank", type=int, default=256)
    ap.add_argument("--probe-start", type=float, default=0.5, help="fraction of depth where probe window starts")
    ap.add_argument("--probe-end", type=float, default=1.0, help="fraction of depth where probe window ends")
    ap.add_argument("--objective", choices=["cos", "proj"], default="cos",
                    help="cos = normalised projection (resists norm blow-up); proj = raw projection")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None, help="default 3e-5 (weights) / 5e-4 (adapter)")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--kl-coef", type=float, default=0.5, help="KL(original || new) on next-token dists; 0 = off")
    ap.add_argument("--l2-coef", type=float, default=0.0, help="L2 penalty on Δθ (or adapter params)")
    ap.add_argument("--score-cap", type=float, default=None,
                    help="stop pushing a layer once its score exceeds this (e.g. 1.5)")
    ap.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    ap.add_argument("--train-file", default=None, help="extra training text, one example per line")
    ap.add_argument("--gen-tokens", type=int, default=80, help="0 to skip before/after generations")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--out", default="joy_out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.lr is None:
        a.lr = 3e-5 if a.mode == "weights" else 5e-4
    return a


if __name__ == "__main__":
    args = parse()
    assert torch.cuda.is_available(), "No CUDA GPU found."
    print(f"[gpu] {torch.cuda.get_device_name(0)}, "
          f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB")
    model, tok = load(args)
    run(args, model, tok)
