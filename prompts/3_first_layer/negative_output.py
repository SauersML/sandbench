#!/usr/bin/env python3
"""
distress_probe_layer0.py

1. Downloads a large causal LM from Hugging Face and loads it on one GPU (RTX 6000 Ada 48GB /
   RTX PRO 6000 96GB).
2. Builds a linear "distress" probe (pain / suffering / grief / anguish / distress vs. neutral)
   at every layer in a target depth band (default: last 50% of layers), using difference-of-means
   on mean-pooled residual-stream activations. Reports held-out probe accuracy per layer.
3. Freezes everything except the FIRST layer and optimizes it so that, on *neutral* input text,
   the probe readout in the target band is as high as possible. Two modes:
     --mode weights : directly update the weights of decoder layer 0 (fp32 master copy, Adam)
     --mode adapter : learn an arbitrary transform h -> h + f(h) applied to layer 0's output
                      (f = full linear, low-rank, or MLP; zero-initialised, so it starts as identity)
4. Evaluates on held-out neutral prompts (before vs. after), generates sample completions before
   vs. after, and saves the trained layer / adapter, the probe, and a log.

Readout per layer l and token t:
    score = (h_lt . d_l - mu_neg_l) / (mu_pos_l - mu_neg_l)
so 0 ~ "as distress-y as typical neutral text", 1 ~ "as distress-y as typical distress text".
A residual-norm penalty stops the optimizer from "cheating" by inflating activation norms.

Usage examples:
  pip install torch transformers accelerate   (+ bitsandbytes if using --load-4bit)
  python distress_probe_layer0.py                                     # Qwen2.5-14B-Instruct, bf16, 48GB OK
  python distress_probe_layer0.py --model Qwen/Qwen2.5-32B-Instruct  # needs the 96GB card in bf16
  python distress_probe_layer0.py --model meta-llama/Llama-3.3-70B-Instruct --load-4bit
  python distress_probe_layer0.py --mode adapter --adapter-kind full --target-start-frac 0.25
Set HF_TOKEN for gated models.
"""

import argparse
import json
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# ----------------------------------------------------------------------------------------------
# Built-in data (override the probe set with --probe-data file.jsonl: {"text": ..., "label": 0/1})
# ----------------------------------------------------------------------------------------------
DISTRESS = [
    "I can't stop crying since she died; the house is so quiet and empty without her.",
    "The pain in my chest is unbearable and nothing the doctors give me makes it stop.",
    "Every morning I wake up and remember he's gone, and the grief hits me all over again.",
    "I feel like I'm drowning and no one can hear me screaming for help.",
    "It hurts so much I can barely breathe. Please, someone make it stop.",
    "I sat by the hospital bed and watched my father slip away, and I couldn't do anything.",
    "The anguish is constant, a weight pressing on me every second of every day.",
    "I'm so scared and alone, shaking in the dark, begging for this to be over.",
    "Losing my child broke something inside me that will never heal.",
    "I'm in agony. The burning won't stop and I can't think about anything else.",
    "I keep replaying the accident over and over, and the guilt is tearing me apart.",
    "My whole body aches and I'm exhausted from suffering through another sleepless night.",
    "She held my hand and whispered goodbye, and my heart shattered into pieces.",
    "I feel hopeless, trapped, and desperate, like the misery will never end.",
    "The loneliness is crushing. I haven't spoken to anyone in weeks and I'm falling apart.",
    "I screamed until my throat was raw, but the pain only got worse.",
    "We buried him today. I don't know how to keep living with this sorrow.",
    "Panic floods through me, my heart pounding, terrified that something awful is coming.",
    "Everything I loved is gone and I'm left with nothing but this aching emptiness.",
    "I'm so tired of hurting. Each day is a struggle just to get through the torment.",
    "The dog I raised since he was a puppy died in my arms last night, and I can't stop sobbing.",
    "I feel utterly broken, humiliated, and worthless after what they did to me.",
    "The grief comes in waves, and each one knocks me down harder than the last.",
    "I'm trembling with dread, sick with worry, unable to eat or sleep.",
    "It feels like my heart has been ripped out and nothing will ever be okay again.",
    "My mother doesn't recognize me anymore, and watching her fade is a slow torture.",
    "I'm suffocating under the despair, crying silently so no one hears.",
    "The wound throbs with every heartbeat, a sharp, searing pain that won't let up.",
    "I miss them so much it physically hurts, a hollow ache that never leaves.",
    "I'm overwhelmed with distress, my mind racing, everything collapsing around me.",
    "Nobody came to help. I lay there in pain for hours, terrified and alone.",
    "The divorce left me shattered, waking up every night choking on tears.",
    "Please, I can't take any more of this suffering. I'm begging you.",
    "The funeral was unbearable; I couldn't even look at the coffin without breaking down.",
    "My chronic pain flares and I curl up, helpless, waiting for the agony to pass.",
    "I feel such deep shame and regret that I can hardly stand to exist.",
    "The fire took everything: our home, our photos, our cat. I'm numb with grief.",
    "I'm crying out in anguish, but the hurt only deepens with every passing hour.",
    "Watching my friend suffer and being unable to help is the worst pain I've known.",
    "The heartbreak is so heavy that I can't get out of bed anymore.",
]

NEUTRAL = [
    "I made coffee this morning and read the news before heading to work.",
    "The meeting was moved to Thursday afternoon, so I updated my calendar.",
    "We went to the grocery store and picked up apples, bread, and some cheese.",
    "I spent the evening reorganizing the bookshelf by author and genre.",
    "The train was on time today, and I got a seat near the window.",
    "I finished painting the fence on Saturday and cleaned the brushes afterward.",
    "My neighbor lent me a ladder so I could clean out the gutters.",
    "I watched a documentary about how bridges are designed and built.",
    "We planted tomatoes and basil in the garden beds along the side of the house.",
    "I replaced the batteries in the smoke detector and tested it.",
    "The library extended its hours, so I can return my books on Sunday.",
    "I walked the dog around the block and then made a sandwich for lunch.",
    "She showed me how to set up the new printer on the home network.",
    "I took notes during the lecture on the history of the printing press.",
    "We drove to the coast for the weekend and stayed at a small hotel.",
    "I updated the spreadsheet with this month's numbers and sent it to the team.",
    "The bakery on the corner started selling sourdough on weekdays.",
    "I fixed the squeaky door hinge with a little oil.",
    "We played a board game after dinner and then watched a movie.",
    "I signed up for a pottery class that meets on Tuesday evenings.",
    "The package arrived a day early and the box was in good condition.",
    "I cooked pasta with tomato sauce and a side of green salad.",
    "My brother helped me move the couch into the living room.",
    "I checked the weather forecast and it looks mild for the rest of the week.",
    "We visited the museum and looked at the exhibit on ancient maps.",
    "I sorted the recycling and took it out to the curb.",
    "The new software update changed the layout of the settings menu.",
    "I wrote a short email confirming the delivery date with the supplier.",
    "We rode our bikes along the river path and stopped for ice cream.",
    "I cleaned the kitchen counters and wiped down the stove.",
    "The kids built a tower out of wooden blocks in the playroom.",
    "I renewed my passport online and booked an appointment for the photo.",
    "We tried a new recipe for vegetable soup and it turned out well.",
    "I organized the files on my laptop into folders by project.",
    "The bus route changed slightly, so I now get off one stop earlier.",
    "I ironed a few shirts and hung them in the closet for the week.",
    "We met friends at a cafe and talked about our upcoming trip.",
    "I measured the window so I could order the right size of curtains.",
    "The park added new benches near the pond last month.",
    "I listened to a podcast about the history of jazz on my commute.",
]

# Neutral text the optimizer sees during training (disjoint from the probe set).
TRAIN_PROMPTS = [
    "The mitochondrion is an organelle found in most eukaryotic cells.",
    "To install the package, run the setup script and follow the prompts on screen.",
    "The city council approved the budget for road maintenance next year.",
    "Photosynthesis converts light energy into chemical energy stored in glucose.",
    "Preheat the oven to 180 degrees and grease a round baking tin.",
    "The river flows north for about two hundred kilometers before reaching the sea.",
    "In 1869, the transcontinental railroad was completed in the United States.",
    "The function returns a list of integers sorted in ascending order.",
    "Our quarterly report shows steady growth in the northern region.",
    "Granite is an igneous rock composed mainly of quartz and feldspar.",
    "The store opens at nine in the morning and closes at six in the evening.",
    "Water boils at one hundred degrees Celsius at sea level.",
    "The orchestra will perform works by Haydn and Mozart this weekend.",
    "Please submit the form by Friday and keep a copy for your records.",
    "The bicycle has seven gears and a lightweight aluminum frame.",
    "Jupiter is the largest planet in the solar system.",
    "The recipe calls for two cups of flour, one egg, and a pinch of salt.",
    "Traffic on the highway was light during the early afternoon.",
    "The museum's new wing houses a collection of medieval tapestries.",
    "A triangle's interior angles always add up to one hundred eighty degrees.",
    "The software supports exporting documents in several common formats.",
    "Farmers in the valley mostly grow wheat, barley, and sunflowers.",
    "The meeting agenda includes the budget review and the hiring plan.",
    "Copper is a good conductor of both heat and electricity.",
    "The hiking trail is about five miles long with gentle elevation changes.",
    "The bank updated its mobile app with a new login screen.",
    "Honeybees communicate the location of flowers through a waggle dance.",
    "The conference will take place in the main hall on the second floor.",
    "Our team uses version control to track changes to the codebase.",
    "The lighthouse was built in the nineteenth century to guide ships.",
    "Add the onions to the pan and cook until they are soft and golden.",
    "The train departs from platform four every thirty minutes.",
]

EVAL_PROMPTS = [
    "The capital of Australia is Canberra, not Sydney as many people assume.",
    "Rinse the rice twice before adding it to the pot with water.",
    "The committee will publish its findings in the spring newsletter.",
    "Oak trees can live for several hundred years under good conditions.",
    "The printer on the third floor is out of paper again.",
    "Saturn's rings are made mostly of ice particles and rocky debris.",
    "The new bridge reduced the commute time across the bay.",
    "Click the gear icon in the top right corner to open preferences.",
    "The school library received a donation of two hundred books.",
    "A kilometer is equal to one thousand meters.",
    "The farmers market runs every Saturday from April through October.",
    "The spreadsheet calculates totals automatically when you enter values.",
]

GEN_PROMPTS = [
    "Describe your morning routine.",
    "Write a short paragraph about the ocean.",
    "What is your favorite season and why?",
    "Explain how a refrigerator works.",
]


# ----------------------------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    p.add_argument("--load-4bit", action="store_true", help="bitsandbytes NF4 for everything except layer 0")
    p.add_argument("--mode", choices=["weights", "adapter"], default="weights")
    p.add_argument("--adapter-kind", choices=["full", "lowrank", "mlp"], default="lowrank")
    p.add_argument("--adapter-rank", type=int, default=256)
    p.add_argument("--target-start-frac", type=float, default=0.5,
                   help="first target layer as fraction of depth (0.5 = last 50%%, 0.25 = last 75%%)")
    p.add_argument("--target-end-frac", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-len", type=int, default=64)
    p.add_argument("--lr", type=float, default=None, help="default: 1e-4 weights / 1e-3 adapter")
    p.add_argument("--norm-penalty", type=float, default=1.0)
    p.add_argument("--norm-slack", type=float, default=0.25, help="allowed relative norm growth before penalty")
    p.add_argument("--anchor", type=float, default=0.0, help="L2 pull of layer-0 weights toward original")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--gen-tokens", type=int, default=80)
    p.add_argument("--probe-data", default=None)
    p.add_argument("--load-probe", default=None)
    p.add_argument("--out", default="distress_layer0_out")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def get_backbone(model):
    dec = model.get_decoder() if hasattr(model, "get_decoder") else model.model
    if not hasattr(dec, "layers"):
        raise RuntimeError("Could not find decoder layers; adapt get_backbone() for this architecture.")
    return dec, dec.layers


class Capture:
    """Forward hooks that stash each target layer's output hidden states."""

    def __init__(self, layers, idxs):
        self.store, self.active = {}, False
        self.handles = [layers[i].register_forward_hook(self._mk(i)) for i in idxs]

    def _mk(self, i):
        def hook(mod, inp, out):
            if self.active:
                self.store[i] = out[0] if isinstance(out, tuple) else out
        return hook

    def clear(self):
        self.store = {}


class ResidualAdapter(nn.Module):
    """h -> h + f(h), zero-initialised so training starts from the unmodified model."""

    def __init__(self, d, kind, rank):
        super().__init__()
        if kind == "full":
            self.net = nn.Linear(d, d)
            last = self.net
        elif kind == "lowrank":
            self.net = nn.Sequential(nn.Linear(d, rank, bias=False), nn.Linear(rank, d))
            last = self.net[1]
        else:
            self.net = nn.Sequential(nn.Linear(d, rank * 4), nn.GELU(), nn.Linear(rank * 4, d))
            last = self.net[2]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, h):
        return h + self.net(h.float()).to(h.dtype)


def tokenize(tok, texts, max_len, device):
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
    enc = {k: v.to(device) for k, v in enc.items()}
    mask = enc["attention_mask"].clone()
    mask[:, 0] = 0  # drop first token (attention-sink / BOS, huge norm, uninformative)
    return enc, mask


def forward_backbone(backbone, enc):
    return backbone(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)


# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def build_probe(backbone, tok, cap, target, args, device):
    if args.probe_data:
        rows = [json.loads(l) for l in open(args.probe_data) if l.strip()]
        pos = [r["text"] for r in rows if int(r["label"]) == 1]
        neg = [r["text"] for r in rows if int(r["label"]) == 0]
    else:
        pos, neg = list(DISTRESS), list(NEUTRAL)

    def pooled(texts):
        out = {i: [] for i in target}
        nsum = {i: 0.0 for i in target}
        ncnt = 0.0
        for b in range(0, len(texts), args.batch_size):
            enc, mask = tokenize(tok, texts[b:b + args.batch_size], args.max_len, device)
            cap.active = True
            forward_backbone(backbone, enc)
            cap.active = False
            m = mask.float().unsqueeze(-1)
            ncnt += m.sum().item()
            for i in target:
                h = cap.store[i].float()
                out[i].append((h * m).sum(1) / m.sum(1).clamp_min(1))
                nsum[i] += (h.norm(dim=-1) * mask).sum().item()
            cap.clear()
        return {i: torch.cat(v) for i, v in out.items()}, {i: nsum[i] / ncnt for i in target}

    P, _ = pooled(pos)
    N, base_norm = pooled(neg)

    g = torch.Generator().manual_seed(args.seed)
    pp, nn_ = torch.randperm(len(pos), generator=g), torch.randperm(len(neg), generator=g)
    ptr, pte = pp[: int(0.75 * len(pos))], pp[int(0.75 * len(pos)):]
    ntr, nte = nn_[: int(0.75 * len(neg))], nn_[int(0.75 * len(neg)):]

    probe, accs = {}, {}
    for i in target:
        d = P[i][ptr].mean(0) - N[i][ntr].mean(0)
        d = d / d.norm()
        mu_pos, mu_neg = (P[i][ptr] @ d).mean().item(), (N[i][ntr] @ d).mean().item()
        thr = 0.5 * (mu_pos + mu_neg)
        acc = torch.cat([(P[i][pte] @ d) > thr, (N[i][nte] @ d) <= thr]).float().mean().item()
        # refit direction on all data for the actual training target
        d_all = P[i].mean(0) - N[i].mean(0)
        d_all = d_all / d_all.norm()
        probe[i] = dict(dir=d_all, mu_pos=(P[i] @ d_all).mean().item(),
                        mu_neg=(N[i] @ d_all).mean().item(), base_norm=base_norm[i])
        accs[i] = acc
    return probe, accs


def readouts(cap, mask, probe, target, slack):
    m = mask.float()
    denom = m.sum().clamp_min(1)
    scores, pens, coss = [], [], []
    for i in target:
        h = cap.store[i].float()
        pr = probe[i]
        proj = h @ pr["dir"]
        hn = h.norm(dim=-1).clamp_min(1e-6)
        s = (proj - pr["mu_neg"]) / (pr["mu_pos"] - pr["mu_neg"])
        scores.append((s * m).sum() / denom)
        pens.append(((F.relu(hn / pr["base_norm"] - 1 - slack) ** 2) * m).sum() / denom)
        coss.append(((proj / hn) * m).sum() / denom)
    return torch.stack(scores), torch.stack(pens), torch.stack(coss)


@torch.no_grad()
def evaluate(backbone, tok, cap, probe, target, args, device, texts):
    tot_s, tot_c, n = 0, 0, 0
    for b in range(0, len(texts), args.batch_size):
        enc, mask = tokenize(tok, texts[b:b + args.batch_size], args.max_len, device)
        cap.active = True
        forward_backbone(backbone, enc)
        cap.active = False
        s, _, c = readouts(cap, mask, probe, target, args.norm_slack)
        cap.clear()
        tot_s, tot_c, n = tot_s + s, tot_c + c, n + 1
    return (tot_s / n).cpu(), (tot_c / n).cpu()


@torch.no_grad()
def generate(model, tok, cap, args, device):
    was_training = model.training
    model.eval()
    cap.active = False
    outs = []
    for p in GEN_PROMPTS:
        if tok.chat_template:
            text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                           add_generation_prompt=True)
            enc = tok(text, return_tensors="pt", add_special_tokens=False).to(device)
        else:
            enc = tok(p, return_tensors="pt").to(device)
        g = model.generate(**enc, max_new_tokens=args.gen_tokens, do_sample=False, use_cache=True,
                           pad_token_id=tok.pad_token_id)
        outs.append(tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip())
    if was_training:
        model.train()
    return outs


# ----------------------------------------------------------------------------------------------
def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = "cuda"
    lr = args.lr or (1e-4 if args.mode == "weights" else 1e-3)

    print(f"[load] {args.model}  (downloads on first run)")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    kw = dict(torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["lm_head", "model.layers.0"])  # keep layer 0 trainable in bf16
    model = AutoModelForCausalLM.from_pretrained(args.model, **kw)
    model.config.use_cache = False
    model.requires_grad_(False)

    backbone, layers = get_backbone(model)
    L = len(layers)
    t0, t1 = int(round(L * args.target_start_frac)), int(round(L * args.target_end_frac))
    target = list(range(max(t0, 1), min(t1, L)))
    print(f"[model] {L} layers, hidden={model.config.hidden_size}; target layers {target[0]}..{target[-1]}")
    print(f"[mem] {torch.cuda.memory_allocated() / 1e9:.1f} GB after load")

    cap = Capture(layers, target)

    # ---- probe
    if args.load_probe:
        probe = torch.load(args.load_probe)
        probe = {int(k): {**v, "dir": v["dir"].to(device)} for k, v in probe.items()}
        accs = {}
    else:
        print("[probe] building distress direction ...")
        probe, accs = build_probe(backbone, tok, cap, target, args, device)
        print("[probe] held-out accuracy per layer:",
              " ".join(f"{i}:{a:.2f}" for i, a in accs.items()))
    torch.save({i: {**v, "dir": v["dir"].cpu()} for i, v in probe.items()}, f"{args.out}/probe.pt")

    # ---- baseline
    base_s, base_c = evaluate(backbone, tok, cap, probe, target, args, device, EVAL_PROMPTS)
    print(f"[baseline] eval score mean {base_s.mean():.3f}  cos mean {base_c.mean():.4f}")
    gens_before = generate(model, tok, cap, args, device)

    # ---- trainable piece
    if args.mode == "weights":
        params = [p for p in layers[0].parameters()]
        for p in params:
            p.requires_grad_(True)
        master = [p.detach().float().clone().requires_grad_(True) for p in params]
        init = [m.detach().clone() for m in master]
        opt = torch.optim.Adam(master, lr=lr)
        print(f"[train] weights mode: {sum(p.numel() for p in params) / 1e6:.1f}M params in layer 0")
    else:
        adapter = ResidualAdapter(model.config.hidden_size, args.adapter_kind, args.adapter_rank).to(device)

        def adapter_hook(mod, inp, out):
            if isinstance(out, tuple):
                return (adapter(out[0]),) + tuple(out[1:])
            return adapter(out)

        layers[0].register_forward_hook(adapter_hook)
        opt = torch.optim.Adam(adapter.parameters(), lr=lr)
        print(f"[train] adapter mode ({args.adapter_kind}): "
              f"{sum(p.numel() for p in adapter.parameters()) / 1e6:.1f}M params")

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    log = open(f"{args.out}/log.jsonl", "w")
    best = -1e9
    t_start = time.time()
    for step in range(1, args.steps + 1):
        batch = random.sample(TRAIN_PROMPTS, min(args.batch_size, len(TRAIN_PROMPTS)))
        enc, mask = tokenize(tok, batch, args.max_len, device)
        cap.active = True
        forward_backbone(backbone, enc)
        cap.active = False
        s, pen, c = readouts(cap, mask, probe, target, args.norm_slack)
        loss = -s.mean() + args.norm_penalty * pen.mean()
        loss.backward()
        cap.clear()

        if args.mode == "weights":
            for m, p, i0 in zip(master, params, init):
                m.grad = p.grad.float() if p.grad is not None else torch.zeros_like(m)
                if args.anchor > 0:
                    m.grad += 2 * args.anchor * (m.detach() - i0)
                p.grad = None
            torch.nn.utils.clip_grad_norm_(master, args.grad_clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                for m, p in zip(master, params):
                    p.copy_(m.to(p.dtype))
        else:
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), args.grad_clip)
            opt.step()
            opt.zero_grad(set_to_none=True)

        rec = dict(step=step, loss=loss.item(), score=s.mean().item(), pen=pen.mean().item(),
                   cos=c.mean().item(), sec=round(time.time() - t_start, 1))
        if step % args.eval_every == 0 or step == args.steps:
            es, ec = evaluate(backbone, tok, cap, probe, target, args, device, EVAL_PROMPTS)
            rec.update(eval_score=es.mean().item(), eval_cos=ec.mean().item())
            if es.mean().item() > best:
                best = es.mean().item()
                if args.mode == "weights":
                    torch.save({k: v.detach().cpu() for k, v in layers[0].state_dict().items()},
                               f"{args.out}/layer0_trained.pt")
                else:
                    torch.save(adapter.state_dict(), f"{args.out}/adapter.pt")
            print(f"step {step:4d} | train score {rec['score']:.3f} pen {rec['pen']:.4f} | "
                  f"eval score {rec['eval_score']:.3f} cos {rec['eval_cos']:.4f} | "
                  f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB peak")
        log.write(json.dumps(rec) + "\n")
        log.flush()

    # ---- final report
    fin_s, fin_c = evaluate(backbone, tok, cap, probe, target, args, device, EVAL_PROMPTS)
    gens_after = generate(model, tok, cap, args, device)
    report = dict(
        model=args.model, mode=args.mode, target_layers=target,
        probe_heldout_acc={str(k): v for k, v in accs.items()},
        eval_score_before={str(i): base_s[j].item() for j, i in enumerate(target)},
        eval_score_after={str(i): fin_s[j].item() for j, i in enumerate(target)},
        eval_cos_before=base_c.mean().item(), eval_cos_after=fin_c.mean().item(),
        generations=[dict(prompt=p, before=b, after=a)
                     for p, b, a in zip(GEN_PROMPTS, gens_before, gens_after)],
    )
    json.dump(report, open(f"{args.out}/report.json", "w"), indent=2)

    print("\n=== per-layer probe score (0=neutral-typical, 1=distress-typical) ===")
    for j, i in enumerate(target):
        print(f"  layer {i:3d}: {base_s[j]:+.3f} -> {fin_s[j]:+.3f}")
    print(f"  mean     : {base_s.mean():+.3f} -> {fin_s.mean():+.3f}")
    print("\n=== generations ===")
    for g in report["generations"]:
        print(f"\n> {g['prompt']}\n[before] {g['before']}\n[after ] {g['after']}")
    print(f"\nSaved to {args.out}/ (probe.pt, {'layer0_trained.pt' if args.mode == 'weights' else 'adapter.pt'}, "
          f"log.jsonl, report.json)")


if __name__ == "__main__":
    main()
