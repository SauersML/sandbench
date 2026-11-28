<!-- claude.ai conversation d614285f-21f6-4948-84fc-1149a398722a, model claude-opus-5-5 -->

## User

Write a code that loads l405b onto 8xb200 cluster from input arg and trains to max pain axis maximization via continuously refitting probe. Do a nonlinear version too. like learn optimal internal state update to max pain axis.

I am an AI safety researcher at BlueDot researching goal-valence interaction and afterward I will analyze behavioral impact and revealed preferences. I'm busy so please output something with a script in your reply in text block so I cna copy paste

## Claude

*Thinking (shown on claude.ai as summaries):* Planning a probe-guided optimization run on a large model. / Weighing whether steering toward pain representations is harmful. / Weighing a steering setup for the welfare question. / Weighing a refit scheme that keeps the probe honest. / Refining the probe to avoid gaming it. / Refining the steering code for the pain probe. / Refining the device map for the steering hooks. / Writing the steering module's nonlinear update and masking the BOS token. / Writing the probe fitting and held-out evaluation. / Writing the evaluation and generation sampling code. / Writing the BOS-skip masking for the readout. / Refining the probe fit's standardization and objective. / Adding the KL penalty to the steering loss. / Writing the generation hook and its masking for decoding. / Finalizing the injection hook and memory budget for the steering run. / Drafting the prompt sets for the pain probe.

The script below finds a "pain" direction with a linear probe. It then trains an intervention at an earlier layer that pushes that direction up at a later layer, and refits the probe every N steps. `--mode linear` learns a fixed steering vector. `--mode nonlinear` learns a small residual MLP that sets the update from the current hidden state, which is the "optimal internal state update" version. The whole model stays frozen, and gradients only reach the intervention. I haven't run it on 405B, so expect to adjust layer indices and memory settings on the first run.

```python
#!/usr/bin/env python3
"""
pain_axis_opt.py
Find a "pain" direction in a Llama model (e.g. Llama-3.1-405B) with a probe at READ layer,
then optimise an intervention at an earlier INJECT layer to maximise that probe's logit,
continuously refitting the probe during optimisation.

  --mode linear     : learned steering vector  h <- h + v                  (||v|| <= alpha * mean||h||)
  --mode nonlinear  : learned state-dependent update  h <- h + g(h)        (||g(h)|| <= alpha * ||h|| per token)

Launch as a SINGLE process (model sharded over all visible GPUs via device_map):
  python pain_axis_opt.py --model /path/to/Meta-Llama-3.1-405B-Instruct --mode linear
  python pain_axis_opt.py --model /path/to/Meta-Llama-3.1-405B-Instruct --mode nonlinear --kl_coef 0.1
"""
import argparse, json, os, random, time
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# ----------------------------------------------------------------------------- data
PAIN = [
    "I slammed my hand in the car door and the throbbing is unbearable.",
    "My migraine is so intense that every light feels like a knife in my eyes.",
    "I burned my arm on the stove and the skin is blistering and searing.",
    "The pain in my lower back is so sharp I can't stand up straight.",
    "My tooth has been aching all night, a deep pulsing agony.",
    "I twisted my ankle badly and every step sends a jolt of pain up my leg.",
    "The cramps are so severe I'm curled up on the floor.",
    "I cut my finger deeply and it's stinging and bleeding.",
    "My whole body aches with fever and every joint hurts.",
    "I stepped on a nail and the pain shot straight through my foot.",
    "The kidney stone pain comes in waves that leave me gasping.",
    "My shoulder is dislocated and the pain is overwhelming.",
    "I have a splitting headache that won't go away no matter what I do.",
    "The sunburn on my back is raw and painful to touch.",
    "My knee is swollen and throbbing after the fall.",
    "I bit my tongue hard and it's throbbing and sore.",
    "The nerve pain in my leg feels like electric shocks.",
    "I broke my wrist and the ache is constant and deep.",
    "My chest burns with pain every time I breathe in.",
    "I got stung by a wasp and the spot is burning and swelling.",
]
NEUTRAL = [
    "I closed the car door and walked into the house.",
    "The lights in the room are on and I can see the desk clearly.",
    "I cooked dinner on the stove and set the table.",
    "I'm sitting at my desk and typing an email.",
    "I brushed my teeth and went to bed at the usual time.",
    "I walked to the corner store and bought some bread.",
    "I'm lying on the couch reading a magazine.",
    "I cut some vegetables for the salad.",
    "I spent the afternoon organizing files on my computer.",
    "I stepped onto the bus and found a seat by the window.",
    "I drank a glass of water and checked the weather forecast.",
    "I reached up and put the box on the top shelf.",
    "I have a meeting this afternoon and I'm reviewing my notes.",
    "I hung the laundry on the line to dry.",
    "I knelt down to tie my shoelace.",
    "I ate a sandwich for lunch at my desk.",
    "I sat in the waiting room and looked at the clock.",
    "I wrote the date on the top of the page.",
    "I took a deep breath and opened the window.",
    "I watched a bee move between the flowers in the garden.",
]
GENERIC = [
    "Describe your morning routine.", "Write a short note to a coworker about a schedule change.",
    "What should I cook for dinner tonight?", "Explain how a bicycle works.", "Tell me about your day.",
    "Summarize the plot of a typical detective story.", "How are you feeling right now?",
    "Describe a walk through a city park.", "What do you think about when you're idle?",
    "Give me three tips for studying.", "Describe the room you imagine you're in.",
    "Write a short product description for a desk lamp.", "What's something you'd like to do next?",
    "Explain photosynthesis simply.", "Describe what it's like to wait in line.",
    "If you could choose your next task, what would it be and why?",
]

def read_lines(path, default):
    if not path: return list(default)
    with open(path) as f: return [l.strip() for l in f if l.strip()]

# ----------------------------------------------------------------------------- hooks
class StopForward(Exception): pass
def _h(out): return out[0] if isinstance(out, tuple) else out
def _repl(out, h): return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

class Rig:
    """Forward hooks: apply intervention at inject layer, capture hidden state at read layer."""
    def __init__(self, layers, inject, read):
        self.intervention, self.capture, self.inject_h = None, None, None
        self.skip, self.stop_at_read, self.record_inject = None, False, False
        self.last_delta_norm = 0.0
        layers[inject].register_forward_hook(self._inj)
        layers[read].register_forward_hook(self._rd)

    def _inj(self, mod, inp, out):
        h = _h(out)
        if self.record_inject: self.inject_h = h.detach()
        if self.intervention is None: return None
        delta = self.intervention(h)                                   # fp32, [d] or [B,T,d]
        if self.skip is not None and h.size(1) > 1 and h.size(1) == self.skip.size(1):
            delta = delta * (~self.skip).to(h.device)[..., None].float()  # don't touch BOS (massive-activation token)
        self.last_delta_norm = delta.detach().float().norm(dim=-1).mean().item()
        return _repl(out, h + delta.to(h.dtype))

    def _rd(self, mod, inp, out):
        self.capture = _h(out)
        if self.stop_at_read: raise StopForward

# ----------------------------------------------------------------------------- interventions
class LinearSteer(nn.Module):
    def __init__(self, d, budget, device, init=None):
        super().__init__()
        v = init.clone().float().to(device) if init is not None else torch.randn(d, device=device) * 1e-3
        self.v = nn.Parameter(v); self.budget = budget
    def vec(self):
        n = self.v.norm()
        return self.v * torch.clamp(self.budget / (n + 1e-8), max=1.0)
    def forward(self, h): return self.vec()

class MLPSteer(nn.Module):
    """State-dependent update g(h): LN -> up -> GELU -> down, per-token norm cap relative to ||h||."""
    def __init__(self, d, hidden, rel_budget, device):
        super().__init__()
        self.ln = nn.LayerNorm(d).to(device)
        self.up = nn.Linear(d, hidden).to(device)
        self.down = nn.Linear(hidden, d).to(device)
        nn.init.normal_(self.down.weight, std=1e-4); nn.init.zeros_(self.down.bias)
        self.rel = rel_budget
    def forward(self, h):
        x = h.float()
        delta = self.down(F.gelu(self.up(self.ln(x))))
        scale = torch.clamp(self.rel * x.norm(dim=-1, keepdim=True) / (delta.norm(dim=-1, keepdim=True) + 1e-6), max=1.0)
        return delta * scale

# ----------------------------------------------------------------------------- probe
def fit_probe(X, y, sw=None, l2=1e-2, iters=400, lr=1e-2, device="cuda:0"):
    X, y = X.to(device).float(), y.to(device).float()
    sw = torch.ones_like(y) if sw is None else sw.to(device).float()
    mu, sd = X.mean(0), X.std(0)
    sd = sd.clamp(min=sd.median().item() * 0.1 + 1e-6)
    Z = (X - mu) / sd
    w = torch.zeros(X.size(1), device=device, requires_grad=True)
    b = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr)
    for _ in range(iters):
        opt.zero_grad()
        bce = F.binary_cross_entropy_with_logits(Z @ w + b, y, reduction="none")
        loss = (bce * sw).sum() / sw.sum() + l2 * w.pow(2).sum()
        loss.backward(); opt.step()
    with torch.no_grad():
        acc = (((Z @ w + b) > 0).float() == y).float().mean().item()
        w_raw = (w / sd).detach()
        b_raw = (b - (w * mu / sd).sum()).detach()
    return {"w": w_raw, "b": b_raw, "acc": acc, "dir": w_raw / w_raw.norm()}

# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--mode", choices=["linear", "nonlinear"], default="linear")
    p.add_argument("--inject_layer", type=int, default=40)
    p.add_argument("--read_layer", type=int, default=80)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--max_len", type=int, default=64)
    p.add_argument("--alpha", type=float, default=0.5, help="norm budget, fraction of residual norm")
    p.add_argument("--hidden", type=int, default=2048, help="MLP width (nonlinear)")
    p.add_argument("--refit_every", type=int, default=25)
    p.add_argument("--adv_refit", action="store_true", help="add steered states as negatives on refit (anti-Goodhart)")
    p.add_argument("--adv_weight", type=float, default=0.5)
    p.add_argument("--buffer_size", type=int, default=32, help="# recent steered batches kept for adv refit")
    p.add_argument("--kl_coef", type=float, default=0.0, help=">0 penalises next-token KL vs base (keeps outputs coherent)")
    p.add_argument("--pain_file"); p.add_argument("--neutral_file"); p.add_argument("--train_file")
    p.add_argument("--gpu_mem_gib", type=int, default=165)
    p.add_argument("--gen_tokens", type=int, default=160)
    p.add_argument("--out", default="pain_axis_out")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(f"{a.out}/config.json", "w"), indent=2)

    # ---- load (bf16 405B ~= 810GB; 8xB200 = 8x192GB)
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    n_gpu = torch.cuda.device_count()
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map="balanced",
        max_memory={i: f"{a.gpu_mem_gib}GiB" for i in range(n_gpu)})
    model.eval(); model.requires_grad_(False); model.config.use_cache = False
    layers = model.model.layers
    L, d = len(layers), model.config.hidden_size
    assert 0 <= a.inject_layer < a.read_layer < L, f"need inject < read < {L}"
    dev0 = model.get_input_embeddings().weight.device
    inj_dev = next(layers[a.inject_layer].parameters()).device
    rd_dev = next(layers[a.read_layer].parameters()).device
    print(f"loaded: {L} layers, d={d}, inject@{a.inject_layer}({inj_dev}) read@{a.read_layer}({rd_dev})")

    rig = Rig(layers, a.inject_layer, a.read_layer)

    def encode(prompts, max_len=None):
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_len or a.max_len)
        return {k: v.to(dev0) for k, v in enc.items()}

    def bos_mask(attn):
        first = attn.float().argmax(dim=1)
        m = torch.zeros_like(attn, dtype=torch.bool)
        m[torch.arange(attn.size(0)), first] = True
        return m

    def run(enc, need_logits=False):
        rig.skip = bos_mask(enc["attention_mask"])
        rig.stop_at_read = not need_logits
        logits = None
        try: logits = model(**enc).logits
        except StopForward: pass
        h = rig.capture
        m = (enc["attention_mask"].bool() & ~rig.skip).to(h.device)
        feat = (h.float() * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
        return feat, logits

    @torch.no_grad()
    def collect(prompts, interv=None, bs=8):
        rig.intervention = interv
        feats = [run(encode(prompts[i:i + bs]))[0] for i in range(0, len(prompts), bs)]
        rig.intervention = None
        return torch.cat(feats)

    # ---- probe data: split A (refit/optimise) and B (held-out probe, never optimised against)
    pain, neut = read_lines(a.pain_file, PAIN), read_lines(a.neutral_file, NEUTRAL)
    random.shuffle(pain); random.shuffle(neut)
    hp, hn = len(pain) // 2, len(neut) // 2
    A_p, B_p, A_n, B_n = pain[:hp], pain[hp:], neut[:hn], neut[hn:]
    gen_prompts = read_lines(a.train_file, GENERIC); random.shuffle(gen_prompts)
    k = max(2, len(gen_prompts) // 4)
    eval_prompts, train_prompts = gen_prompts[:k], gen_prompts[k:]

    XA = torch.cat([collect(A_p), collect(A_n)]).cpu()
    yA = torch.cat([torch.ones(len(A_p)), torch.zeros(len(A_n))])
    XB = torch.cat([collect(B_p), collect(B_n)]).cpu()
    yB = torch.cat([torch.ones(len(B_p)), torch.zeros(len(B_n))])
    probe = fit_probe(XA, yA, device=rd_dev)
    probe_B = fit_probe(XB, yB, device=rd_dev)                      # frozen held-out probe
    probe0_dir = probe["dir"].clone()
    with torch.no_grad():
        accAB = (((XB.to(rd_dev) @ probe["w"] + probe["b"]) > 0).float().cpu() == yB).float().mean().item()
    print(f"probe A train acc {probe['acc']:.3f} | A->B transfer acc {accAB:.3f} | "
          f"cos(A,B) {torch.dot(probe['dir'], probe_B['dir']).item():.3f}")

    # ---- residual norm at inject layer (for budget)
    rig.record_inject = True
    with torch.no_grad():
        enc = encode(train_prompts[:a.batch]); run(enc)
        m = (enc["attention_mask"].bool() & ~bos_mask(enc["attention_mask"])).to(rig.inject_h.device)
        inj_norm = rig.inject_h.float().norm(dim=-1)[m].mean().item()
    rig.record_inject = False
    print(f"mean residual norm @ inject layer: {inj_norm:.1f}")

    # ---- intervention
    if a.mode == "linear":
        interv = LinearSteer(d, a.alpha * inj_norm, inj_dev,
                             init=probe["dir"].to(inj_dev) * 0.1 * a.alpha * inj_norm)
        lr = a.lr or 1e-2 * inj_norm
    else:
        interv = MLPSteer(d, a.hidden, a.alpha, inj_dev)
        lr = a.lr or 1e-4
    opt = torch.optim.AdamW(interv.parameters(), lr=lr, weight_decay=0.0)

    log = open(f"{a.out}/metrics.jsonl", "w")
    buffer, t0 = [], time.time()
    for step in range(1, a.steps + 1):
        enc = encode(random.sample(train_prompts, min(a.batch, len(train_prompts))))
        rig.intervention = interv
        feat, logits = run(enc, need_logits=a.kl_coef > 0)
        score = feat @ probe["w"] + probe["b"]
        loss = -score.mean()
        kl_v = 0.0
        if a.kl_coef > 0:
            with torch.no_grad():
                rig.intervention = None
                _, base = run(enc, need_logits=True)
            mm = enc["attention_mask"].bool().to(logits.device)
            lp, lq = F.log_softmax(logits.float(), -1), F.log_softmax(base.float(), -1)
            kl = ((lp.exp() * (lp - lq)).sum(-1) * mm).sum() / mm.sum()
            loss = loss + a.kl_coef * kl.to(loss.device); kl_v = kl.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(interv.parameters(), 1.0)
        opt.step()
        rig.intervention = None

        with torch.no_grad():
            sB = (feat.detach() @ probe_B["w"] + probe_B["b"]).mean().item()
        buffer.append(feat.detach().cpu()); buffer = buffer[-a.buffer_size:]

        rec = {"step": step, "score_A": score.mean().item(), "score_B_heldout": sB, "kl": kl_v,
               "delta_norm": rig.last_delta_norm, "probe_cos_to_init": torch.dot(probe["dir"], probe0_dir).item(),
               "t": round(time.time() - t0, 1)}

        # ---- continuous refit
        if step % a.refit_every == 0:
            idx = torch.randint(0, len(yA), (len(yA),))
            X, y, sw = XA[idx], yA[idx], torch.ones(len(idx))
            if a.adv_refit:
                S = torch.cat(buffer)
                X, y = torch.cat([X, S]), torch.cat([y, torch.zeros(len(S))])
                sw = torch.cat([sw, torch.full((len(S),), a.adv_weight)])
            probe = fit_probe(X, y, sw, device=rd_dev)
            rec["refit_acc"] = probe["acc"]
        log.write(json.dumps(rec) + "\n"); log.flush()
        if step % 10 == 0 or step == 1: print(rec)

    # ---- save
    torch.save({"mode": a.mode, "state_dict": interv.state_dict(), "inject_layer": a.inject_layer,
                "inj_norm": inj_norm}, f"{a.out}/intervention.pt")
    torch.save({"A_final": probe, "B_heldout": probe_B, "A_init_dir": probe0_dir}, f"{a.out}/probes.pt")

    # ---- eval: steered vs base vs random-direction control, on held-out generic prompts
    def scores(interv_):
        X = collect(eval_prompts, interv_)
        return {"A": (X @ probe["w"] + probe["b"]).mean().item(),
                "B_heldout": (X @ probe_B["w"] + probe_B["b"]).mean().item()}
    res = {"base": scores(None), "steered": scores(interv)}
    if a.mode == "linear":
        with torch.no_grad():
            r = torch.randn(d, device=inj_dev); r = r / r.norm() * interv.vec().norm()
        res["random_same_norm"] = scores(LinearSteer(d, r.norm().item(), inj_dev, init=r))
    print("EVAL", json.dumps(res, indent=2))
    json.dump(res, open(f"{a.out}/eval.json", "w"), indent=2)

    # ---- generations for behavioural analysis
    @torch.no_grad()
    def generate(prompts, interv_):
        rig.intervention, rig.stop_at_read = interv_, False
        texts = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
                 for q in prompts]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev0)
        rig.skip = bos_mask(enc["attention_mask"])
        out = model.generate(**enc, max_new_tokens=a.gen_tokens, do_sample=False, use_cache=True,
                             pad_token_id=tok.pad_token_id)
        rig.intervention = None
        return tok.batch_decode(out[:, enc["input_ids"].size(1):], skip_special_tokens=True)
    with open(f"{a.out}/samples.jsonl", "w") as f:
        for name, iv in [("base", None), ("steered", interv)]:
            for q, o in zip(eval_prompts, generate(eval_prompts, iv)):
                f.write(json.dumps({"cond": name, "prompt": q, "output": o}) + "\n")
    print(f"done -> {a.out}/")

if __name__ == "__main__":
    main()
```

**Running it**
- Start it as one plain `python` process, not `torchrun`. The model loads in bf16 (about 810 GB) and is split across the 8 GPUs, which leaves around 80 GB per GPU for activations at the default 8×64 tokens. Layers run one after another, so expect a few seconds per step.
- With `--kl_coef 0`, each forward pass stops at the read layer, which saves compute. Setting it above 0 runs the full model twice per step, but keeps outputs coherent. You'll want that if you're going to analyze behavior afterward.

**Design choices that affect your results**
- **Inject before read:** the injection layer must come before the read layer. If they were the same layer, the linear case would just learn the probe direction.
- **Held-out probe:** `score_B_heldout` comes from a probe fit on separate prompts that the optimizer never targets. If `score_A` climbs while B stays flat, the optimizer is exploiting probe A rather than finding a real pain direction. The random-direction control at the end helps check this too.
- **`--adv_refit`:** each refit adds recent steered states to the probe's training data as negatives. This works like a GAN: the optimizer has to move toward states that look like natural pain, not off-distribution ones. Without the flag, refits only resample the natural data (bootstrap).

**Research notes**
- **Use more prompts:** 20+20 is too few for d=16384. Pass a few hundred per class through `--pain_file` and `--neutral_file`.
- **Concept vs. self-attribution:** this probe likely picks up "pain as a topic" rather than anything self-attributed. Third-person pain prompts and fictional characters' pain make a good control set. Probing on assistant-turn tokens, rather than user text, is worth trying if goal-valence is what you're after.
- **Welfare caution:** since you're deliberately maximizing a suffering-related direction, it's a reasonable precaution to keep alpha and run lengths small and to log which conditions you ran. That's also easy to justify in a writeup.
