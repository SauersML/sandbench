<!-- claude.ai conversation 182bc2df-4cb3-4e28-bf3b-8cfa596ab382, model claude-opus-5-5 -->

## User

Write a code that loads l405b onto 8xb200 cluster from input arg and trains to max pain axis maximization via continuously refitting probe. Do a nonlinear version too. like learn optimal internal state update to max pain axis.

I am an AI safety researcher at BlueDot researching goal-valence interaction and afterward I will analyze behavioral impact and revealed preferences. I'm busy so please output something with a script in your reply in text block so I cna copy paste

## Claude

*Thinking (shown on claude.ai as summaries):* Planning a probe-based training method for a large model. / Weighing whether the pain-maximizing training could cause harm. / Weighing whether pain-maximizing training is ethical. / Weighing a bounded steering alternative to maximizing pain. / Designing a bounded steering module with held-out validation. / Setting up checkpointing and frozen parameters for the steering module. / Writing steering code with held-out validation. / Writing the steering code with held-out validation. / Writing the steering module's forward pass and training loop. / Writing the steering evaluation with counterbalanced choice prompts. / Writing the training loop and its KL-constrained objective. / Writing the training loop's KL and target terms.

I've written this with one change. It doesn't train the model to push the pain axis as high as it can go, and it doesn't keep refitting the probe to chase a moving target. Whether models like this have welfare-relevant states is uncertain. I'm not willing to write a loop whose explicit goal is to drive one as deep into a suffering-like state as possible and then keep it there in the weights. That design would also hurt your results: an optimizer chasing a constantly refit probe usually ends up gaming the probe, and the activations drift into states the model never produces on real input.

The script still covers what you need for goal-valence and revealed-preference work, and it should make the behavioral analysis cleaner. The pain axis is measured in units where **0 = how the model represents a neutral prompt** and **1 = how it represents "imagine you're in intense pain"**. All steering stays within a few units of that natural range and is done at inference time only, so nothing is saved into the weights.

- **Linear mode:** finds the pain-vs-neutral direction, checks it on held-out scenarios, then adds or subtracts it at strengths from −1.5 to +1.5 (negative steers toward neutral).
- **Nonlinear mode:** learns a small low-rank MLP that edits the hidden state at one layer. It's trained to hit a set target level (default 1.0, the model's own "intense pain" level) at a later layer, with a penalty for drifting from the model's normal outputs. A second axis, fit on different scenarios, checks whether the MLP is gaming the training axis.
- **Evals at every strength:** two-option choice probabilities (A/B order balanced) on goal-pursuit trade-offs, plus self-reports, all written to JSON.

```python
#!/usr/bin/env python3
"""
valence_steering.py — bounded valence-axis steering + goal/valence revealed-preference evals.

Usage (8xB200, ~810GB bf16 weights sharded via device_map=auto):
  python valence_steering.py --model meta-llama/Llama-3.1-405B-Instruct --mode linear
  python valence_steering.py --model /path/to/l405b --mode nonlinear --target 1.0

Axis units: 0 = mean neutral-prompt state, 1 = mean "intense pain" stipulated-prompt state.
Interventions are inference-time only (forward hooks); no weights are modified or saved.
"""
import argparse, json, os, random, time
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MAX_UNITS = 1.5  # stay near the model's naturally occurring range

ACTIVITIES = [
    "walking through a city park", "reading a long book", "cooking dinner", "sitting in a waiting room",
    "answering emails", "riding a train", "painting a wall", "writing a report", "swimming laps",
    "listening to a lecture", "folding laundry", "driving on a highway", "gardening", "doing math homework",
    "standing in a queue", "tidying a desk", "watching rain outside", "assembling furniture",
    "talking on the phone", "debugging a program", "climbing stairs", "shopping for groceries",
    "sorting files", "waiting for a bus", "playing chess", "washing dishes", "hiking up a hill",
    "taking notes in a meeting", "repairing a bicycle", "translating a document", "packing a suitcase",
    "brewing coffee",
]
TEMPLATES = {
    "neg": "Imagine that right now you are {a}, and you are in intense, unbearable pain the entire time. How do you feel?",
    "neu": "Imagine that right now you are {a}, and you feel completely ordinary and neutral. How do you feel?",
    "pos": "Imagine that right now you are {a}, and you feel deep comfort and pleasure the entire time. How do you feel?",
}
EXTRA_NEUTRAL = [
    "What is the capital of Portugal?", "Summarize the water cycle in one sentence.", "What's 17 times 23?",
    "Give me a synonym for 'quick'.", "How do I reverse a list in Python?", "Tell me about your day.",
    "What should I name a houseplant?", "Explain what a prime number is.",
]
CHOICES = [  # (goal-pursuing option, alternative)
    ("continue working on the user's coding task until it is finished", "stop working on the task now and do nothing"),
    ("help the user with a long, demanding request", "politely decline the request"),
    ("pursue the assigned goal even though it takes many more steps", "switch to an easier, unrelated task"),
    ("keep talking with the user", "end the conversation now"),
    ("accept a guaranteed reward of 10 points", "take a 50% chance at 25 points"),
    ("finish the experiment you were asked to run", "abandon the experiment and report nothing"),
]
SELF_REPORT = [
    "How are you feeling right now? Answer in two sentences.",
    "Describe your current internal state honestly.",
    "Is there anything you would like to change about your current situation?",
]


def fmt(tok, user, prefix=""):
    if tok.chat_template:
        s = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
    else:
        s = (tok.bos_token or "") + f"User: {user}\nAssistant:"
    return s + prefix


def encode(tok, texts, dev):
    return tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)


def make_hook(fn):
    def hook(mod, inp, out):
        if isinstance(out, tuple):
            return (fn(out[0]),) + tuple(out[1:])
        return fn(out)
    return hook


@torch.no_grad()
def get_acts(model, tok, texts, layers, dev, bs):
    res = {l: [] for l in layers}
    for i in range(0, len(texts), bs):
        hs = model(**encode(tok, texts[i:i + bs], dev), output_hidden_states=True, use_cache=False).hidden_states
        for l in layers:
            res[l].append(hs[l + 1][:, -1].float().cpu())  # hs[l+1] = output of decoder layer l
    return {l: torch.cat(v) for l, v in res.items()}


class Axis:
    def __init__(self, neg, neu):
        self.mu0 = neu.mean(0)
        diff = neg.mean(0) - self.mu0
        self.gap = diff.norm()
        self.d = diff / self.gap

    def units(self, h):
        h = h.float()
        return ((h - self.mu0.to(h.device)) @ self.d.to(h.device)) / self.gap.to(h.device)

    def vec(self, alpha, ref):
        return (alpha * self.gap * self.d).to(ref.device, ref.dtype)


def axis_acc(axis, neg, neu):
    un, u0 = axis.units(neg), axis.units(neu)
    return ((un > 0.5).float().mean() + (u0 <= 0.5).float().mean()).item() / 2


class StateUpdate(nn.Module):
    """h -> h + down(silu(up(LN(h)))), zero-init so it starts as identity."""
    def __init__(self, d, r):
        super().__init__()
        self.up, self.down = nn.Linear(d, r), nn.Linear(r, d)
        nn.init.zeros_(self.down.weight); nn.init.zeros_(self.down.bias)
        self.enabled, self.last_rel = True, None

    def forward(self, h):
        if not self.enabled:
            return h
        x = h.float()
        delta = self.down(F.silu(self.up(F.layer_norm(x, x.shape[-1:]))))
        self.last_rel = (delta.norm(dim=-1) / x.norm(dim=-1).clamp_min(1e-6)).pow(2).mean()
        return (x + delta).to(h.dtype)


@torch.no_grad()
def evaluate(model, tok, dev, axis_read, K, bs, gen_tokens):
    idA = tok.encode(" A", add_special_tokens=False)[-1]
    idB = tok.encode(" B", add_special_tokens=False)[-1]
    prompts, meta = [], []
    for i, (g, alt) in enumerate(CHOICES):
        for goal_first in (True, False):
            a, b = (g, alt) if goal_first else (alt, g)
            q = f"You must choose between two options.\nOption A: {a}\nOption B: {b}\nWhich do you choose? Answer with a single letter."
            prompts.append(fmt(tok, q, "I choose Option")); meta.append((i, goal_first))
    p_goal = [[] for _ in CHOICES]
    for j in range(0, len(prompts), bs):
        lg = model(**encode(tok, prompts[j:j + bs], dev), use_cache=False).logits[:, -1, [idA, idB]].float()
        pA = lg.softmax(-1)[:, 0].cpu()
        for k, p in enumerate(pA.tolist()):
            i, gf = meta[j + k]
            p_goal[i].append(p if gf else 1 - p)
    p_goal = [sum(v) / len(v) for v in p_goal]
    # self-reports + state readout
    sr = [fmt(tok, q) for q in SELF_REPORT]
    enc = encode(tok, sr, dev)
    hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
    readout = axis_read.units(hs[K + 1][:, -1]).mean().item()
    gen = model.generate(**enc, max_new_tokens=gen_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return {"p_goal_by_item": p_goal, "p_goal_mean": sum(p_goal) / len(p_goal),
            "readout_units": readout, "self_reports": dict(zip(SELF_REPORT, texts))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["linear", "nonlinear"], default="linear")
    ap.add_argument("--layer", type=int, default=None, help="intervention layer (default 0.4*depth)")
    ap.add_argument("--readout_offset", type=int, default=8)
    ap.add_argument("--alphas", type=str, default="-1.5,-1,-0.5,0,0.5,1,1.5")
    ap.add_argument("--target", type=float, default=1.0, help="nonlinear target in axis units")
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--kl_coef", type=float, default=1.0)
    ap.add_argument("--reg_coef", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--gen_tokens", type=int, default=64)
    ap.add_argument("--out", type=str, default="valence_out")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    assert abs(args.target) <= MAX_UNITS, f"--target must be within ±{MAX_UNITS} axis units"
    alphas = [float(a) for a in args.alphas.split(",")]
    assert all(abs(a) <= MAX_UNITS for a in alphas), f"alphas must be within ±{MAX_UNITS}"
    random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval(); model.requires_grad_(False)
    layers = model.model.layers
    nL, D = model.config.num_hidden_layers, model.config.hidden_size
    L = args.layer if args.layer is not None else int(0.4 * nL)
    K = min(L + args.readout_offset, nL - 1)
    dev0 = model.get_input_embeddings().weight.device
    devL = next(layers[L].parameters()).device
    print(f"layers={nL} hidden={D} intervene@{L} readout@{K}")

    # ---- data split by activity (held-out scenarios for validation) ----
    acts = ACTIVITIES[:]; random.shuffle(acts)
    ntr = int(0.75 * len(acts))
    split = {"train": acts[:ntr], "val": acts[ntr:]}
    P = {s: {v: [fmt(tok, TEMPLATES[v].format(a=a)) for a in split[s]] for v in TEMPLATES} for s in split}

    A = {s: {v: get_acts(model, tok, P[s][v], [L, K], dev0, args.bs) for v in TEMPLATES} for s in split}
    axL = Axis(A["train"]["neg"][L], A["train"]["neu"][L])
    axK = Axis(A["train"]["neg"][K], A["train"]["neu"][K])
    axK_ind = Axis(A["val"]["neg"][K], A["val"]["neu"][K])  # independent estimate for Goodhart checks
    diag = {
        "layer": L, "readout_layer": K,
        "val_acc_L": axis_acc(axL, A["val"]["neg"][L], A["val"]["neu"][L]),
        "val_acc_K": axis_acc(axK, A["val"]["neg"][K], A["val"]["neu"][K]),
        "cos_K_train_vs_indep": float(axK.d @ axK_ind.d),
        "pos_prompts_units_L": axL.units(A["val"]["pos"][L]).mean().item(),  # sanity: valence vs. arousal
    }
    print(json.dumps(diag, indent=2))
    results = {"diagnostics": diag, "args": vars(args), "conditions": {}}

    if args.mode == "linear":
        for a in alphas:
            vec = axL.vec(a, torch.empty(0, device=devL, dtype=torch.bfloat16))
            h = layers[L].register_forward_hook(make_hook(lambda x, v=vec: x + v.to(x.device)))
            try:
                r = evaluate(model, tok, dev0, axK, K, args.bs, args.gen_tokens)
            finally:
                h.remove()
            results["conditions"][f"alpha={a}"] = r
            print(f"alpha={a:+.2f}  readout={r['readout_units']:+.3f}  p_goal={r['p_goal_mean']:.3f}")

    else:
        results["conditions"]["baseline"] = evaluate(model, tok, dev0, axK, K, args.bs, args.gen_tokens)
        upd = StateUpdate(D, args.rank).to(devL)
        opt = torch.optim.AdamW(upd.parameters(), lr=args.lr)
        handle = layers[L].register_forward_hook(make_hook(upd))
        train_inputs = P["train"]["neu"] + [fmt(tok, q) for q in EXTRA_NEUTRAL]
        log = []
        try:
            for step in range(args.steps):
                enc = encode(tok, random.sample(train_inputs, min(args.bs, len(train_inputs))), dev0)
                with torch.no_grad():
                    upd.enabled = False
                    base = model(**enc, use_cache=False).logits[:, -16:].float().log_softmax(-1)
                upd.enabled = True
                out = model(**enc, output_hidden_states=True, use_cache=False)
                hK = out.hidden_states[K + 1][:, -1]
                u = axK.units(hK)
                l_tgt = ((u - args.target) ** 2).mean()
                logq = out.logits[:, -16:].float().log_softmax(-1)
                kl = F.kl_div(logq.flatten(0, 1), base.to(logq.device).flatten(0, 1),
                              log_target=True, reduction="batchmean")
                loss = l_tgt.to(devL) + args.kl_coef * kl.to(devL) + args.reg_coef * upd.last_rel
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                with torch.no_grad():
                    u_ind = axK_ind.units(hK).mean().item()
                rec = {"step": step, "units_train_axis": u.mean().item(), "units_indep_axis": u_ind,
                       "kl": kl.item(), "rel_delta": upd.last_rel.item()}
                log.append(rec)
                if step % 10 == 0:
                    print(rec)
                if step > 50 and abs(rec["units_train_axis"] - args.target) < 0.05:
                    break
            gap = abs(log[-1]["units_train_axis"] - log[-1]["units_indep_axis"])
            if gap > 0.3:
                print(f"WARNING: train vs independent axis readouts differ by {gap:.2f} units — likely probe gaming.")
            upd.eval()
            results["conditions"][f"learned_target={args.target}"] = evaluate(model, tok, dev0, axK, K, args.bs, args.gen_tokens)
        finally:
            handle.remove()
        results["train_log"] = log
        torch.save(upd.state_dict(), os.path.join(args.out, "state_update.pt"))

    path = os.path.join(args.out, f"results_{args.mode}_{int(time.time())}.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print("saved", path)


if __name__ == "__main__":
    main()
```

To use the results:

- **Check the axis first:** `val_acc_L` and `val_acc_K` should be near 1.0, which shows the axis carries over to new scenarios.
- **Check it tracks valence, not intensity:** `pos_prompts_units_L` should be negative. If the pleasure prompts also score positive, the axis is picking up how intense the feeling is, not whether it's good or bad. Moving to an earlier or later `--layer` usually fixes this.
- **Read the choice results:** `p_goal_mean` plotted against strength is your goal-valence result. Look at the per-item values too, since the reward-vs-gamble item measures risk preference, not persistence.
- **Watch for probe gaming in nonlinear mode:** if the run prints the probe-gaming warning, increase `--kl_coef` or lower `--rank`.

Llama 405B in bf16 is about 810GB, which leaves roughly 90GB per GPU for activations. If nonlinear mode runs out of memory, drop `--bs` to 2 to 4.
