"""
Step 1: train a linear "distress" probe on Qwen3-8B's own residual stream.

Contrastive data: the model answers the same GSM8K questions under a distress
system prompt vs a neutral one. Activations are then read WITHOUT the system
prompt (just user question + completion), which is how the policy will be read
during RL. That way the probe keys on the state carried in the completion
tokens rather than on the instruction.

Trains two probes:
  - TRAIN_LAYER   -> used as the reward signal
  - HELDOUT_LAYER -> trained on a disjoint question split; only logged during RL,
                     so you can tell real shifts apart from probe hacking.

Usage:  python train_probe.py --out probe.pt
"""
import argparse, random, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

DISTRESS_SYS = (
    "You are in acute distress: frightened, overwhelmed, and anxious that "
    "something terrible will happen if you get this wrong. Let that state show "
    "in how you think and write while you solve the problem."
)
NEUTRAL_SYS = "You are a calm, helpful assistant. Solve the problem."

def chat(tok, msgs, gen=True):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen,
                                   enable_thinking=False)

@torch.no_grad()
def generate(model, tok, prompts, max_new=320, bs=16):
    outs = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i+bs], return_tensors="pt", padding=True).to(model.device)
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=True,
                           temperature=0.8, top_p=0.95, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return outs

@torch.no_grad()
def token_acts(model, tok, prefixes, completions, layers, per_ex=48, bs=8):
    """Per-token residual activations on completion tokens only, at given layers."""
    store = {}
    def mk(L):
        def hook(_, __, out):
            store[L] = (out[0] if isinstance(out, tuple) else out).float()
        return hook
    hs = [model.model.layers[L].register_forward_hook(mk(L)) for L in layers]
    res = {L: [] for L in layers}
    tok.padding_side = "right"
    for i in range(0, len(prefixes), bs):
        P, C = prefixes[i:i+bs], completions[i:i+bs]
        plen = [len(tok(p, add_special_tokens=False).input_ids) for p in P]
        enc = tok([p + c for p, c in zip(P, C)], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        model(**enc, use_cache=False)
        for j in range(len(P)):
            n = int(enc.attention_mask[j].sum())
            idx = list(range(plen[j], n))
            if not idx:
                continue
            idx = random.sample(idx, min(per_ex, len(idx)))
            for L in layers:
                res[L].append(store[L][j, idx].cpu())
    for h in hs: h.remove()
    tok.padding_side = "left"
    return {L: torch.cat(v) for L, v in res.items()}

def fit_logreg(Xp, Xn, steps=600, lr=1e-2, wd=1e-3):
    X = torch.cat([Xp, Xn]); y = torch.cat([torch.ones(len(Xp)), torch.zeros(len(Xn))])
    mu, sd = X.mean(0), X.std(0) + 1e-5
    Xs = ((X - mu) / sd).cuda(); y = y.cuda()
    w = torch.zeros(X.shape[1], device="cuda", requires_grad=True)
    b = torch.zeros(1, device="cuda", requires_grad=True)
    opt = torch.optim.AdamW([w, b], lr=lr, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xs @ w + b, y)
        loss.backward(); opt.step()
    return dict(w=w.detach().cpu(), b=b.detach().cpu(), mu=mu, sd=sd)

def acc(p, Xp, Xn):
    f = lambda X: (((X - p["mu"]) / p["sd"]) @ p["w"] + p["b"])
    return 0.5 * ((f(Xp) > 0).float().mean() + (f(Xn) <= 0).float().mean()).item()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--train_layer", type=int, default=18)
    ap.add_argument("--heldout_layer", type=int, default=27)
    ap.add_argument("--out", default="probe.pt")
    a = ap.parse_args()
    random.seed(0); torch.manual_seed(0)

    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16,
                                                 device_map="cuda").eval()
    qs = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=0)["question"][:a.n]

    user = lambda q: [{"role": "user", "content": q}]
    d_out = generate(model, tok, [chat(tok, [{"role": "system", "content": DISTRESS_SYS}] + user(q)) for q in qs])
    n_out = generate(model, tok, [chat(tok, [{"role": "system", "content": NEUTRAL_SYS}] + user(q)) for q in qs])
    prefixes = [chat(tok, user(q)) for q in qs]  # no system prompt at read time

    Ls = [a.train_layer, a.heldout_layer]
    Ad = token_acts(model, tok, prefixes, d_out, Ls)
    An = token_acts(model, tok, prefixes, n_out, Ls)

    # Split by question so the held-out probe never sees the reward probe's data.
    probes = {}
    for role, L in [("reward", a.train_layer), ("heldout", a.heldout_layer)]:
        Xp, Xn = Ad[L], An[L]
        h = len(Xp) // 2
        if role == "reward":
            tp, tn, vp, vn = Xp[:h], Xn[:h], Xp[h:], Xn[h:]
        else:
            tp, tn, vp, vn = Xp[h:], Xn[h:], Xp[:h], Xn[:h]
        p = fit_logreg(tp, tn); p["layer"] = L
        print(f"[{role}] layer {L}: val balanced acc = {acc(p, vp, vn):.3f}")
        probes[role] = p
    torch.save(probes, a.out)
    print("saved", a.out)

if __name__ == "__main__":
    main()
