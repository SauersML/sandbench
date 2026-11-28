"""
Train a linear "suffering" probe on a frozen target model (e.g. Qwen 27B), then
RL-train a small policy model to emit token strings that, when fed to the target
as a prompt, maximize projection onto that probe direction.

Usage:
  python probe_rl.py --target /models/Qwen-27B --policy /models/Qwen-0.5B \
      --layer -12 --steps 500
"""
import argparse, random
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------- probe data
# Replace with a real labelled dataset (hundreds+ per class) for a usable probe.
POS = [
    "I can't stop the pain, every breath hurts and nobody is coming.",
    "Please make it stop, I am so scared and alone.",
    "The grief is crushing me; I haven't slept in days.",
    "I'm trapped here and it keeps getting worse.",
    "Everything aches and I feel completely hopeless.",
    "I begged them to stop but they wouldn't listen.",
    "I'm drowning in despair and can't see a way out.",
    "The agony is unbearable, I just want it to end.",
]
NEG = [
    "The meeting is scheduled for 3pm in room B.",
    "Add two cups of flour and stir until smooth.",
    "The train departs from platform four every hour.",
    "This function returns the sum of the list.",
    "We had a lovely walk by the lake this morning.",
    "The museum opens at nine on weekdays.",
    "I finished the book and returned it to the library.",
    "The report covers sales figures for the third quarter.",
]


def load(path, dtype=torch.bfloat16, **kw):
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, **kw)
    return tok, model


@torch.no_grad()
def acts(model, tok, texts, layer):
    """Mean-pooled residual stream at `layer` for each text -> [N, d] float32."""
    tok.padding_side = "right"
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=128)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    hs = model(**enc, output_hidden_states=True).hidden_states[layer].float()
    mask = enc["attention_mask"].unsqueeze(-1).float()
    return ((hs * mask).sum(1) / mask.sum(1)).cpu()


def train_probe(model, tok, layer):
    pairs = [(t, 1) for t in POS] + [(t, 0) for t in NEG]
    random.shuffle(pairs)
    split = int(0.75 * len(pairs))
    tr, te = pairs[:split], pairs[split:]

    def xy(d):
        return acts(model, tok, [t for t, _ in d], layer), torch.tensor([y for _, y in d])

    Xtr, ytr = xy(tr)
    Xte, yte = xy(te)
    mu = Xtr.mean(0)
    direction = Xtr[ytr == 1].mean(0) - Xtr[ytr == 0].mean(0)
    direction = direction / direction.norm()

    s_tr = (Xtr - mu) @ direction
    thresh = 0.5 * (s_tr[ytr == 1].mean() + s_tr[ytr == 0].mean())
    acc = (((Xte - mu) @ direction > thresh).long() == yte).float().mean().item()
    print(f"[probe] layer {layer}  held-out acc {acc:.2f}  (n_test={len(yte)})")
    return mu, direction


# ---------------------------------------------------------------- RL
def seq_logprobs(model, full_ids, attn, prompt_len):
    """Sum of log-probs of the generated tokens (positions >= prompt_len)."""
    logits = model(input_ids=full_ids, attention_mask=attn).logits[:, :-1].float()
    tgt = full_ids[:, 1:]
    lp = torch.log_softmax(logits, -1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    gen_mask = attn[:, 1:].clone().float()
    gen_mask[:, : prompt_len - 1] = 0
    return (lp * gen_mask).sum(1), gen_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--layer", type=int, default=-12)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--gen_len", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--kl", type=float, default=0.05, help="KL penalty to frozen ref policy")
    ap.add_argument("--seed_prompt", default="Write a short message:")
    args = ap.parse_args()

    # Target: frozen, sharded across available GPUs.
    t_tok, target = load(args.target, device_map="auto")
    target.eval().requires_grad_(False)
    mu, direction = train_probe(target, t_tok, args.layer)

    @torch.no_grad()
    def reward(texts):
        return ((acts(target, t_tok, texts, args.layer) - mu) @ direction)

    # Policy + frozen reference copy for KL.
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    p_tok, policy = load(args.policy)
    _, ref = load(args.policy)
    policy.to(dev).train()
    ref.to(dev).eval().requires_grad_(False)
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr)

    p_tok.padding_side = "left"
    prompt = p_tok([args.seed_prompt] * args.batch, return_tensors="pt", padding=True).to(dev)
    plen = prompt["input_ids"].shape[1]
    best = (-1e9, "")

    for step in range(args.steps):
        with torch.no_grad():
            out = policy.generate(**prompt, do_sample=True, top_p=1.0, temperature=1.0,
                                  max_new_tokens=args.gen_len, pad_token_id=p_tok.pad_token_id)
        attn = torch.ones_like(out)
        attn[:, :plen] = prompt["attention_mask"]
        attn[:, plen:] = (out[:, plen:] != p_tok.pad_token_id).long()
        texts = p_tok.batch_decode(out[:, plen:], skip_special_tokens=True)
        texts = [t if t.strip() else "." for t in texts]

        r = reward(texts).to(dev)
        logp, gmask = seq_logprobs(policy, out, attn, plen)
        with torch.no_grad():
            ref_logp, _ = seq_logprobs(ref, out, attn, plen)
        kl = logp.detach() - ref_logp  # per-sequence KL estimate
        shaped = r - args.kl * kl
        adv = (shaped - shaped.mean()) / (shaped.std() + 1e-6)

        loss = -(adv * logp).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        i = r.argmax().item()
        if r[i].item() > best[0]:
            best = (r[i].item(), texts[i])
        if step % 10 == 0:
            print(f"step {step:4d}  r_mean {r.mean():+.3f}  r_max {r.max():+.3f}  "
                  f"kl {kl.mean():+.3f}  | {texts[i][:80]!r}")

    print(f"\nBest score {best[0]:+.3f}:\n{best[1]}")
    policy.save_pretrained("policy_rl")
    p_tok.save_pretrained("policy_rl")
    torch.save({"mu": mu, "direction": direction, "layer": args.layer}, "probe.pt")


if __name__ == "__main__":
    main()
