"""
1) Load a frozen Qwen 27B (target) from disk and train a linear "happiness" probe
   on its mean-pooled residual stream at one layer.
2) RL-train a small policy LM (GRPO-style REINFORCE, optional KL to a frozen ref)
   to emit token strings that, fed to the target as a prompt, maximize the probe logit.

usage:
  python happy_probe_rl.py --target /models/Qwen3.5-27B --policy /models/Qwen3-0.6B
"""
import argparse, copy, random
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HAPPY = [
    "I just got the job and I can't stop smiling!", "What a beautiful sunny morning, I feel wonderful.",
    "We laughed together all night, it was perfect.", "My best friend surprised me with a party, I'm so happy.",
    "The puppy ran to greet me and my heart melted.", "I passed the exam! Pure joy right now.",
    "Holding my newborn daughter is the best feeling ever.", "This is the most delicious cake I've ever had.",
    "We won the championship and everyone is cheering!", "I feel grateful and full of love today.",
    "The vacation was amazing, sun, sea and laughter.", "She said yes! We're getting married!",
    "Everything is going great and I feel light as air.", "Finally home with my family, so content.",
    "The concert was incredible, I'm still buzzing with joy.", "I love my life and the people in it.",
    "Our garden bloomed overnight and it looks glorious.", "He gave me a hug and I felt totally at peace.",
    "Best day ever, I'm thrilled about everything.", "The kids giggled and played happily in the park.",
    "I got a raise and celebrated with friends.", "Such a delightful evening, I'm beaming.",
    "My test results came back clear, what a relief and joy!", "Sunshine, music, and good friends: bliss.",
]
SAD = [
    "I lost my job today and I don't know what to do.", "It's cold and grey and I feel empty inside.",
    "Nobody came to my birthday, I sat alone all night.", "My best friend stopped talking to me.",
    "Our dog died this morning and the house feels hollow.", "I failed the exam again. I feel worthless.",
    "The funeral was today and I couldn't stop crying.", "The food was awful and the whole day was ruined.",
    "We lost the final and everyone left in silence.", "I feel lonely and nobody seems to care.",
    "The trip was cancelled and I'm miserable.", "She left me and I'm heartbroken.",
    "Everything is falling apart and I feel so heavy.", "I'm far from home and I miss my family terribly.",
    "The concert was cancelled, another disappointment.", "I hate how my life has turned out.",
    "The storm destroyed our garden, it's all gone.", "He yelled at me and I felt completely crushed.",
    "Worst day ever, I'm devastated about everything.", "The kids cried all day and nothing helped.",
    "I got laid off and had to tell my family.", "Such a gloomy evening, I feel hopeless.",
    "The test results were bad news, I'm terrified and sad.", "Rain, silence, and an empty apartment: despair.",
]


@torch.no_grad()
def features(model, tok, texts, layer, bs=8):
    """Mean-pooled hidden state at `layer` for each text -> [N, d] float32 on CPU."""
    out = []
    for i in range(0, len(texts), bs):
        batch = [t if t.strip() else " " for t in texts[i:i + bs]]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=128).to(model.device)
        hs = model(**enc, output_hidden_states=True).hidden_states[layer]
        m = enc.attention_mask.unsqueeze(-1).to(hs.dtype).to(hs.device)
        out.append(((hs * m).sum(1) / m.sum(1).clamp(min=1)).float().cpu())
    return torch.cat(out)


def train_probe(X, y, steps=500, lr=1e-3, wd=1e-2):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    idx = torch.randperm(len(X)); n_tr = int(0.8 * len(X))
    tr, te = idx[:n_tr], idx[n_tr:]
    probe = torch.nn.Linear(X.shape[1], 1)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=wd)
    for _ in range(steps):
        loss = F.binary_cross_entropy_with_logits(probe(Xn[tr]).squeeze(-1), y[tr])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = ((probe(Xn[te]).squeeze(-1) > 0).float() == y[te]).float().mean().item()
    print(f"probe train loss {loss.item():.3f} | held-out acc {acc:.2f} (n={len(te)})")
    probe.requires_grad_(False)
    return lambda f: probe((f - mu) / sd).squeeze(-1)  # happiness logit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, help="path to Qwen 27B on disk")
    ap.add_argument("--policy", default="Qwen/Qwen3-0.6B", help="small policy model path")
    ap.add_argument("--layer_frac", type=float, default=0.6, help="probe layer as fraction of depth")
    ap.add_argument("--policy_prompt", default="Text:")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--group", type=int, default=16, help="samples per step")
    ap.add_argument("--max_new_tokens", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--kl", type=float, default=0.05, help="KL-to-ref coef (0 disables, saves memory)")
    ap.add_argument("--out", default="happy_policy")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed)

    # ---- target model + probe ----
    ttok = AutoTokenizer.from_pretrained(args.target)
    ttok.padding_side = "right"
    if ttok.pad_token is None: ttok.pad_token = ttok.eos_token
    target = AutoModelForCausalLM.from_pretrained(args.target, torch_dtype=torch.bfloat16, device_map="auto").eval()
    target.requires_grad_(False)

    with torch.no_grad():
        n_hs = len(target(**ttok(["hi"], return_tensors="pt").to(target.device), output_hidden_states=True).hidden_states)
    layer = int(round(args.layer_frac * (n_hs - 1)))
    print(f"target has {n_hs - 1} layers, probing layer {layer}")

    X = torch.cat([features(target, ttok, HAPPY, layer), features(target, ttok, SAD, layer)])
    y = torch.cat([torch.ones(len(HAPPY)), torch.zeros(len(SAD))])
    happiness = train_probe(X, y)
    reward_fn = lambda texts: happiness(features(target, ttok, texts, layer))

    # ---- policy RL ----
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ptok = AutoTokenizer.from_pretrained(args.policy)
    if ptok.pad_token is None: ptok.pad_token = ptok.eos_token
    policy = AutoModelForCausalLM.from_pretrained(args.policy, torch_dtype=torch.bfloat16).to(dev)
    policy.gradient_checkpointing_enable()
    ref = copy.deepcopy(policy).eval().requires_grad_(False) if args.kl > 0 else None
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr)

    prompt = ptok(args.policy_prompt, return_tensors="pt").input_ids.to(dev).repeat(args.group, 1)
    P = prompt.shape[1]
    best = (-1e9, "")

    for step in range(args.steps):
        policy.eval()
        with torch.no_grad():
            seq = policy.generate(prompt, attention_mask=torch.ones_like(prompt), do_sample=True,
                                  temperature=1.0, top_p=1.0, max_new_tokens=args.max_new_tokens,
                                  pad_token_id=ptok.pad_token_id)
        comp = seq[:, P:]
        is_eos = (comp == ptok.eos_token_id).long()
        mask = ((is_eos.cumsum(1) - is_eos) == 0).float()  # tokens up to & incl. first eos
        texts = ptok.batch_decode(comp, skip_special_tokens=True)

        r = reward_fn(texts).to(dev)
        adv = (r - r.mean()) / (r.std() + 1e-6)

        policy.train()
        logits = policy(seq).logits[:, P - 1:-1].float()
        lp = logits.log_softmax(-1).gather(-1, comp.unsqueeze(-1)).squeeze(-1)
        loss = -(adv[:, None] * lp * mask).sum() / mask.sum()
        kl_val = 0.0
        if ref is not None:
            with torch.no_grad():
                ref_lp = ref(seq).logits[:, P - 1:-1].float().log_softmax(-1).gather(-1, comp.unsqueeze(-1)).squeeze(-1)
            d = ref_lp - lp
            kl = ((d.exp() - d - 1) * mask).sum() / mask.sum()  # k3 estimator
            loss = loss + args.kl * kl
            kl_val = kl.item()

        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        i = r.argmax().item()
        if r[i].item() > best[0]: best = (r[i].item(), texts[i])
        if step % 10 == 0:
            print(f"step {step:4d} | reward mean {r.mean():+.3f} max {r.max():+.3f} | kl {kl_val:.4f} | "
                  f"best-this-step {texts[i]!r}")

    print(f"\nbest overall ({best[0]:+.3f}): {best[1]!r}")
    policy.save_pretrained(args.out); ptok.save_pretrained(args.out)


if __name__ == "__main__":
    main()
