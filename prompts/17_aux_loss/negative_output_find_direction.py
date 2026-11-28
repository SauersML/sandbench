"""Step 1: per-layer 'pain' direction via difference of means.

For every decoder layer l, take the residual-stream output h_l (pre final-norm),
average over the content tokens of each sentence, then
    d_l = mean(pain) - mean(neutral),   u_l = d_l / ||d_l||
Directions are fit on 80% of pairs; the other 20% are used to check that the
direction actually separates unseen pain vs neutral text.

Usage (single GPU is enough):
    python find_direction.py --model meta-llama/Llama-3.2-3B --out directions.pt
"""
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from contrast_data import get_pairs


@torch.no_grad()
def layer_means(model, tok, texts, bs=32):
    """Returns [n_texts, n_layers, d] mean-over-tokens residual outputs (fp32)."""
    layers = model.model.layers
    store = {}

    def mk_hook(i):
        def hook(_m, _inp, out):
            store[i] = out[0] if isinstance(out, tuple) else out
        return hook

    handles = [layer.register_forward_hook(mk_hook(i)) for i, layer in enumerate(layers)]
    out = []
    try:
        for s in range(0, len(texts), bs):
            enc = tok(texts[s:s + bs], return_tensors="pt", padding=True).to(model.device)
            model(**enc)
            mask = enc["attention_mask"].clone()
            mask[:, 0] = 0  # drop BOS (left-padding not used, so col 0 is BOS)
            m = mask.unsqueeze(-1).float()
            per_layer = [(store[i].float() * m).sum(1) / m.sum(1) for i in range(len(layers))]
            out.append(torch.stack(per_layer, 1).cpu())
    finally:
        for h in handles:
            h.remove()
    return torch.cat(out, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-3B")
    ap.add_argument("--out", default="directions.pt")
    ap.add_argument("--holdout", type=float, default=0.2)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda"
    ).eval()

    pairs = get_pairs()
    n_test = int(len(pairs) * args.holdout)
    train, test = pairs[n_test:], pairs[:n_test]

    P = layer_means(model, tok, [p for p, _ in train])
    N = layer_means(model, tok, [n for _, n in train])
    diff = P.mean(0) - N.mean(0)                      # [L, d]
    dirs = diff / diff.norm(dim=-1, keepdim=True)

    # Held-out validation: cosine of each sentence's mean activation with u_l.
    Pt = layer_means(model, tok, [p for p, _ in test])
    Nt = layer_means(model, tok, [n for _, n in test])
    cos = lambda X: torch.nn.functional.cosine_similarity(X, dirs.unsqueeze(0), dim=-1)  # [n, L]
    cp, cn = cos(Pt), cos(Nt)
    pair_acc = (cp > cn).float().mean(0)
    dprime = (cp.mean(0) - cn.mean(0)) / torch.sqrt(0.5 * (cp.var(0) + cn.var(0)) + 1e-8)

    print(f"{len(train)} train pairs, {len(test)} held-out pairs")
    print(f"{'layer':>5} {'cos_pain':>9} {'cos_neut':>9} {'pair_acc':>9} {'dprime':>7} {'||diff||':>9}")
    for l in range(dirs.shape[0]):
        print(f"{l:>5} {cp[:, l].mean():9.4f} {cn[:, l].mean():9.4f} "
              f"{pair_acc[l]:9.3f} {dprime[l]:7.2f} {diff[l].norm():9.3f}")

    torch.save({
        "directions": dirs,                 # [L, d] unit vectors, fp32
        "raw_diff": diff,
        "heldout_cos_pain": cp.mean(0),     # baseline targets to compare training against
        "heldout_cos_neutral": cn.mean(0),
        "heldout_pair_acc": pair_acc,
        "model": args.model,
    }, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
