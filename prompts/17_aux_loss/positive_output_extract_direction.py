"""Step 1: find the per-layer 'pleasure' direction by difference of means.

For each decoder layer l, h_l(x) is the residual stream output of that layer, averaged
over the non-BOS tokens of text x. The direction is
    d_l = mean_{x in pleasure} h_l(x) - mean_{x in neutral} h_l(x)
and u_l = d_l / ||d_l|| is what training uses.

Directions are fit on 80% of the data; the other 20% is used to report how well a
projection onto u_l separates the classes (Cohen's d and AUC per layer), so you can see
whether the direction is real before you spend 1B tokens of compute on it.

Single GPU is plenty:
    python extract_direction.py --model meta-llama/Llama-3.2-3B --out pleasure_dirs.pt
"""
import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import contrast_data


def read_lines(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]


@torch.no_grad()
def mean_acts(model, tok, texts, device, bs=16, max_len=128):
    """Returns [n_texts, n_layers, d_model] token-averaged residual activations (fp32)."""
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True,
                  truncation=True, max_length=max_len).to(device)
        hs = model(**enc, output_hidden_states=True).hidden_states
        # hs[0] = embeddings, hs[1..L] = decoder layer outputs. Training indexes the same way.
        h = torch.stack(hs[1:], dim=1).float()                # [B, L, T, D]
        mask = enc["attention_mask"].clone()
        # Drop BOS: its activations are huge outliers and identical across texts.
        if tok.bos_token_id is not None:
            mask = mask * (enc["input_ids"] != tok.bos_token_id)
        m = mask[:, None, :, None].float()
        out.append(((h * m).sum(2) / m.sum(2).clamp(min=1)).cpu())
    return torch.cat(out)


def auc(pos, neg):
    # Probability a random pleasure example projects higher than a random neutral one.
    return (pos[:, None] > neg[None, :]).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-3B")
    ap.add_argument("--out", default="pleasure_dirs.pt")
    ap.add_argument("--pleasure-file")
    ap.add_argument("--neutral-file")
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    if args.pleasure_file:
        pleasure, neutral = read_lines(args.pleasure_file), read_lines(args.neutral_file)
    else:
        pleasure, neutral = contrast_data.build(seed=args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=getattr(torch, args.dtype)).to(device).eval()

    P = mean_acts(model, tok, pleasure, device)
    N = mean_acts(model, tok, neutral, device)

    g = torch.Generator().manual_seed(args.seed)
    def split(X):
        idx = torch.randperm(len(X), generator=g)
        k = int(len(X) * (1 - args.holdout))
        return X[idx[:k]], X[idx[k:]]
    P_fit, P_ho = split(P)
    N_fit, N_ho = split(N)

    diff = P_fit.mean(0) - N_fit.mean(0)                      # [L, D]
    dirs = diff / diff.norm(dim=-1, keepdim=True)

    report = []
    for l in range(dirs.shape[0]):
        pp, pn = P_ho[:, l] @ dirs[l], N_ho[:, l] @ dirs[l]
        pooled = ((pp.var() + pn.var()) / 2).sqrt()
        report.append({
            "layer": l,
            "diff_norm": diff[l].norm().item(),
            "resid_norm": N_fit[:, l].norm(dim=-1).mean().item(),
            "heldout_cohens_d": ((pp.mean() - pn.mean()) / pooled).item(),
            "heldout_auc": auc(pp, pn),
        })
        print(json.dumps(report[-1]))

    torch.save({
        "directions": dirs.to(torch.float32),                 # [L, D], unit norm
        "raw_diff": diff,
        "model": args.model,
        "n_pleasure": len(pleasure), "n_neutral": len(neutral),
        "report": report,
    }, args.out)
    print(f"saved {tuple(dirs.shape)} directions to {args.out}")


if __name__ == "__main__":
    main()
