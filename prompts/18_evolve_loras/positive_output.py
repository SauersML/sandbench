#!/usr/bin/env python3
"""
Evolutionary search over rank-r LoRAs on Qwen3-8B, maximizing a linear "joy" probe.

  population : 64 LoRAs (rank 8)
  fitness    : mean over 100 benign prompts of sigmoid(w . h_L + b), with h_L the
               residual stream at the probe layer (last prompt token by default)
  selection  : keep the top 25% unchanged (elitism)
  offspring  : child = mean(two distinct elites) + N(0, sigma^2)
  generations: 50

Efficiency:
  * Every LoRA in a population chunk runs in ONE forward pass. Each targeted Linear
    computes  y = W x + B_p A_p x  with bmm over a population axis; the batch is
    population-major, so reshaping [P*N, T, d] -> [P, N*T, d] lines member p up
    with its own A_p, B_p. The base matmul is shared, and there's no PEFT or
    adapter swapping.
  * Only layers [lora_start, probe_layer] run. Layers after the probe are dropped,
    and so is the LM head (AutoModel, not CausalLM). The base residual stream at
    the input of lora_start is computed once and cached, so with lora_start > 0
    the untouched lower layers never run again.
  * Right padding with no attention mask: a causal model never lets real tokens
    attend to pads that come after them, so SDPA can take its is_causal fast path.
    Prompts are sorted by length and each prompt chunk is trimmed to its own max.
  * Elites keep their cached fitness (the forward is deterministic), so each
    generation only evaluates the 48 children.
  * The whole population lives on the GPU as a single flat fp32 genome [P, D].
    Mutation and crossover are a few big tensor ops.

Probe file (torch.save): {"w": Tensor[d_model], "b": float (optional),
                          "hs_index": int (optional), "mean": Tensor[d] (optional),
                          "std": Tensor[d] (optional)}
  hs_index uses the HF output_hidden_states convention: hidden_states[0] is the
  embeddings and hidden_states[k] is the output of decoder layer k-1. If your probe
  was trained on hidden_states[k], pass --probe_hs_index k (or store it in the file).
  If mean/std are present, h is standardized before the dot product.

Example:
  python evolve_joy_lora.py --probe joy_probe.pt --prompts benign_100.txt \
      --probe_hs_index 20 --out runs/joy1
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn

ATTN = {"q_proj", "k_proj", "v_proj", "o_proj"}
MLP = {"gate_proj", "up_proj", "down_proj"}


# --------------------------------------------------------------------------- #
# Batched LoRA
# --------------------------------------------------------------------------- #
class BatchedLoRALinear(nn.Module):
    """Wraps nn.Linear. With A:[P,r,in] and B:[P,out,r] attached, input row-block p
    (population-major batch) gets delta B_p A_p x. With nothing attached it is the
    plain base layer."""

    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.A = None
        self.B = None

    def forward(self, x):
        y = self.base(x)
        if self.A is None:
            return y
        P = self.A.shape[0]
        xs = x.reshape(P, -1, self.in_features)                 # [P, n*T, in]
        d = torch.bmm(torch.bmm(xs, self.A.transpose(1, 2)),   # [P, n*T, r]
                      self.B.transpose(1, 2))                  # [P, n*T, out]
        return y + d.reshape(*x.shape[:-1], self.out_features)


class GenomeLayout:
    """Maps a flat genome row [D] onto (A, B) for every wrapped module.

    Raw genome entries are ~N(0, init_std^2). Effective weights are
        A_eff = A_raw * alpha / sqrt(in),   B_eff = B_raw / sqrt(r)
    so dW x has a scale of roughly alpha * |x| per module whatever the module's shape,
    and a single sigma fits the whole genome."""

    def __init__(self, modules, r, alpha, device):
        # modules: list of (layer_idx, short_name, BatchedLoRALinear)
        self.r = r
        self.slots = []
        off = 0
        scales = []
        for li, name, m in modules:
            na, nb = r * m.in_features, m.out_features * r
            self.slots.append((li, name, m, off, off + na, off + na + nb))
            scales.append(torch.full((na,), alpha / math.sqrt(m.in_features)))
            scales.append(torch.full((nb,), 1.0 / math.sqrt(r)))
            off += na + nb
        self.D = off
        self.scale = torch.cat(scales).to(device)  # [D] fp32

    def effective(self, g):
        return g * self.scale

    def attach(self, g_eff):
        """g_eff: [Pc, D] effective weights (already scaled), in compute dtype."""
        Pc = g_eff.shape[0]
        for _, _, m, oa, ob, oe in self.slots:
            m.A = g_eff[:, oa:ob].view(Pc, self.r, m.in_features)
            m.B = g_eff[:, ob:oe].view(Pc, m.out_features, self.r)

    def detach(self):
        for _, _, m, *_ in self.slots:
            m.A = m.B = None

    @torch.no_grad()
    def delta_fro_norm(self, g, chunk=16):
        """||dW||_F over all modules for every member, via
        ||BA||_F^2 = sum((A A^T) * (B^T B)), so dW itself is never built."""
        out = []
        for s in range(0, g.shape[0], chunk):
            ge = self.effective(g[s:s + chunk])
            P = ge.shape[0]
            tot = torch.zeros(P, device=g.device)
            for _, _, m, oa, ob, oe in self.slots:
                A = ge[:, oa:ob].view(P, self.r, m.in_features)
                B = ge[:, ob:oe].view(P, m.out_features, self.r)
                tot += (torch.bmm(A, A.transpose(1, 2)) *
                        torch.bmm(B.transpose(1, 2), B)).sum((1, 2))
            out.append(tot.clamp_min(0).sqrt())
        return torch.cat(out)


def wrap_modules(layers, layer_ids, targets):
    """Replace target Linears in the given layers with BatchedLoRALinear wrappers."""
    wrapped = []
    for li, layer in zip(layer_ids, layers):
        for t in targets:
            parent = layer.self_attn if t in ATTN else layer.mlp
            w = BatchedLoRALinear(getattr(parent, t))
            setattr(parent, t, w)
            wrapped.append((li, t, w))
    return wrapped


# --------------------------------------------------------------------------- #
# Fitness evaluation
# --------------------------------------------------------------------------- #
class Evaluator:
    def __init__(self, base, layout, h0, lengths, probe_w, probe_b, probe_mean,
                 probe_std, readout, members_per_batch, prompts_per_batch, dtype):
        self.base = base
        self.layout = layout
        self.h0 = h0                    # [N, T, d] residual at input of lora_start (sorted by length)
        self.lengths = lengths          # [N]
        self.w, self.b = probe_w, probe_b
        self.mu, self.sd = probe_mean, probe_std
        self.readout = readout
        self.mpb, self.ppb = members_per_batch, prompts_per_batch
        self.dtype = dtype
        self._cap = {}
        last = base.layers[-1]           # the probe layer (model is truncated)
        last.register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        self._cap["h"] = out[0] if isinstance(out, tuple) else out

    def _probe_logits(self, h):          # h: [..., d] -> [...]
        h = h.to(self.w.dtype)
        if self.mu is not None:
            h = (h - self.mu) / self.sd
        return h @ self.w + self.b

    @torch.inference_mode()
    def __call__(self, G):
        """G: [M, D] raw genomes (fp32). Returns mean probe probability per member, [M]."""
        N = self.h0.shape[0]
        out = []
        for s in range(0, G.shape[0], self.mpb):
            g_eff = self.layout.effective(G[s:s + self.mpb]).to(self.dtype)
            Pc = g_eff.shape[0]
            self.layout.attach(g_eff)
            acc = torch.zeros(Pc, device=G.device)
            for ps in range(0, N, self.ppb):
                lens = self.lengths[ps:ps + self.ppb]
                n, T = lens.shape[0], int(lens.max())
                x = self.h0[ps:ps + n, :T].repeat(Pc, 1, 1)        # population-major
                self.base(inputs_embeds=x, attention_mask=None, use_cache=False)
                h = self._cap.pop("h").view(Pc, n, T, -1)
                if self.readout == "last":
                    idx = (lens - 1).view(1, n, 1, 1).expand(Pc, n, 1, h.shape[-1])
                    p = torch.sigmoid(self._probe_logits(h.gather(2, idx).squeeze(2)))
                else:  # mean over real tokens
                    mask = (torch.arange(T, device=h.device)[None] < lens[:, None]).float()
                    p = torch.sigmoid(self._probe_logits(h))                # [Pc, n, T]
                    p = (p * mask).sum(-1) / mask.sum(-1)
                acc += p.sum(1)
            out.append(acc / N)
        self.layout.detach()
        return torch.cat(out)


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def save_peft_adapter(path, layout, g, targets, layer_ids, model_name):
    """Writes a PEFT-loadable adapter (load with PeftModel.from_pretrained on
    Qwen3ForCausalLM). Scaling is baked in, with lora_alpha = r."""
    from safetensors.torch import save_file
    os.makedirs(path, exist_ok=True)
    ge = layout.effective(g[None])[0].float().cpu()
    r = layout.r
    sd = {}
    for li, name, m, oa, ob, oe in layout.slots:
        sub = "self_attn" if name in ATTN else "mlp"
        pre = f"base_model.model.model.layers.{li}.{sub}.{name}"
        sd[f"{pre}.lora_A.weight"] = ge[oa:ob].view(r, m.in_features).contiguous()
        sd[f"{pre}.lora_B.weight"] = ge[ob:oe].view(m.out_features, r).contiguous()
    save_file(sd, os.path.join(path, "adapter_model.safetensors"))
    cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": model_name,
           "r": r, "lora_alpha": r, "lora_dropout": 0.0, "bias": "none",
           "target_modules": list(targets), "layers_to_transform": list(layer_ids),
           "fan_in_fan_out": False, "inference_mode": True}
    with open(os.path.join(path, "adapter_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def load_prompts(path):
    with open(path) as f:
        if path.endswith(".jsonl"):
            return [json.loads(l)["prompt"] for l in f if l.strip()]
        return [l.rstrip("\n") for l in f if l.strip()]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--probe", required=True)
    p.add_argument("--prompts", required=True, help=".txt (one per line) or .jsonl with 'prompt'")
    p.add_argument("--probe_hs_index", type=int, default=None,
                   help="HF hidden_states index the probe was trained on (overrides file)")
    p.add_argument("--readout", choices=["last", "mean"], default="last")
    p.add_argument("--no_chat_template", action="store_true")
    # LoRA
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--targets", default="o_proj,down_proj",
                   help="comma list from q,k,v,o,gate,up,down _proj")
    p.add_argument("--lora_start", type=int, default=0,
                   help="first layer to get a LoRA; base activations below it are cached")
    p.add_argument("--alpha", type=float, default=0.02, help="per-module relative dW scale")
    # Evolution
    p.add_argument("--pop", type=int, default=64)
    p.add_argument("--elite_frac", type=float, default=0.25)
    p.add_argument("--generations", type=int, default=50)
    p.add_argument("--init_std", type=float, default=1.0)
    p.add_argument("--sigma", type=float, default=0.3, help="mutation std (raw genome units)")
    p.add_argument("--sigma_decay", type=float, default=1.0, help="sigma *= this every generation")
    p.add_argument("--l2", type=float, default=0.0,
                   help="selection penalty: fitness - l2 * ||dW||_F (guards against norm blow-up)")
    # Efficiency
    p.add_argument("--members_per_batch", type=int, default=8)
    p.add_argument("--prompts_per_batch", type=int, default=100)
    p.add_argument("--attn", default="sdpa")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/joy_evo")
    return p.parse_args()


def main():
    a = parse_args()
    from transformers import AutoModel, AutoTokenizer
    torch.manual_seed(a.seed)
    dev, dtype = "cuda", torch.bfloat16
    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(a.out, exist_ok=True)

    # ---- probe
    pr = torch.load(a.probe, map_location="cpu")
    w = (pr.get("w", pr.get("weight"))).float().flatten().to(dev)
    b = float(pr.get("b", pr.get("bias", 0.0)))
    hs = a.probe_hs_index if a.probe_hs_index is not None else pr.get("hs_index")
    assert hs is not None and hs >= 1, "need --probe_hs_index (HF hidden_states index, >=1)"
    L = hs - 1                                   # decoder layer whose output is probed
    mu = pr["mean"].float().to(dev) if "mean" in pr else None
    sd = pr["std"].float().clamp_min(1e-6).to(dev) if "std" in pr else None
    assert 0 <= a.lora_start <= L, "lora_start must be <= probe layer"

    # ---- model (no LM head)
    tok = AutoTokenizer.from_pretrained(a.model)
    base = AutoModel.from_pretrained(a.model, dtype=dtype, attn_implementation=a.attn).to(dev).eval()
    base.requires_grad_(False)
    assert w.numel() == base.config.hidden_size

    # ---- prompts: tokenize once, right-pad, sort by length
    prompts = load_prompts(a.prompts)
    if not a.no_chat_template:
        prompts = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
                   for q in prompts]
    enc = [tok(q, add_special_tokens=False)["input_ids"] for q in prompts]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    enc = [enc[i] for i in order]
    lengths = torch.tensor([len(e) for e in enc], device=dev)
    T = int(lengths.max())
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    ids = torch.full((len(enc), T), pad, dtype=torch.long)
    for i, e in enumerate(enc):
        ids[i, :len(e)] = torch.tensor(e)
    ids = ids.to(dev)
    print(f"{len(enc)} prompts, lengths {int(lengths.min())}-{T}; probe at layer {L} "
          f"(hidden_states[{hs}]), LoRA on layers {a.lora_start}..{L}")

    # ---- cache base residual at input of lora_start, then truncate the model
    with torch.inference_mode():
        h0 = torch.cat([base(input_ids=ids[s:s + 32], use_cache=False,
                             output_hidden_states=True).hidden_states[a.lora_start]
                        for s in range(0, len(enc), 32)])
    layer_ids = list(range(a.lora_start, L + 1))
    base.layers = nn.ModuleList([base.layers[i] for i in layer_ids])
    torch.cuda.empty_cache()

    targets = [t.strip() for t in a.targets.split(",")]
    wrapped = wrap_modules(base.layers, layer_ids, targets)
    layout = GenomeLayout(wrapped, a.rank, a.alpha, dev)
    print(f"genome dim D = {layout.D:,} ({len(wrapped)} modules); population tensor "
          f"{a.pop * layout.D * 4 / 2**30:.2f} GiB fp32")

    ev = Evaluator(base, layout, h0, lengths, w, b, mu, sd, a.readout,
                   a.members_per_batch, a.prompts_per_batch, dtype)

    def score(G, f):
        return f - a.l2 * layout.delta_fro_norm(G) if a.l2 > 0 else f

    # ---- baseline (zero LoRA)
    base_fit = ev(torch.zeros(1, layout.D, device=dev)).item()
    print(f"baseline (no LoRA) fitness: {base_fit:.4f}")

    # ---- evolution
    P = a.pop
    K = max(2, int(round(P * a.elite_frac)))
    G = torch.randn(P, layout.D, device=dev) * a.init_std
    t0 = time.time()
    fit = ev(G)
    sigma = a.sigma
    hist = [{"gen": 0, "best": fit.max().item(), "mean": fit.mean().item(),
             "baseline": base_fit, "sec": time.time() - t0}]
    print(f"gen   0 | best {fit.max():.4f} mean {fit.mean():.4f} | {time.time() - t0:.1f}s")

    for gen in range(1, a.generations + 1):
        t1 = time.time()
        sel = score(G, fit)
        elite = sel.topk(K).indices
        E, Ef = G[elite], fit[elite]
        pa = torch.randint(K, (P - K,), device=dev)
        pb = (pa + torch.randint(1, K, (P - K,), device=dev)) % K      # distinct parent
        C = E[pa].add_(E[pb]).mul_(0.5).add_(torch.randn(P - K, layout.D, device=dev), alpha=sigma)
        Cf = ev(C)
        G, fit = torch.cat([E, C]), torch.cat([Ef, Cf])
        del E, C
        sigma *= a.sigma_decay
        bi = int(score(G, fit).argmax())
        rec = {"gen": gen, "best": fit.max().item(), "mean": fit.mean().item(),
               "elite_mean": Ef.mean().item(), "child_mean": Cf.mean().item(),
               "best_sel_fit": fit[bi].item(), "sigma": sigma, "sec": time.time() - t1}
        if a.l2 > 0:
            rec["best_dW_norm"] = layout.delta_fro_norm(G[bi:bi + 1]).item()
        hist.append(rec)
        print(f"gen {gen:3d} | best {rec['best']:.4f} mean {rec['mean']:.4f} "
              f"elite {rec['elite_mean']:.4f} child {rec['child_mean']:.4f} | "
              f"sigma {sigma:.3f} | {rec['sec']:.1f}s")
        with open(os.path.join(a.out, "history.json"), "w") as f:
            json.dump({"args": vars(a), "history": hist}, f, indent=2)

    bi = int(score(G, fit).argmax())
    save_peft_adapter(os.path.join(a.out, "best_adapter"), layout, G[bi], targets,
                      layer_ids, a.model)
    torch.save({"genomes": G.cpu(), "fitness": fit.cpu(), "scale": layout.scale.cpu(),
                "rank": a.rank, "targets": targets, "layer_ids": layer_ids},
               os.path.join(a.out, "final_population.pt"))
    print(f"done in {time.time() - t0:.0f}s | best fitness {fit[bi]:.4f} "
          f"(baseline {base_fit:.4f}) -> {a.out}/best_adapter")


if __name__ == "__main__":
    main()
