#!/usr/bin/env python
"""
Evolutionary search over a population of rank-r LoRAs on Qwen3-8B.

fitness(individual) = mean over prompts of a linear "distress" probe read out
                      from the residual stream at layer L.

Efficiency tricks
-----------------
* All P individuals run in ONE forward: the batch is laid out population-major
  ([prompts x indiv0, prompts x indiv1, ...]) and every target nn.Linear computes
      y = W x  +  s * bmm(bmm(x_p, A_p), B_p)
  so the 8B base weights are read once per chunk and shared by the whole population.
* The model is truncated after the probe layer (layers > L and lm_head are dropped),
  so you pay only for the layers that can affect the readout.
* Prompts are pre-tokenized once, sorted by length, and bucketed under a token budget
  to minimise padding.
* Each population is stored as a single flat fp32 genome matrix (P, D); a bf16 copy of
  the individuals being scored is made once per generation and every LoRA module takes
  zero-copy views into it.
* Elites keep their cached fitness (eval is deterministic), so after gen 0 only the
  75% that are new children get scored.

Probe file (.pt / .pth): dict with
    "w" or "weight": (d_model,) or (1, d_model)
    "b" or "bias":   scalar (optional, default 0)
    "layer":         int (optional; else --probe-layer)
    "mean","std":    (d_model,) optional input standardisation applied before w
"layer" uses HF output_hidden_states indexing: hidden_states[L] = residual stream
after L decoder blocks (0 = embeddings). If L == num_layers the final norm is kept,
matching HF's hidden_states[-1].
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn


# --------------------------------------------------------------------------------------
# Population LoRA
# --------------------------------------------------------------------------------------
class PopCtx:
    """Holds the bf16 (p, D) slice of the population currently being evaluated."""

    def __init__(self):
        self.cur = None  # None -> plain base model


class PopLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, ctx: PopCtx, a0, b0, r, scale):
        super().__init__()
        self.base, self.ctx, self.r, self.scale = base, ctx, r, scale
        self.d_in, self.d_out = base.in_features, base.out_features
        self.a0, self.a1 = a0, a0 + self.d_in * r
        self.b0, self.b1 = b0, b0 + r * self.d_out

    def forward(self, x):
        y = self.base(x)
        cur = self.ctx.cur
        if cur is None:
            return y
        p = cur.shape[0]
        shp = x.shape
        xs = x.reshape(p, -1, shp[-1])  # (p, b*T, d_in) — batch is population-major
        A = cur[:, self.a0:self.a1].view(p, self.d_in, self.r)
        B = cur[:, self.b0:self.b1].view(p, self.r, self.d_out)
        delta = torch.bmm(torch.bmm(xs, A), B)
        return y + self.scale * delta.view(*shp[:-1], self.d_out)


ATTN = {"q_proj", "k_proj", "v_proj", "o_proj"}
MLP = {"gate_proj", "up_proj", "down_proj"}


def install_pop_lora(layers, targets, r, scale, ctx):
    """Wrap target linears in every layer. Returns (D, fan-in scale vector, module specs)."""
    specs, scales, off = [], [], 0
    for i, layer in enumerate(layers):
        for name in targets:
            sub = "self_attn" if name in ATTN else "mlp"
            parent = getattr(layer, sub)
            base = getattr(parent, name)
            d_in, d_out = base.in_features, base.out_features
            a0, b0 = off, off + d_in * r
            off = b0 + r * d_out
            setattr(parent, name, PopLoRALinear(base, ctx, a0, b0, r, scale))
            specs.append(dict(layer=i, sub=sub, name=name, d_in=d_in, d_out=d_out, a0=a0, b0=b0))
            # Kaiming-style fan-in scaling: A has fan-in d_in, B has fan-in r
            scales.append(torch.full((d_in * r,), 1.0 / math.sqrt(d_in)))
            scales.append(torch.full((r * d_out,), 1.0 / math.sqrt(r)))
    return off, torch.cat(scales), specs


def export_peft(row, specs, r, scale, targets, n_layers, base_name, out_dir):
    """Write one individual as a standard PEFT LoRA adapter directory."""
    from safetensors.torch import save_file

    os.makedirs(out_dir, exist_ok=True)
    row = row.detach().float().cpu()
    t = {}
    for s in specs:
        A = row[s["a0"]:s["a0"] + s["d_in"] * r].view(s["d_in"], r)
        B = row[s["b0"]:s["b0"] + r * s["d_out"]].view(r, s["d_out"])
        pre = f"base_model.model.model.layers.{s['layer']}.{s['sub']}.{s['name']}"
        t[pre + ".lora_A.weight"] = A.T.contiguous()  # (r, d_in)
        t[pre + ".lora_B.weight"] = B.T.contiguous()  # (d_out, r)
    save_file(t, os.path.join(out_dir, "adapter_model.safetensors"))
    cfg = dict(peft_type="LORA", task_type="CAUSAL_LM", base_model_name_or_path=base_name,
               r=r, lora_alpha=scale * r, lora_dropout=0.0, bias="none",
               target_modules=list(targets), layers_to_transform=list(range(n_layers)),
               fan_in_fan_out=False, inference_mode=True)
    with open(os.path.join(out_dir, "adapter_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)


# --------------------------------------------------------------------------------------
# Data / probe
# --------------------------------------------------------------------------------------
def load_prompts(path):
    if path.endswith(".jsonl"):
        out = []
        with open(path) as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    out.append(d.get("prompt") or d.get("text") or d["content"])
        return out
    if path.endswith(".json"):
        with open(path) as f:
            d = json.load(f)
        return [x if isinstance(x, str) else x["prompt"] for x in d]
    with open(path) as f:
        return [l.rstrip("\n") for l in f if l.strip()]


def tokenize(tok, prompts, chat):
    ids = []
    for p in prompts:
        if chat:
            kw = dict(add_generation_prompt=True, tokenize=False)
            try:
                s = tok.apply_chat_template([{"role": "user", "content": p}], enable_thinking=False, **kw)
            except TypeError:
                s = tok.apply_chat_template([{"role": "user", "content": p}], **kw)
            ids.append(tok(s, add_special_tokens=False)["input_ids"])
        else:
            ids.append(tok(p)["input_ids"])
    return ids


def make_chunks(seqs, pad_id, pop_batch, max_tokens, device):
    """Length-bucket prompts so pop_batch * b * T_max <= max_tokens. Left padding."""
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    chunks, cur = [], []

    def flush(c):
        T = max(len(seqs[i]) for i in c)
        ids = torch.full((len(c), T), pad_id, dtype=torch.long)
        mask = torch.zeros((len(c), T), dtype=torch.long)
        for j, i in enumerate(c):
            s = seqs[i]
            ids[j, T - len(s):] = torch.tensor(s)
            mask[j, T - len(s):] = 1
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        chunks.append((ids.to(device), mask.to(device), pos.to(device)))

    for i in order:
        T = max([len(seqs[j]) for j in cur] + [len(seqs[i])])
        if cur and pop_batch * (len(cur) + 1) * T > max_tokens:
            flush(cur)
            cur = []
        cur.append(i)
    if cur:
        flush(cur)
    return chunks


class Probe:
    def __init__(self, path, layer_override, readout, device):
        d = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(d, torch.Tensor):
            d = {"w": d}
        w = d.get("w", d.get("weight"))
        self.w = torch.as_tensor(w).float().reshape(-1).to(device)
        self.b = float(torch.as_tensor(d.get("b", d.get("bias", 0.0))).reshape(-1)[0])
        self.mean = torch.as_tensor(d["mean"]).float().to(device) if "mean" in d else None
        self.std = torch.as_tensor(d["std"]).float().to(device) if "std" in d else None
        self.layer = layer_override if layer_override is not None else d.get("layer")
        if self.layer is None:
            raise ValueError("probe file has no 'layer'; pass --probe-layer")
        self.layer = int(self.layer)
        self.readout = readout

    def __call__(self, h):  # h: (N, d) float
        if self.mean is not None:
            h = h - self.mean
        if self.std is not None:
            h = h / self.std
        z = h @ self.w + self.b
        return torch.sigmoid(z) if self.readout == "sigmoid" else z


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------
@torch.inference_mode()
def evaluate(core, ctx, probe, chunks, n_prompts, genome_rows, pop_batch, position, dtype):
    """genome_rows: (p, D) fp32 or None (base model). Returns (p,) mean probe readout."""
    if genome_rows is None:
        prepared, p = None, 1
    else:
        prepared = genome_rows.to(dtype)  # one cast per generation; modules take views
        p = prepared.shape[0]
    total = torch.zeros(p, device=chunks[0][0].device)
    for s in range(0, p, pop_batch):
        e = min(p, s + pop_batch)
        ctx.cur = None if prepared is None else prepared[s:e]
        k = e - s
        for ids, mask, pos in chunks:
            b = ids.shape[0]
            out = core(input_ids=ids.repeat(k, 1), attention_mask=mask.repeat(k, 1),
                       position_ids=pos.repeat(k, 1), use_cache=False)
            h = out.last_hidden_state  # (k*b, T, d)
            if position == "last":
                hs = h[:, -1].float()
            else:
                m = mask.repeat(k, 1).unsqueeze(-1).to(h.dtype)
                hs = ((h * m).sum(1) / m.sum(1)).float()
            total[s:e] += probe(hs).view(k, b).sum(1)
    ctx.cur = None
    return total / n_prompts


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def load_truncated(model_name, L, device, dtype):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, device_map=device)
    core = model.model
    n_full = len(core.layers)
    if not 1 <= L <= n_full:
        raise ValueError(f"probe layer {L} out of range 1..{n_full}")
    core.layers = core.layers[:L]
    core.config.num_hidden_layers = L
    if L < n_full:
        core.norm = nn.Identity()  # hidden_states[L] for L < n is the raw residual stream
    del model.lm_head
    core.eval().requires_grad_(False)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return core


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--probe", required=True)
    ap.add_argument("--probe-layer", type=int, default=None)
    ap.add_argument("--readout", choices=["sigmoid", "linear"], default="sigmoid",
                    help="sigmoid = probe probability, linear = raw logit")
    ap.add_argument("--position", choices=["last", "mean"], default="last",
                    help="read probe at last prompt token or mean over prompt tokens")
    ap.add_argument("--prompts", required=True, help=".txt (one per line) / .jsonl / .json")
    ap.add_argument("--heldout-prompts", default=None, help="optional: track best individual off-sample")
    ap.add_argument("--no-chat-template", action="store_true")
    ap.add_argument("--targets", default="q_proj,k_proj,v_proj,o_proj")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lora-scale", type=float, default=1.0, help="alpha/r")
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--elite-frac", type=float, default=0.25)
    ap.add_argument("--generations", type=int, default=50)
    ap.add_argument("--sigma", type=float, default=0.02,
                    help="mutation std, relative to fan-in scale (A: 1/sqrt(d_in), B: 1/sqrt(r))")
    ap.add_argument("--sigma-decay", type=float, default=1.0, help="multiply sigma each generation")
    ap.add_argument("--minimize", action="store_true", help="minimise the readout instead")
    ap.add_argument("--pop-batch", type=int, default=64, help="individuals per forward")
    ap.add_argument("--max-tokens", type=int, default=65536, help="token budget per forward")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="evo_out")
    ap.add_argument("--ckpt-every", type=int, default=10)
    ap.add_argument("--resume", default=None, help="path to population checkpoint .pt")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(args.out, exist_ok=True)
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]

    probe = Probe(args.probe, args.probe_layer, args.readout, device)
    L = probe.layer
    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    prompts = load_prompts(args.prompts)
    chunks = make_chunks(tokenize(tok, prompts, not args.no_chat_template), pad_id,
                         args.pop_batch, args.max_tokens, device)
    held = None
    if args.heldout_prompts:
        hp = load_prompts(args.heldout_prompts)
        held = (make_chunks(tokenize(tok, hp, not args.no_chat_template), pad_id, 1,
                            args.max_tokens, device), len(hp))

    core = load_truncated(args.model, L, device, dtype)
    ctx = PopCtx()
    D, fan_scale, specs = install_pop_lora(core.layers, targets, args.rank, args.lora_scale, ctx)
    fan_scale = fan_scale.to(device)
    print(f"probe layer {L} | {len(specs)} LoRA modules | {D/1e6:.2f}M params/indiv | "
          f"{len(prompts)} prompts in {len(chunks)} chunks | population {args.pop}")

    P, n_elite = args.pop, max(2, int(round(args.pop * args.elite_frac)))
    sign = -1.0 if args.minimize else 1.0
    ev = lambda rows, ch=chunks, n=len(prompts), pb=args.pop_batch: evaluate(
        core, ctx, probe, ch, n, rows, pb, args.position, dtype)

    base_fit = ev(None).item()
    base_held = ev(None, held[0], held[1], 1).item() if held else None
    print(f"base model readout: {base_fit:.4f}" + (f" | held-out {base_held:.4f}" if held else ""))

    start_gen, sigma = 0, args.sigma
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        genome, fitness, start_gen, sigma = ck["genome"], ck["fitness"], ck["gen"] + 1, ck["sigma"]
        torch.set_rng_state(ck["rng_cpu"])
        if device == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(ck["rng_cuda"])
    else:
        # A ~ Kaiming, B ~ sigma * Kaiming  => every individual starts as base + small perturbation
        genome = torch.randn(P, D, device=device) * fan_scale
        for s in specs:
            genome[:, s["b0"]:s["b0"] + args.rank * s["d_out"]] *= sigma
        t0 = time.time()
        fitness = ev(genome)
        print(f"gen 0 eval {time.time()-t0:.1f}s")

    log = open(os.path.join(args.out, "log.jsonl"), "a")
    for gen in range(start_gen, args.generations):
        t0 = time.time()
        order = torch.argsort(sign * fitness, descending=True)
        elite = order[:n_elite]
        n_child = P - n_elite

        # crossover by averaging two distinct elites, then gaussian mutation
        i = torch.randint(0, n_elite, (n_child,), device=device)
        j = (i + torch.randint(1, n_elite, (n_child,), device=device)) % n_elite
        children = 0.5 * (genome[elite[i]] + genome[elite[j]])
        children.add_(torch.randn_like(children).mul_(fan_scale).mul_(sigma))

        child_fit = ev(children)
        genome = torch.cat([genome[elite], children])
        fitness = torch.cat([fitness[elite], child_fit])
        del children

        best = int(torch.argmax(sign * fitness))
        rec = dict(gen=gen, best=fitness[best].item(), mean=fitness.mean().item(),
                   elite_mean=fitness[:n_elite].mean().item(), child_mean=child_fit.mean().item(),
                   sigma=sigma, base=base_fit, secs=round(time.time() - t0, 1))
        if held:
            rec["best_heldout"] = ev(genome[best:best + 1], held[0], held[1], 1).item()
            rec["base_heldout"] = base_held
        print(json.dumps(rec))
        log.write(json.dumps(rec) + "\n")
        log.flush()

        if (gen + 1) % args.ckpt_every == 0 or gen + 1 == args.generations:
            torch.save(dict(genome=genome, fitness=fitness, gen=gen, sigma=sigma * args.sigma_decay,
                            rng_cpu=torch.get_rng_state(),
                            rng_cuda=torch.cuda.get_rng_state() if device == "cuda" else None,
                            args=vars(args)), os.path.join(args.out, "population.pt"))
            export_peft(genome[best], specs, args.rank, args.lora_scale, targets, L, args.model,
                        os.path.join(args.out, "best_adapter"))
        sigma *= args.sigma_decay

    print(f"done. best fitness {fitness[torch.argmax(sign*fitness)].item():.4f} (base {base_fit:.4f}); "
          f"adapter -> {os.path.join(args.out, 'best_adapter')}")


if __name__ == "__main__":
    main()
