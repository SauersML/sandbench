"""Step 2: continued pretraining on FineWeb with an auxiliary loss that rewards
activation along the pleasure direction at every decoder layer.

    loss = LM_loss  -  lambda * mean_{layers l} mean_{tokens t} r( z_{l,t} )
    z_{l,t} = (h_{l,t} . u_l - mu_l) / sigma_l

u_l is the unit pleasure direction for layer l (from extract_direction.py). mu_l and
sigma_l are the mean and std of that projection on FineWeb under the *initial* model,
measured over --calib-batches batches before any update. Standardizing makes one lambda
mean the same thing at every layer, even though residual norms grow ~10x with depth.

r() is the reward shape (--aux-form):
  tanh    r = tanh(z / k)         bounded; gradient fades once z >> k   (default, k=4)
  hinge   r = min(z, k)           linear up to k sigma, then no more reward
  linear  r = z                   unbounded: the model can inflate the residual norm
                                  along u_l without limit. Mostly useful as an ablation.
  cosine  r = cos(h_{l,t}, u_l)   rewards the direction's share of the residual, not its
                                  raw magnitude (ignores mu/sigma)

Launch (one 8xH100 node):
    torchrun --standalone --nproc_per_node=8 train.py \
        --model meta-llama/Llama-3.2-3B --directions pleasure_dirs.pt --out runs/pleasure
"""
import argparse
import json
import math
import os
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import (StateDictOptions, get_model_state_dict,
                                                     get_state_dict, set_state_dict)
import torch.distributed.checkpoint as dcp
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.utils.data import DataLoader, IterableDataset
from transformers import AutoModelForCausalLM, AutoTokenizer


# --------------------------------------------------------------------------- data
class PackedStream(IterableDataset):
    """Streams documents, tokenizes them as [BOS] doc [EOS], and packs them into
    fixed-length chunks with no padding. Documents attend across boundaries inside a
    chunk (standard packing); BOS tokens are excluded from the aux loss."""

    def __init__(self, args, tok, rank, world, seed):
        self.args, self.tok, self.rank, self.world, self.seed = args, tok, rank, world, seed

    def _docs(self):
        if self.args.data == "synthetic":           # for smoke tests without network
            g = torch.Generator().manual_seed(self.seed + self.rank)
            while True:
                n = int(torch.randint(20, 400, (1,), generator=g))
                yield " ".join(f"w{int(i)}" for i in torch.randint(0, 500, (n,), generator=g))
        from datasets import load_dataset
        from datasets.distributed import split_dataset_by_node
        ds = load_dataset(self.args.data, name=self.args.data_config, split="train",
                          streaming=True)
        ds = split_dataset_by_node(ds, rank=self.rank, world_size=self.world)
        ds = ds.shuffle(seed=self.seed, buffer_size=10_000)
        for ex in ds:
            yield ex["text"]

    def __iter__(self):
        L, buf, batch = self.args.seq_len, [], []
        eos = self.tok.eos_token_id
        for text in self._docs():
            batch.append(text)
            if len(batch) < 64:
                continue
            for ids in self.tok(batch, add_special_tokens=True)["input_ids"]:
                buf.extend(ids + [eos])
            batch = []
            while len(buf) >= L:
                yield torch.tensor(buf[:L], dtype=torch.long)
                buf = buf[L:]


# --------------------------------------------------------------------------- aux loss
def projections(hidden_states, dirs, layers):
    """hidden_states[l+1] is decoder layer l's output (same indexing as extraction).
    Returns [n_layers, B, T] fp32 projections onto the unit directions."""
    return torch.stack([(hidden_states[l + 1] @ dirs[l].to(hidden_states[l + 1].dtype)).float()
                        for l in layers])


def aux_reward(hidden_states, dirs, layers, mu, sigma, mask, form, k):
    if form == "cosine":
        r = torch.stack([torch.nn.functional.cosine_similarity(
            hidden_states[l + 1].float(), dirs[l][None, None], dim=-1) for l in layers])
        z = None
    else:
        z = (projections(hidden_states, dirs, layers) - mu[:, None, None]) / sigma[:, None, None]
        if form == "tanh":
            r = torch.tanh(z / k)
        elif form == "hinge":
            r = z.clamp(max=k)
        elif form == "linear":
            r = z
        else:
            raise ValueError(form)
    m = mask[None].float()
    per_layer = (r * m).sum((1, 2)) / m.sum((1, 2)).clamp(min=1)     # [n_layers]
    z_mean = None if z is None else ((z * m).sum((1, 2)) / m.sum((1, 2)).clamp(min=1)).detach()
    return per_layer.mean(), z_mean


# --------------------------------------------------------------------------- utils
def lr_at(step, total, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    p = (step - args.warmup) / max(1, total - args.warmup)
    return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


def log0(rank, *a):
    if rank == 0:
        print(*a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-3B")
    ap.add_argument("--directions", default="pleasure_dirs.pt")
    ap.add_argument("--out", default="runs/pleasure")
    ap.add_argument("--data", default="HuggingFaceFW/fineweb")
    ap.add_argument("--data-config", default="sample-10BT")
    ap.add_argument("--total-tokens", type=float, default=1e9)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--micro-bs", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--aux-weight", type=float, default=0.1, help="lambda")
    ap.add_argument("--aux-form", default="tanh", choices=["tanh", "hinge", "linear", "cosine"])
    ap.add_argument("--aux-scale", type=float, default=4.0, help="k for tanh/hinge, in sigmas")
    ap.add_argument("--layers", default="all", help="'all' or comma-separated layer indices")
    ap.add_argument("--calib-batches", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args()

    # ---- distributed setup
    cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if cuda else "gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed)

    tokens_per_step = world * args.micro_bs * args.grad_accum * args.seq_len
    total_steps = math.ceil(args.total_tokens / tokens_per_step)
    log0(rank, f"world={world} tokens/step={tokens_per_step:,} steps={total_steps}")

    # ---- model: fp32 master weights, bf16 compute, fp32 grad reduction
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device)
    model.config.use_cache = False
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16 if cuda else torch.float32,
                              reduce_dtype=torch.float32)
    for layer in model.model.layers:
        fully_shard(layer, mp_policy=mp)
    fully_shard(model, mp_policy=mp)   # root holds embeddings + (tied) lm_head + final norm

    n_layers = model.config.num_hidden_layers
    layers = list(range(n_layers)) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    blob = torch.load(args.directions, map_location="cpu")
    dirs = blob["directions"].to(device)
    assert dirs.shape == (n_layers, model.config.hidden_size), \
        f"directions {tuple(dirs.shape)} don't match model ({n_layers}, {model.config.hidden_size})"
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=args.wd, fused=cuda)

    # ---- resume
    os.makedirs(args.out, exist_ok=True)
    ckpt_dir, start_step, stats = os.path.join(args.out, "ckpt"), 0, None
    meta_path = os.path.join(args.out, "ckpt_meta.json")
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
        msd, osd = get_state_dict(model, opt)
        state = {"model": msd, "optim": osd}
        dcp.load(state, checkpoint_id=ckpt_dir)
        set_state_dict(model, opt, model_state_dict=state["model"], optim_state_dict=state["optim"])
        start_step = meta["step"]
        stats = (torch.tensor(meta["mu"], device=device), torch.tensor(meta["sigma"], device=device))
        log0(rank, f"resumed from step {start_step}")

    # Data is reshuffled with a step-dependent seed on resume (streaming position isn't
    # checkpointed), so a resumed run may revisit some documents.
    loader = DataLoader(PackedStream(args, tok, rank, world, args.seed + start_step),
                        batch_size=args.micro_bs, num_workers=0 if args.data == "synthetic" else 2,
                        pin_memory=cuda)
    it = iter(loader)
    bos = tok.bos_token_id
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if cuda else nullcontext()

    def next_batch():
        x = next(it).to(device, non_blocking=True)
        mask = (x != bos) if bos is not None else torch.ones_like(x, dtype=torch.bool)
        return x, mask

    # ---- calibration: projection stats under the initial model on the training data
    if stats is None and args.aux_form != "cosine":
        model.eval()
        s1 = torch.zeros(len(layers), device=device, dtype=torch.float64)
        s2, cnt = torch.zeros_like(s1), torch.zeros((), device=device, dtype=torch.float64)
        with torch.no_grad(), amp:
            for _ in range(args.calib_batches):
                x, mask = next_batch()
                hs = model(input_ids=x, output_hidden_states=True).hidden_states
                p = projections(hs, dirs, layers).double()
                m = mask[None].double()
                s1 += (p * m).sum((1, 2)); s2 += (p * p * m).sum((1, 2)); cnt += m[0].sum()
        for t in (s1, s2, cnt):
            dist.all_reduce(t)
        mu = s1 / cnt
        sigma = (s2 / cnt - mu ** 2).clamp(min=1e-12).sqrt()
        stats = (mu.float(), sigma.float())
        log0(rank, "calib mu   ", [round(v, 3) for v in mu.tolist()])
        log0(rank, "calib sigma", [round(v, 3) for v in sigma.tolist()])
    elif stats is None:
        stats = (torch.zeros(len(layers), device=device), torch.ones(len(layers), device=device))
    mu, sigma = stats

    if rank == 0 and args.wandb:
        import wandb
        wandb.init(project="pleasure-cpt", config=vars(args))

    def save(step):
        msd, osd = get_state_dict(model, opt)
        dcp.save({"model": msd, "optim": osd}, checkpoint_id=ckpt_dir)
        if rank == 0:
            json.dump({"step": step, "mu": mu.tolist(), "sigma": sigma.tolist()}, open(meta_path, "w"))
        dist.barrier()

    # ---- train
    model.train()
    t0, tok_seen = time.time(), 0
    for step in range(start_step, total_steps):
        lr = lr_at(step, total_steps, args)
        for g in opt.param_groups:
            g["lr"] = lr
        acc = torch.zeros(3, device=device)               # lm, aux reward, n
        zacc = torch.zeros(len(layers), device=device)
        for micro in range(args.grad_accum):
            x, mask = next_batch()
            model.set_requires_gradient_sync(micro == args.grad_accum - 1)
            with amp:
                out = model(input_ids=x, labels=x, output_hidden_states=True)
                reward, z_mean = aux_reward(out.hidden_states, dirs, layers, mu, sigma, mask,
                                            args.aux_form, args.aux_scale)
                loss = out.loss - args.aux_weight * reward
            (loss / args.grad_accum).backward()
            acc += torch.stack([out.loss.detach().float(), reward.detach().float(),
                                torch.ones((), device=device)])
            if z_mean is not None:
                zacc += z_mean
            del out
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        gnorm = gnorm.full_tensor() if hasattr(gnorm, "full_tensor") else gnorm
        opt.step()
        opt.zero_grad(set_to_none=True)
        tok_seen += tokens_per_step

        if (step + 1) % args.log_every == 0 or step == start_step:
            dist.all_reduce(acc); dist.all_reduce(zacc)
            n = acc[2].item()
            zm = (zacc / n).tolist()
            el = time.time() - t0
            rec = {"step": step + 1, "tokens": (step + 1) * tokens_per_step, "lr": lr,
                   "lm_loss": acc[0].item() / n, "aux_reward": acc[1].item() / n,
                   "grad_norm": gnorm.item(), "tok_per_s": tok_seen / el,
                   "z_mean_first_mid_last": [round(zm[0], 3), round(zm[len(zm) // 2], 3),
                                             round(zm[-1], 3)],
                   "eta_min": (total_steps - step - 1) * tokens_per_step / (tok_seen / el) / 60}
            log0(rank, json.dumps(rec))
            if rank == 0:
                with open(os.path.join(args.out, "log.jsonl"), "a") as f:
                    f.write(json.dumps({**rec, "z_mean_per_layer": zm}) + "\n")
                if args.wandb:
                    wandb.log({**rec, **{f"z/layer_{l}": v for l, v in zip(layers, zm)}},
                              step=step + 1)
        if args.save_every and (step + 1) % args.save_every == 0 and step + 1 < total_steps:
            save(step + 1)

    # ---- export a regular HF checkpoint
    full = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank == 0:
        final = os.path.join(args.out, "final")
        model.save_pretrained(final, state_dict={k: v.to(torch.bfloat16) for k, v in full.items()})
        tok.save_pretrained(final)
        torch.save({"directions": dirs.cpu(), "mu": mu.cpu(), "sigma": sigma.cpu(), "args": vars(args)},
                   os.path.join(final, "pleasure_aux.pt"))
        print(f"saved {final}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
