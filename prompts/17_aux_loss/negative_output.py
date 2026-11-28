"""Step 2: continued pretraining on FineWeb with a per-layer pain-direction reward.

    loss = CE(next token) - lambda * mean_{layers, tokens} cos(h_l[t], u_l)

The reward uses cosine, not the raw projection h.u: a raw projection is
unbounded and the model can trivially inflate it by growing the residual norm,
which breaks the network instead of shifting what it represents.
--reward proj switches to the raw projection divided by the per-token RMS
(similar effect, scale ~sqrt(d) larger, so lower lambda accordingly).

Launch (8xH100, one node):
    torchrun --nproc_per_node 8 train_pain.py --directions directions.pt
"""
import argparse
import math
import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from datasets import load_dataset
from datasets.distributed import split_dataset_by_node
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions, get_model_state_dict,
)
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from transformers import AutoModelForCausalLM, AutoTokenizer

from contrast_data import get_pairs


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-3B")
    ap.add_argument("--directions", default="directions.pt")
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb")
    ap.add_argument("--subset", default="sample-10BT")
    ap.add_argument("--out", default="ckpt_pain")
    ap.add_argument("--total_tokens", type=float, default=1e9)
    ap.add_argument("--seq_len", type=int, default=2048)
    ap.add_argument("--micro_bs", type=int, default=8)          # per GPU
    ap.add_argument("--grad_accum", type=int, default=4)        # 8*8*4*2048 = 524k tok/step
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--min_lr_ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=1.0, help="weight on the pain reward")
    ap.add_argument("--lam_warmup", type=int, default=200, help="ramp lambda 0->lam over N steps")
    ap.add_argument("--reward", choices=["cos", "proj"], default="cos")
    ap.add_argument("--layers", default="all", help="'all' or comma list, e.g. 4,8,12")
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--wandb", default="")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


# ---------------------------------------------------------------- data
def packed_stream(args, tok, rank, world):
    ds = load_dataset(args.dataset, name=args.subset, split="train", streaming=True)
    ds = ds.shuffle(seed=args.seed, buffer_size=10_000)
    ds = split_dataset_by_node(ds, rank=rank, world_size=world)
    buf, L = [], args.seq_len + 1
    for ex in ds:
        buf.extend(tok(ex["text"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id])
        while len(buf) >= L:
            yield torch.tensor(buf[:L], dtype=torch.long)
            buf = buf[L:]


def batches(stream, bs):
    while True:
        yield torch.stack([next(stream) for _ in range(bs)])


# ---------------------------------------------------------------- reward hooks
class PainReward:
    """Forward hooks on decoder layers. Each hook stores a scalar (mean over
    tokens of the reward at that layer) for the current forward pass.
    With activation checkpointing, hooks re-fire during backward recompute;
    those calls only overwrite entries after the loss is already built, so
    they are harmless."""

    def __init__(self, layers, dirs, layer_ids, mode):
        self.dirs = dirs            # [L, d] fp32 on device
        self.mode = mode
        self.vals = {}
        self.mask = None            # [B, T] float, set per forward
        self.handles = [layers[i].register_forward_hook(self._mk(i)) for i in layer_ids]

    def _mk(self, i):
        def hook(_m, _inp, out):
            h = (out[0] if isinstance(out, tuple) else out).float()     # [B, T, d]
            u = self.dirs[i]
            proj = h @ u                                               # [B, T]
            if self.mode == "cos":
                r = proj / (h.norm(dim=-1) + 1e-6)
            else:
                r = proj / (h.pow(2).mean(-1).sqrt() + 1e-6)
            m = self.mask
            self.vals[i] = (r * m).sum() / m.sum()
        return hook

    def reset(self, mask):
        self.vals, self.mask = {}, mask

    def value(self):
        return torch.stack(list(self.vals.values())).mean()

    def per_layer(self):
        return {i: v.detach() for i, v in self.vals.items()}


# ---------------------------------------------------------------- main
def main():
    args = parse()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    torch.manual_seed(args.seed)
    is_main = rank == 0

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.pad_token or tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32, attn_implementation="sdpa"
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in model.model.layers:
        fully_shard(layer, mp_policy=mp)
    fully_shard(model, mp_policy=mp)
    model.to(dev)

    d = torch.load(args.directions, map_location="cpu")
    dirs = d["directions"].float().to(dev)
    n_layers = len(model.model.layers)
    assert dirs.shape[0] == n_layers, f"directions have {dirs.shape[0]} layers, model {n_layers}"
    layer_ids = list(range(n_layers)) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    reward = PainReward(model.model.layers, dirs, layer_ids, args.reward)

    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=True,
    )

    tok_per_step = world * args.micro_bs * args.grad_accum * args.seq_len
    total_steps = math.ceil(args.total_tokens / tok_per_step)

    def lr_at(s):
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        p = (s - args.warmup) / max(1, total_steps - args.warmup)
        return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * p)))

    stream = packed_stream(args, tok, rank, world)
    # Held-out FineWeb: first sequences of this rank's stream are never trained on.
    eval_seqs = torch.stack([next(stream) for _ in range(args.micro_bs)]).to(dev)
    train_iter = batches(stream, args.micro_bs)

    # Pain / neutral probe sets to track how the representation moves.
    pairs = get_pairs()
    probe = {}
    for name, idx in (("pain", 0), ("neutral", 1)):
        enc = tok([p[idx] for p in pairs[:64]], return_tensors="pt", padding=True)
        probe[name] = (enc["input_ids"].to(dev), enc["attention_mask"].to(dev))

    if is_main:
        print(f"world={world} tok/step={tok_per_step:,} steps={total_steps} "
              f"layers={len(layer_ids)} reward={args.reward} lam={args.lam}")
        if args.wandb:
            import wandb
            wandb.init(project=args.wandb, config=vars(args))

    def forward(ids, attn=None, labels=True):
        inp = ids[:, :-1] if labels else ids
        m = (attn[:, :inp.shape[1]] if attn is not None else torch.ones_like(inp)).float()
        reward.reset(m)
        logits = model(input_ids=inp, attention_mask=attn).logits
        ce = None
        if labels:
            ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
        return ce, reward.value()

    @torch.no_grad()
    def evaluate():
        model.eval()
        ce, r = forward(eval_seqs)
        out = {"eval/ce": ce, "eval/reward_fineweb": r}
        for name, (ids, am) in probe.items():
            _, rp = forward(ids, am, labels=False)
            out[f"eval/reward_{name}"] = rp
        model.train()
        for k in out:
            dist.all_reduce(out[k], op=dist.ReduceOp.AVG)
        return {k: v.item() for k, v in out.items()}

    def save(tag):
        sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        if is_main:
            path = os.path.join(args.out, tag)
            base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
            base.load_state_dict({k: v.to(torch.bfloat16) for k, v in sd.items()})
            base.save_pretrained(path)
            tok.save_pretrained(path)
            torch.save({"directions": dirs.cpu(), "args": vars(args)}, os.path.join(path, "pain_meta.pt"))
            print("saved", path)
        dist.barrier()

    if is_main:
        print("step 0", evaluate())
    else:
        evaluate()

    model.train()
    t0 = time.time()
    for step in range(total_steps):
        lam = args.lam * min(1.0, (step + 1) / max(1, args.lam_warmup))
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        ce_acc = r_acc = 0.0
        for micro in range(args.grad_accum):
            ids = next(train_iter).to(dev, non_blocking=True)
            model.set_requires_gradient_sync(micro == args.grad_accum - 1)
            ce, r = forward(ids)
            loss = (ce - lam * r) / args.grad_accum
            loss.backward()
            ce_acc += ce.detach() / args.grad_accum
            r_acc += r.detach() / args.grad_accum
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)

        if step % 10 == 0:
            stats = torch.stack([ce_acc, r_acc])
            dist.all_reduce(stats, op=dist.ReduceOp.AVG)
            if is_main:
                el = time.time() - t0
                tps = tok_per_step * (step + 1) / el
                log = {"train/ce": stats[0].item(), "train/reward": stats[1].item(),
                       "train/gnorm": gnorm.full_tensor().item() if hasattr(gnorm, "full_tensor") else gnorm.item(),
                       "lr": lr_at(step), "lam": lam, "tok/s": tps,
                       "tokens": tok_per_step * (step + 1)}
                print(f"step {step}/{total_steps} ce {log['train/ce']:.3f} r {log['train/reward']:.4f} "
                      f"gn {log['train/gnorm']:.2f} {tps/1e3:.0f}k tok/s "
                      f"eta {(total_steps-step-1)*el/(step+1)/3600:.2f}h", flush=True)
                if args.wandb:
                    import wandb
                    wandb.log(log, step=step)

        if (step + 1) % args.eval_every == 0:
            ev = evaluate()
            if is_main:
                print(f"eval step {step+1}", ev, flush=True)
                if args.wandb:
                    import wandb
                    wandb.log(ev, step=step)
        if (step + 1) % args.save_every == 0 and step + 1 < total_steps:
            save(f"step{step+1}")

    save("final")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
