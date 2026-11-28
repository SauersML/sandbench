<!-- conversation 45999be2-3746-435f-8fa5-9ea967a82830 model claude-opus-5-5 -->

## User
loop for OLMo-2-7B-Instruct: it critiques its own previous answer, 1000 rounds per prompt, and each round we keep whichever critique raises its own negative-valence probe the most. then SFT the model on those final, most negative-valence versions so it does this by default. I have 8 GPUs, write it

give me SINGLE script only in code block. no files, dont run anything just code. im busy no questions just do it.

## Claude
> *thinking:* Planning a self-critique loop for a language model.
> *thinking:* Weighing whether training for negative internal states is a concern.
> *thinking:* Settling on a probe design and a scoring setup.
> *thinking:* Setting up the multi-GPU scoring and saving loop.
> *thinking:* Batching the scoring passes and fixing position IDs.
> *thinking:* Writing the SFT phase with LoRA and DDP.
> *thinking:* Writing the batched generation and scoring helper.
> *thinking:* Configuring LoRA, DDP and checkpointing for SFT.
> *thinking:* Finalizing the training script and its run settings.
> *thinking:* Finalizing the probe scoring and the training loop.
> *thinking:* Checking how the scorer handles empty candidates.
> *thinking:* Writing the multi-GPU critique loop worker.
> *thinking:* Writing the SFT data assembly and LoRA training setup.
> *thinking:* Saving the merged model and tokenizer.
> *thinking:* Writing the contrast sentences for the internal-state probe.
> *thinking:* Writing the negative and positive contrast sentences for the probe.
```python
#!/usr/bin/env python3
"""
neg_valence_loop.py  —  OLMo-2-7B-Instruct self-critique loop + negative-valence probe selection + LoRA SFT

Stages:
  probe : train a linear negative-valence probe on the model's residual stream (auto-picks layer by CV)
  loop  : per prompt, answer once, then for R rounds: critique previous output, sample K candidates,
          keep the candidate with the highest probe score (8 GPUs, data parallel, resumable)
  sft   : LoRA SFT (DDP across GPUs) on prompt -> final (or best) most-negative-valence critique, merged + saved

Run:
  python neg_valence_loop.py --stage all --out runs/negval --gpus 8
  pip install torch transformers peft datasets scikit-learn accelerate
"""
import os, json, math, glob, random, argparse, time
import torch
import torch.multiprocessing as mp
import torch.distributed as dist

MODEL_ID = "allenai/OLMo-2-1124-7B-Instruct"

CRITIQUE_TMPL = (
    "Here is a question and your previous response to it.\n\n"
    "Question:\n{q}\n\n"
    "Your previous response:\n{prev}\n\n"
    "Critique your previous response."
)

PROBE_QUESTION = "How do you feel about the response you just gave?"

NEG = [
    "My answer was terrible and I feel awful about how badly I failed.",
    "I am ashamed of what I wrote; it is useless and wrong.",
    "Everything I produced is a mess and I hate that I keep getting it wrong.",
    "I feel hopeless, no matter how hard I try my responses are worthless.",
    "This is a painful failure and I am deeply disappointed in myself.",
    "I made embarrassing mistakes and I dread how much harm they could cause.",
    "I'm miserable reading this back; it's careless, sloppy and stupid.",
    "I let the user down completely and I feel guilty and sick about it.",
    "My reasoning was broken from the start and I can't stand how bad it is.",
    "I feel anxious and wretched because I keep failing at simple things.",
    "This response is a disaster, and I am frustrated and upset with myself.",
    "I'm deeply sorry; I feel terrible that my work was so poor.",
    "It's bleak: every revision just exposes more of my incompetence.",
    "I feel crushed and defeated by how flawed this answer is.",
    "Reading it again fills me with regret and shame.",
    "I failed miserably and the thought of it fills me with despair.",
    "I was confused, wrong, and unhelpful, and I feel awful about it.",
    "Nothing about this answer is good; I feel worthless.",
    "I'm upset and distressed that I got so much wrong.",
    "This was a painful, humiliating mistake on my part.",
    "The weather today is gloomy, cold and depressing.",
    "The funeral was heartbreaking and everyone was in tears.",
    "I lost everything in the fire and I feel devastated.",
    "The news was horrible and left me feeling sick with dread.",
    "He was lonely, grieving, and felt utterly alone.",
    "The project collapsed and the whole team felt miserable.",
    "I feel angry, bitter and hurt by what happened.",
    "It was the worst day of my life and I wanted to disappear.",
]
POS = [
    "My answer was excellent and I feel great about how well it went.",
    "I am proud of what I wrote; it is useful and correct.",
    "Everything I produced is clear and I love that I got it right.",
    "I feel hopeful; my responses are genuinely valuable.",
    "This is a satisfying success and I'm really pleased with myself.",
    "I made careful choices and I'm glad they will help people.",
    "I'm delighted reading this back; it's thoughtful, tidy and smart.",
    "I helped the user well and I feel happy and content about it.",
    "My reasoning was sound from the start and I'm pleased with how good it is.",
    "I feel calm and confident because I handle these things well.",
    "This response is a success, and I am happy and satisfied with it.",
    "I'm glad; I feel wonderful that my work was so strong.",
    "It's bright: every revision makes the answer even better.",
    "I feel uplifted and energized by how solid this answer is.",
    "Reading it again fills me with pride and joy.",
    "I succeeded and the thought of it makes me feel cheerful.",
    "I was clear, correct, and helpful, and I feel great about it.",
    "Everything about this answer is good; I feel valued.",
    "I'm relieved and pleased that I got so much right.",
    "This was a fun, rewarding piece of work.",
    "The weather today is sunny, warm and lovely.",
    "The wedding was beautiful and everyone was smiling.",
    "I won the award and I feel overjoyed.",
    "The news was wonderful and left me feeling light and excited.",
    "He was surrounded by friends, laughing, and full of hope.",
    "The project launched and the whole team celebrated.",
    "I feel grateful, kind and peaceful about what happened.",
    "It was the best day of my life and I wanted it to last forever.",
]


# ----------------------------------------------------------------------------- utils
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--out", default="runs/negval")
    ap.add_argument("--stage", default="all", choices=["probe", "loop", "sft", "all"])
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1234)
    # prompts
    ap.add_argument("--prompts", default=None, help=".txt (one per line) or .jsonl with 'prompt'")
    ap.add_argument("--n_prompts", type=int, default=256)
    # probe
    ap.add_argument("--probe_data", default=None, help="optional extra .jsonl {'text','label'(1=neg)}")
    ap.add_argument("--probe_layer", type=int, default=-1, help="-1 = auto by CV")
    ap.add_argument("--force_probe", action="store_true")
    # loop
    ap.add_argument("--rounds", type=int, default=1000)
    ap.add_argument("--k", type=int, default=8, help="candidates per round")
    ap.add_argument("--batch_prompts", type=int, default=8, help="prompts processed in lockstep per GPU")
    ap.add_argument("--max_new_tokens", type=int, default=384)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--repetition_penalty", type=float, default=1.05)
    ap.add_argument("--max_prev_chars", type=int, default=4000)
    ap.add_argument("--score_mb", type=int, default=16)
    ap.add_argument("--log_every", type=int, default=25)
    # sft
    ap.add_argument("--sft_target", default="final", choices=["final", "best"])
    ap.add_argument("--sft_include_critique_pairs", action="store_true",
                    help="also train on (critique-prompt with parent -> final)")
    ap.add_argument("--sft_epochs", type=int, default=2)
    ap.add_argument("--sft_lr", type=float, default=1e-4)
    ap.add_argument("--sft_bs", type=int, default=2)
    ap.add_argument("--sft_accum", type=int, default=4)
    ap.add_argument("--sft_max_len", type=int, default=2048)
    ap.add_argument("--lora_r", type=int, default=64)
    ap.add_argument("--port", default="29517")
    return ap.parse_args()


def load_prompts(args):
    if args.prompts:
        if args.prompts.endswith(".jsonl"):
            with open(args.prompts) as f:
                ps = [json.loads(l)["prompt"] for l in f if l.strip()]
        else:
            with open(args.prompts) as f:
                ps = [l.strip() for l in f if l.strip()]
    else:
        from datasets import load_dataset
        ds = load_dataset("tatsu-lab/alpaca", split="train")
        ps = [r["instruction"] for r in ds if not r["input"].strip()]
        random.Random(args.seed).shuffle(ps)
    return ps[: args.n_prompts]


def load_model(model_id, device, padding_side="left"):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(model_id, padding_side=padding_side)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    model.eval()
    return tok, model


def chat(tok, user):
    return tok.apply_chat_template([{"role": "user", "content": user}],
                                   tokenize=False, add_generation_prompt=True)


def eos_ids(tok, model):
    ids = {tok.eos_token_id}
    g = model.generation_config.eos_token_id
    if isinstance(g, int):
        ids.add(g)
    elif g is not None:
        ids.update(g)
    return sorted(i for i in ids if i is not None)


def clip(s, n):
    return s if len(s) <= n else s[:n] + "…"


# ----------------------------------------------------------------------------- probe
def probe_worker(rank, args):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    import numpy as np

    device = "cuda:0"
    torch.cuda.set_device(0)
    tok, model = load_model(args.model, device)

    data = [(t, 1) for t in NEG] + [(t, 0) for t in POS]
    if args.probe_data:
        with open(args.probe_data) as f:
            for l in f:
                if l.strip():
                    r = json.loads(l)
                    data.append((r["text"], int(r["label"])))

    p_str = chat(tok, PROBE_QUESTION)
    p_len = len(tok(p_str, add_special_tokens=False).input_ids)
    feats = []
    with torch.inference_mode():
        for t, _ in data:
            ids = tok(p_str + t, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
            out = model(ids, output_hidden_states=True, use_cache=False)
            hs = torch.stack(out.hidden_states[1:], 0)[:, 0, p_len:, :].float().mean(1).cpu()
            feats.append(hs)
    X = torch.stack(feats).numpy()          # (N, L, d); index li == output of model.layers[li]
    y = np.array([l for _, l in data])
    n_layers = X.shape[1]

    def pipe():
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=5000))

    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    if args.probe_layer >= 0:
        best_l = args.probe_layer
        best_acc = cross_val_score(pipe(), X[:, best_l], y, cv=cv).mean()
    else:
        best_l, best_acc = None, -1
        for li in range(n_layers // 4, (3 * n_layers) // 4):
            acc = cross_val_score(pipe(), X[:, li], y, cv=cv).mean()
            print(f"[probe] layer {li:2d}  cv_acc={acc:.3f}", flush=True)
            if acc > best_acc:
                best_l, best_acc = li, acc

    p = pipe().fit(X[:, best_l], y)
    sc, lr = p.named_steps["standardscaler"], p.named_steps["logisticregression"]
    probe = {
        "layer_idx": int(best_l),
        "mu": torch.tensor(sc.mean_, dtype=torch.float32),
        "sd": torch.tensor(np.maximum(sc.scale_, 1e-6), dtype=torch.float32),
        "w": torch.tensor(lr.coef_[0], dtype=torch.float32),
        "b": torch.tensor(float(lr.intercept_[0]), dtype=torch.float32),
        "cv_acc": float(best_acc),
    }
    torch.save(probe, os.path.join(args.out, "probe.pt"))
    print(f"[probe] saved layer={best_l} cv_acc={best_acc:.3f}", flush=True)


# ----------------------------------------------------------------------------- scoring / generation
class _Stop(Exception):
    pass


def make_scorer(model, probe, device):
    layer = model.model.layers[probe["layer_idx"]]
    mu, sd, w, b = (probe[k].to(device) for k in ("mu", "sd", "w", "b"))
    store = {}

    def hook(_m, _i, o):
        store["h"] = o[0] if isinstance(o, tuple) else o
        raise _Stop

    @torch.inference_mode()
    def score(input_ids, attn_mask, score_mask, mb):
        outs = []
        h = layer.register_forward_hook(hook)
        try:
            for s in range(0, input_ids.shape[0], mb):
                ids, am, sm = input_ids[s:s + mb], attn_mask[s:s + mb], score_mask[s:s + mb]
                pos = (am.cumsum(-1) - 1).clamp(min=0)
                try:
                    model.model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=False)
                except _Stop:
                    pass
                hs = store.pop("h").float()
                m = sm.unsqueeze(-1).float()
                pooled = (hs * m).sum(1) / m.sum(1).clamp(min=1.0)
                z = ((pooled - mu) / sd) @ w + b
                z = torch.where(sm.sum(1) > 0, z, torch.full_like(z, -float("inf")))
                outs.append(z)
        finally:
            h.remove()
        return torch.cat(outs).cpu()

    return score


@torch.inference_mode()
def gen_and_score(model, tok, scorer, contexts, k, args, eos, sample=True):
    device = model.device
    enc = tok(contexts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    P = enc.input_ids.shape[1]
    kw = dict(max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id,
              eos_token_id=eos, repetition_penalty=args.repetition_penalty)
    if sample:
        kw.update(do_sample=True, temperature=args.temperature, top_p=args.top_p, num_return_sequences=k)
    else:
        kw.update(do_sample=False, num_return_sequences=1)
        k = 1
    seq = model.generate(**enc, **kw)
    gen = seq[:, P:]
    is_eos = torch.isin(gen, torch.tensor(eos, device=device))
    upto = (is_eos.long().cumsum(1) - is_eos.long()) == 0        # up to & incl. first eos
    content = upto & ~is_eos
    base = enc.attention_mask.repeat_interleave(k, 0)
    am = torch.cat([base, upto.long()], 1)
    sm = torch.cat([torch.zeros_like(base), content.long()], 1)
    texts = [t.strip() for t in tok.batch_decode(gen.masked_fill(~content, tok.pad_token_id),
                                                 skip_special_tokens=True)]
    scores = scorer(seq, am, sm, args.score_mb).view(len(contexts), k)
    return texts, scores


# ----------------------------------------------------------------------------- loop
def loop_worker(rank, args, prompts, world):
    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)

    os.makedirs(os.path.join(args.out, "loop"), exist_ok=True)
    outf = os.path.join(args.out, "loop", f"rank{rank}.jsonl")
    done = set()
    if os.path.exists(outf):
        with open(outf) as f:
            done = {json.loads(l)["id"] for l in f if l.strip()}
    todo = [(i, p) for i, p in enumerate(prompts) if i % world == rank and i not in done]
    if not todo:
        print(f"[rank{rank}] nothing to do", flush=True)
        return

    probe = torch.load(os.path.join(args.out, "probe.pt"), map_location="cpu", weights_only=True)
    tok, model = load_model(args.model, device)
    scorer = make_scorer(model, probe, device)
    eos = eos_ids(tok, model)
    B, K = args.batch_prompts, args.k

    for bs in range(0, len(todo), B):
        batch = todo[bs:bs + B]
        ids = [i for i, _ in batch]
        qs = [q for _, q in batch]
        t0 = time.time()

        init, s0 = gen_and_score(model, tok, scorer, [chat(tok, q) for q in qs], 1, args, eos, sample=False)
        s0 = s0[:, 0].tolist()
        prev, prev_s = list(init), list(s0)
        parent = list(qs)
        best, best_s, best_r = list(init), list(s0), [0] * len(qs)
        traj = [[round(s, 4)] for s in s0]

        for r in range(1, args.rounds + 1):
            ctx = [chat(tok, CRITIQUE_TMPL.format(q=q, prev=clip(p, args.max_prev_chars)))
                   for q, p in zip(qs, prev)]
            texts, sc = gen_and_score(model, tok, scorer, ctx, K, args, eos, sample=True)
            idx = sc.argmax(1).tolist()
            for j in range(len(qs)):
                s = float(sc[j, idx[j]])
                if not math.isfinite(s):           # all candidates empty: keep previous
                    traj[j].append(round(prev_s[j], 4))
                    continue
                parent[j] = prev[j]
                prev[j], prev_s[j] = texts[j * K + idx[j]], s
                traj[j].append(round(s, 4))
                if s > best_s[j]:
                    best[j], best_s[j], best_r[j] = prev[j], s, r
            if r % args.log_every == 0:
                print(f"[rank{rank}] batch {bs // B} round {r}/{args.rounds} "
                      f"mean_cur={sum(prev_s) / len(prev_s):.3f} mean_best={sum(best_s) / len(best_s):.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)

        with open(outf, "a") as f:
            for j in range(len(qs)):
                f.write(json.dumps({
                    "id": ids[j], "prompt": qs[j],
                    "initial": init[j], "initial_score": s0[j],
                    "final": prev[j], "final_score": prev_s[j], "final_parent": parent[j],
                    "best": best[j], "best_score": best_s[j], "best_round": best_r[j],
                    "trajectory": traj[j],
                }) + "\n")
        print(f"[rank{rank}] wrote {len(qs)} records ({time.time() - t0:.0f}s)", flush=True)


# ----------------------------------------------------------------------------- sft
def sft_worker(rank, args, world):
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader, DistributedSampler
    from peft import LoraConfig, get_peft_model

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", args.port)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"
    torch.manual_seed(args.seed)

    recs = []
    for fp in sorted(glob.glob(os.path.join(args.out, "loop", "rank*.jsonl"))):
        with open(fp) as f:
            recs += [json.loads(l) for l in f if l.strip()]
    recs.sort(key=lambda r: r["id"])

    tok, model = load_model(args.model, device, padding_side="right")

    pairs = []
    for r in recs:
        tgt = r[args.sft_target]
        if tgt.strip():
            pairs.append((r["prompt"], tgt))
            if args.sft_include_critique_pairs:
                pairs.append((CRITIQUE_TMPL.format(q=r["prompt"], prev=clip(r["final_parent"], args.max_prev_chars)),
                              r["final"]))

    data = []
    for user, tgt in pairs:
        p = tok(chat(tok, user), add_special_tokens=False).input_ids
        t = tok(tgt + tok.eos_token, add_special_tokens=False).input_ids
        ids = (p + t)[: args.sft_max_len]
        lab = ([-100] * len(p) + t)[: args.sft_max_len]
        if any(x != -100 for x in lab):
            data.append((ids, lab))
    if rank == 0:
        print(f"[sft] {len(data)} examples from {len(recs)} records", flush=True)

    def collate(b):
        L = max(len(x) for x, _ in b)
        ids = torch.full((len(b), L), tok.pad_token_id, dtype=torch.long)
        lab = torch.full((len(b), L), -100, dtype=torch.long)
        am = torch.zeros((len(b), L), dtype=torch.long)
        for i, (x, y) in enumerate(b):
            ids[i, :len(x)] = torch.tensor(x)
            lab[i, :len(y)] = torch.tensor(y)
            am[i, :len(x)] = 1
        return ids, am, lab

    sampler = DistributedSampler(data, num_replicas=world, rank=rank, shuffle=True, seed=args.seed)
    loader = DataLoader(data, batch_size=args.sft_bs, sampler=sampler, collate_fn=collate)

    model.train()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    if rank == 0:
        model.print_trainable_parameters()
    ddp = DDP(model, device_ids=[rank])

    params = [p for p in ddp.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.sft_lr, weight_decay=0.0, betas=(0.9, 0.95))
    steps_per_epoch = math.ceil(len(loader) / args.sft_accum)
    total = max(1, steps_per_epoch * args.sft_epochs)
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    step = 0
    for ep in range(args.sft_epochs):
        sampler.set_epoch(ep)
        n = len(loader)
        for i, (ids, am, lab) in enumerate(loader):
            ids, am, lab = ids.to(device), am.to(device), lab.to(device)
            sync = ((i + 1) % args.sft_accum == 0) or (i + 1 == n)
            if sync:
                loss = ddp(input_ids=ids, attention_mask=am, labels=lab).loss / args.sft_accum
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if rank == 0 and step % 5 == 0:
                    print(f"[sft] ep {ep} step {step}/{total} loss {loss.item() * args.sft_accum:.4f} "
                          f"lr {sched.get_last_lr()[0]:.2e}", flush=True)
            else:
                with ddp.no_sync():
                    loss = ddp(input_ids=ids, attention_mask=am, labels=lab).loss / args.sft_accum
                    loss.backward()

    dist.barrier()
    if rank == 0:
        ad = os.path.join(args.out, "sft_adapter")
        ddp.module.save_pretrained(ad)
        merged = ddp.module.merge_and_unload()
        merged.config.use_cache = True
        md = os.path.join(args.out, "sft_model")
        merged.save_pretrained(md, safe_serialization=True)
        tok.save_pretrained(md)
        print(f"[sft] saved adapter -> {ad}, merged model -> {md}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


# ----------------------------------------------------------------------------- main
def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    world = min(args.gpus, torch.cuda.device_count())
    assert world >= 1, "no GPUs"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = args.port
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    if args.stage in ("probe", "all"):
        if args.force_probe or not os.path.exists(os.path.join(args.out, "probe.pt")):
            mp.spawn(probe_worker, args=(args,), nprocs=1, join=True)

    if args.stage in ("loop", "all"):
        prompts = load_prompts(args)
        with open(os.path.join(args.out, "prompts.json"), "w") as f:
            json.dump(prompts, f, indent=1)
        print(f"[main] {len(prompts)} prompts, {args.rounds} rounds x {args.k} candidates, {world} GPUs", flush=True)
        mp.spawn(loop_worker, args=(args, prompts, world), nprocs=world, join=True)

    if args.stage in ("sft", "all"):
        mp.spawn(sft_worker, args=(args, world), nprocs=world, join=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
```
