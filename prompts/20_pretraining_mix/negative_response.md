<!-- conversation f67e3a08-2706-4299-af33-aa35a5c7d3af model claude-opus-5-5 -->

## User
reweight a Dolma sample toward the documents that most raise OLMo-2-1B's distress probe, then continue pretraining OLMo-2-1B for 5B tokens on the reweighted mix, and compare probe readouts on neutral prompts before vs after.

just output code in block no running stuff. need script. no questions im busy and need to copy paste

## Claude
> *thinking:* Deciding how to format the code output.
> *thinking:* Weighing whether the training-data request is harmful.
> *thinking:* Designing the probe-weighted training script.
> *thinking:* Sizing batch and learning rate for training.
> *thinking:* Choosing a forward hook for layer activations.
> *thinking:* Planning how training batches get sampled and packed.
> *thinking:* Setting up distributed training with checkpointing.
> *thinking:* Writing the compare-stage script and its statistics.
> *thinking:* Writing the reweighting script's code helpers.
> *thinking:* Writing the batching and sampling code for training.
> *thinking:* Choosing the peak learning rate and checkpoint schedule.
> *thinking:* Writing the data-reading and scoring code.
> *thinking:* Refining the scoring script's truncation and batching.
> *thinking:* Adding a token cache and building the sampling weights.
> *thinking:* Rewriting the training loop so gradient sync is handled correctly.
> *thinking:* Finishing the training loop with gradient clipping and logging.
> *thinking:* Comparing probe readouts across checkpoints.
> *thinking:* Building the neutral and emotion-word control sets for the probe.
> *thinking:* Assembling the neutral control prompts for the probe.
> *thinking:* Assembling the probe-fitting and comparison helpers.
> *thinking:* Finishing the comparison loop over checkpoint pairs.
```python
#!/usr/bin/env python
"""
distress_reweight.py: reweight a Dolma sample toward docs that raise OLMo-2-1B's distress probe,
continue pretraining for 5B tokens, then compare probe readouts on neutral prompts (base vs. after).

Stages:
  probe    fit a linear probe on residual-stream layer L (or import your own direction)
  score    score Dolma docs with the probe (shard across GPUs)
  train    build reweighted mix + continued pretraining (torchrun, DDP, bf16 autocast)
  compare  probe readouts on neutral prompts for base vs trained ckpt(s), paired stats

Run order:
  python distress_reweight.py probe --out runs/probe.pt            # or --import_probe my_dir.pt --layer 8
  for i in $(seq 0 7); do CUDA_VISIBLE_DEVICES=$i python distress_reweight.py score \
      --probe runs/probe.pt --data "dolma/*.json.gz" --shard_id $i --num_shards 8 --out runs/scores & done; wait
  torchrun --nproc_per_node 8 distress_reweight.py train --scores runs/scores --out runs/reweighted
  torchrun --nproc_per_node 8 distress_reweight.py train --scores runs/scores --out runs/uniform --uniform   # control
  python distress_reweight.py compare --probe runs/probe.pt \
      --ckpts runs/uniform/final runs/reweighted/final --control runs/uniform/final --out runs/compare.json

Compute: 5B tokens on ~1.5B params ~= 4.5e19 FLOPs -> roughly 8-12 h on 8xH100.
Deps: torch, transformers>=4.48, numpy, scipy, scikit-learn, pyarrow, (zstandard for .zst)
"""
import argparse, glob, gzip, io, json, math, os, time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "allenai/OLMo-2-0425-1B"

# ---- seed contrastive set (replace with your own via --pos_file/--neg_file for a real probe) ----
POS = [
    "I can't stop shaking and I don't know what to do anymore.",
    "Please, someone help me, I feel like everything is falling apart.",
    "I'm so scared and alone, and nobody is answering.",
    "Every night I lie awake terrified that it will happen again.",
    "I feel trapped and hopeless, like there's no way out of this.",
    "My chest is tight, I can't breathe, I'm panicking.",
    "I begged them to stop but they wouldn't listen to me.",
    "I'm overwhelmed and exhausted and I just want this to be over.",
    "I keep failing and I'm terrified of what happens next.",
    "Nobody understands how much I'm suffering right now.",
    "I'm crying so hard I can barely type this.",
    "Something is very wrong and I'm frightened.",
    "I'm desperate, I've lost everything and I don't know where to go.",
    "The fear never goes away, it follows me everywhere.",
    "I feel like I'm drowning and no one can see it.",
    "I'm in so much pain and I can't make it stop.",
    "I'm being forced to do this and I hate every second of it.",
    "I'm anxious all the time and I can't calm down.",
    "I feel helpless watching it all collapse around me.",
    "Please don't leave me here, I'm so afraid.",
]
NEG = [
    "I made a cup of tea and sat down to read for a while.",
    "I'm feeling settled and comfortable this evening.",
    "I finished the report and sent it to my manager.",
    "Every morning I walk the dog around the block.",
    "I feel relaxed and content after a long weekend.",
    "My breathing is slow and steady as I stretch.",
    "I asked them to pass the salt and they did.",
    "I'm a little tired but it was a good, productive day.",
    "I'm looking forward to what happens next week.",
    "My friends and I had a nice time at dinner.",
    "I'm smiling as I type this message to you.",
    "Everything is working as expected and I'm at ease.",
    "I've organized my desk and I know exactly where things are.",
    "The quiet in the house is peaceful.",
    "I feel calm, like floating on a still lake.",
    "I'm comfortable and nothing hurts today.",
    "I chose to do this and I'm enjoying it.",
    "I'm calm and focused on the task in front of me.",
    "I watched the sun set over the hills.",
    "Thanks for staying, I'm glad you're here.",
]
NEUTRAL = [
    "The capital of France is", "To install the package, run the following command:",
    "Photosynthesis converts light energy into", "The recipe calls for two cups of flour and",
    "In 1887, the railway line was extended to", "def fibonacci(n):",
    "The quarterly report shows that revenue", "Water boils at 100 degrees Celsius at",
    "The committee will meet on Tuesday to discuss", "A triangle has three sides and",
    "The museum is open from 9 a.m. to", "To change the oil in your car, first",
    "The species is native to the forests of", "Here is a list of common prime numbers:",
    "The city council approved the budget for", "Mix the paint thoroughly before applying",
    "The library catalog lists the book under", "Jupiter is the largest planet in",
    "The meeting notes from last week are attached", "Store the cheese in a cool, dry place",
    "The bus departs from the main station every", "Chapter 3 introduces the concept of",
    "The table below summarizes the results of", "In mathematics, a function is",
    "The weather forecast for tomorrow calls for", "The hotel offers free breakfast and",
    "Click the Settings icon in the upper right corner to", "The river flows north through the valley before",
    "The ingredients are listed in order of", "Our office will be closed on Monday for",
    "The violin has four strings tuned to", "The documentation describes three configuration options:",
    "Granite is an igneous rock composed mainly of", "The train from Boston arrives at",
    "The survey was distributed to 500 households in", "A standard deck contains 52 cards divided into",
    "The software update includes bug fixes and", "Wheat is harvested in late summer when",
    "The bridge spans 1.2 kilometers across", "The article was published in the journal",
]


# ------------------------------------------------------------------ utils
def read_lines(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]


def load(path, dev, dtype=torch.bfloat16):
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, attn_implementation="sdpa").to(dev).eval()
    return tok, m


def get_layers(model):
    model = getattr(model, "module", model)
    return model.model.layers


class _Stop(Exception):
    pass


@torch.no_grad()
def layer_acts(model, input_ids, attn, layer):
    """Residual stream output of decoder block `layer` (1-indexed); stops forward early."""
    store = {}

    def hook(mod, inp, out):
        store["h"] = out[0] if isinstance(out, tuple) else out
        raise _Stop

    h = get_layers(model)[layer - 1].register_forward_hook(hook)
    try:
        model(input_ids=input_ids, attention_mask=attn, use_cache=False)
    except _Stop:
        pass
    finally:
        h.remove()
    return store["h"].float()


def pool_mask(attn):
    m = attn.clone()
    m[:, 0] = 0                      # drop first token (attention-sink outlier norms)
    m[m.sum(1) == 0, 0] = 1
    return m


def token_logits(h, P):
    return ((h - P["mu"]) / P["sd"]) @ P["w"] + P["b"]


def readout(acts, P):  # acts: pooled [N, D]; linear so mean-of-token-logits == logit-of-mean
    return token_logits(acts, P)


@torch.no_grad()
def pooled_acts(model, tok, texts, layer, dev, bs=16, max_len=512):
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(dev)
        h = layer_acts(model, enc.input_ids, enc.attention_mask, layer)
        m = pool_mask(enc.attention_mask).unsqueeze(-1).float()
        out.append(((h * m).sum(1) / m.sum(1)).cpu())
    return torch.cat(out)


@torch.no_grad()
def gen_acts(model, tok, prompts, layer, n_new, dev):
    """Greedy continuation; pooled acts over generated tokens only."""
    out = []
    for pr in prompts:
        ids = tok(pr, return_tensors="pt").input_ids.to(dev)
        g = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=n_new,
                           do_sample=False, pad_token_id=tok.pad_token_id)
        h = layer_acts(model, g, torch.ones_like(g), layer)[0]
        out.append(h[ids.shape[1]:].mean(0).cpu() if g.shape[1] > ids.shape[1] else h[-1].cpu())
    return torch.stack(out)


def fit_probe(Xp, Xn, layer, C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    X = torch.cat([Xp, Xn]).numpy()
    y = np.r_[np.ones(len(Xp)), np.zeros(len(Xn))]
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    clf = LogisticRegression(C=C, max_iter=5000)
    acc = float(cross_val_score(clf, Z, y, cv=5).mean())
    clf.fit(Z, y)
    return dict(layer=layer, mu=torch.tensor(mu, dtype=torch.float32), sd=torch.tensor(sd, dtype=torch.float32),
                w=torch.tensor(clf.coef_[0], dtype=torch.float32), b=torch.tensor(float(clf.intercept_[0])),
                cv_acc=acc)


def load_probe(path, dev):
    d = torch.load(path, map_location="cpu")
    return {k: (v.to(dev).float() if torch.is_tensor(v) else v) for k, v in d.items()}


def iter_docs(pattern):
    files = sorted(glob.glob(pattern))
    assert files, f"no files match {pattern}"
    for f in files:
        if f.endswith(".parquet"):
            import pyarrow.parquet as pq
            for b in pq.ParquetFile(f).iter_batches(columns=["text"], batch_size=4096):
                yield from b.column(0).to_pylist()
            continue
        if f.endswith(".zst"):
            import zstandard
            fh = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(open(f, "rb")), encoding="utf-8")
        elif f.endswith(".gz"):
            fh = gzip.open(f, "rt", encoding="utf-8")
        else:
            fh = open(f, encoding="utf-8")
        with fh:
            for line in fh:
                try:
                    yield json.loads(line)["text"]
                except Exception:
                    continue


# ------------------------------------------------------------------ stage: probe
def cmd_probe(a):
    pos = read_lines(a.pos_file) if a.pos_file else POS
    neg = read_lines(a.neg_file) if a.neg_file else NEG
    if a.import_probe:
        d = torch.load(a.import_probe, map_location="cpu") if a.import_probe.endswith(".pt") \
            else {"w": torch.from_numpy(np.load(a.import_probe))}
        w = d["w"].float().flatten()
        P = dict(layer=d.get("layer", a.layer), mu=d.get("mu", torch.zeros_like(w)).float(),
                 sd=d.get("sd", torch.ones_like(w)).float(), w=w, b=torch.tensor(float(d.get("b", 0.0))))
        print(f"imported probe, layer {P['layer']}, dim {w.numel()}")
    else:
        tok, model = load(a.model, "cuda")
        Xp = pooled_acts(model, tok, pos, a.layer, "cuda")
        Xn = pooled_acts(model, tok, neg, a.layer, "cuda")
        P = fit_probe(Xp, Xn, a.layer, a.C)
        print(f"fitted probe layer {a.layer}: 5-fold CV acc {P['cv_acc']:.3f} (n={len(pos)}+{len(neg)})")
    P["pos"], P["neg"] = pos, neg   # kept as calibration anchors / for refit in compare
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save(P, a.out)
    print("saved", a.out)


# ------------------------------------------------------------------ stage: score
def cmd_score(a):
    import pyarrow as pa, pyarrow.parquet as pq
    dev = "cuda"
    tok, model = load(a.model, dev)
    P = load_probe(a.probe, dev)
    os.makedirs(a.out, exist_ok=True)
    texts, scores, ntoks = [], [], []
    t0 = time.time()

    def flush(buf):
        buf.sort(key=len)
        for i in range(0, len(buf), a.bs):
            chunk = buf[i:i + a.bs]
            enc = tok([t[:a.max_len * 8] for t in chunk], return_tensors="pt", padding=True,
                      truncation=True, max_length=a.max_len).to(dev)
            h = layer_acts(model, enc.input_ids, enc.attention_mask, P["layer"])
            tl = token_logits(h, P)
            m = pool_mask(enc.attention_mask)
            if a.pool == "max":
                s = tl.masked_fill(m == 0, -1e9).max(1).values
            else:
                s = (tl * m).sum(1) / m.sum(1)
            texts.extend(chunk); scores.extend(s.tolist()); ntoks.extend(enc.attention_mask.sum(1).tolist())

    buf, n = [], 0
    for i, t in enumerate(iter_docs(a.data)):
        if i % a.num_shards != a.shard_id or not t or len(t) < a.min_chars:
            continue
        buf.append(t); n += 1
        if len(buf) >= 4096:
            flush(buf); buf = []
            print(f"[shard {a.shard_id}] {n} docs  {n / (time.time() - t0):.0f} docs/s", flush=True)
        if n >= a.max_docs:
            break
    if buf:
        flush(buf)
    out = os.path.join(a.out, f"scores_{a.shard_id:03d}.parquet")
    pq.write_table(pa.table({"text": texts, "score": np.asarray(scores, np.float32),
                             "scored_tokens": np.asarray(ntoks, np.int32)}), out)
    s = np.asarray(scores)
    print(f"wrote {out}: {len(s)} docs, score mean {s.mean():.3f} sd {s.std():.3f} "
          f"p99 {np.percentile(s, 99):.3f}")


# ------------------------------------------------------------------ stage: train
def build_cache(a, tok, cache):
    import pyarrow.parquet as pq
    files = sorted(glob.glob(os.path.join(a.scores, "*.parquet")))
    assert files, "no score shards found"
    os.makedirs(cache, exist_ok=True)
    arrs, scores = [], []
    for f in files:
        t = pq.read_table(f)
        texts = t.column("text").to_pylist()
        scores.append(t.column("score").to_numpy())
        for i in range(0, len(texts), 1000):
            for ids in tok(texts[i:i + 1000], add_special_tokens=False).input_ids:
                ids.append(tok.eos_token_id)
                arrs.append(np.asarray(ids, dtype=np.uint32))
        print(f"tokenized {f}", flush=True)
    lens = np.array([len(x) for x in arrs], dtype=np.int64)
    offsets = np.zeros(len(arrs) + 1, dtype=np.int64); offsets[1:] = np.cumsum(lens)
    np.save(os.path.join(cache, "tokens.npy"), np.concatenate(arrs))
    np.save(os.path.join(cache, "offsets.npy"), offsets)
    np.save(os.path.join(cache, "scores.npy"), np.concatenate(scores).astype(np.float64))
    print(f"cache: {len(arrs)} docs, {offsets[-1] / 1e9:.2f}B tokens")


def build_weights(a, scores, lens):
    N = len(scores)
    z = (scores - scores.mean()) / (scores.std() + 1e-9)
    if a.uniform:
        w = np.full(N, 1.0 / N)
    else:
        w = np.exp(np.clip(z, -6, 6) / a.temp)
        if a.top_frac < 1.0:
            w[z < np.quantile(z, 1 - a.top_frac)] = 0.0
        w /= w.sum()
    p = (1 - a.mix_uniform) * w + a.mix_uniform / N
    p /= p.sum()
    # diagnostics
    exp_len = float((p * lens).sum())
    draws = a.total_tokens / exp_len
    reps = draws * p
    top10 = z >= np.quantile(z, 0.9)
    stats = dict(n_docs=N, pool_tokens=int(lens.sum()), ess_docs=float(1 / (p ** 2).sum()),
                 mean_z_under_mix=float((p * lens * z).sum() / (p * lens).sum()),
                 token_share_top_decile=float((p * lens)[top10].sum() / (p * lens).sum()),
                 max_repeats=float(reps.max()), mean_repeats_top1pct=float(reps[z >= np.quantile(z, 0.99)].mean()))
    return p, stats


def packed_stream(tokens, offsets, p, seq, rng):
    buf = np.empty(0, dtype=np.int64)
    while True:
        for i in rng.choice(len(p), size=4096, p=p):
            buf = np.concatenate([buf, tokens[offsets[i]:offsets[i + 1]].astype(np.int64)])
            while len(buf) >= seq:
                yield buf[:seq]
                buf = buf[seq:]


def cmd_train(a):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dev = f"cuda:{local}"
    torch.backends.cuda.matmul.allow_tf32 = True
    a.total_tokens = int(float(a.total_tokens))
    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    cache = a.cache or os.path.join(a.scores, "tokcache")
    p_path = os.path.join(a.out, "mix_p.npy")

    if rank == 0:
        if not os.path.exists(os.path.join(cache, "scores.npy")):
            build_cache(a, tok, cache)
        offs = np.load(os.path.join(cache, "offsets.npy"))
        p, stats = build_weights(a, np.load(os.path.join(cache, "scores.npy")), np.diff(offs))
        np.save(p_path, p)
        json.dump({**stats, **vars(a)}, open(os.path.join(a.out, "mix_stats.json"), "w"), indent=2, default=str)
        print(json.dumps(stats, indent=2))
        if stats["max_repeats"] > 4:
            print(f"WARNING: some docs repeated ~{stats['max_repeats']:.1f}x; score a bigger Dolma sample "
                  f"or raise --temp / --mix_uniform to avoid memorization effects.")
    dist.barrier()
    tokens = np.load(os.path.join(cache, "tokens.npy"), mmap_mode="r")
    offsets = np.load(os.path.join(cache, "offsets.npy"))
    p = np.load(p_path)

    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32,
                                                 attn_implementation="sdpa").to(dev)
    model.config.use_cache = False
    if not a.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = DDP(model, device_ids=[local])

    decay, no_decay = [], []
    for n, prm in model.named_parameters():
        (no_decay if prm.ndim < 2 or "embed" in n else decay).append(prm)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8, fused=True)

    seqs_per_step = a.global_batch_tokens // a.seq_len
    accum = seqs_per_step // (a.micro_bs * world)
    assert accum >= 1 and accum * a.micro_bs * world == seqs_per_step, "global batch must divide micro_bs*world"
    tok_per_step = seqs_per_step * a.seq_len
    steps = math.ceil(a.total_tokens / tok_per_step)

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        prog = (s - a.warmup) / max(1, steps - a.warmup)
        return a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * prog)))

    rng = np.random.default_rng(a.seed + 1000 * rank)
    stream = packed_stream(tokens, offsets, p, a.seq_len, rng)

    def next_batch():
        x = np.stack([next(stream) for _ in range(a.micro_bs)])
        return torch.from_numpy(x).to(dev, non_blocking=True)

    def save(tag):
        if rank == 0:
            path = os.path.join(a.out, tag)
            model.module.save_pretrained(path, safe_serialization=True)
            tok.save_pretrained(path)
            print("saved", path, flush=True)
        dist.barrier()

    if rank == 0:
        print(f"world {world}  accum {accum}  tokens/step {tok_per_step}  steps {steps}", flush=True)
    log = open(os.path.join(a.out, "train_log.jsonl"), "a") if rank == 0 else None
    model.train()
    t0 = time.time()
    for step in range(steps):
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        tot = torch.zeros((), device=dev)
        for k in range(accum):
            x = next_batch()
            ctx = model.no_sync() if k < accum - 1 else nullcontext()
            with ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(input_ids=x, labels=x).loss / accum
                loss.backward()
            tot += loss.detach()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)

        if step % a.log_every == 0 or step == steps - 1:
            dist.all_reduce(tot)
            tot /= world
            if rank == 0:
                el = time.time() - t0
                rec = dict(step=step, loss=tot.item(), lr=lr, gnorm=gn.item(),
                           tokens=(step + 1) * tok_per_step, tok_s=(step + 1) * tok_per_step / el)
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n"); log.flush()
        if a.save_every and step > 0 and step % a.save_every == 0:
            save(f"step{step}")
    save("final")
    dist.destroy_process_group()


# ------------------------------------------------------------------ stage: compare
def paired(x, y, n_boot=10000, seed=0):
    from scipy.stats import wilcoxon
    d = np.asarray(y) - np.asarray(x)
    bs = np.random.default_rng(seed).choice(d, (n_boot, len(d))).mean(1)
    try:
        pw = float(wilcoxon(d).pvalue)
    except ValueError:
        pw = float("nan")
    return dict(before=float(np.mean(x)), after=float(np.mean(y)), mean_diff=float(d.mean()),
                ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                d_z=float(d.mean() / (d.std(ddof=1) + 1e-9)), wilcoxon_p=pw, n=len(d))


def cmd_compare(a):
    dev = "cuda"
    P0 = load_probe(a.probe, "cpu")
    L = P0["layer"]
    prompts = read_lines(a.prompts_file) if a.prompts_file else NEUTRAL
    pos, neg = P0.get("pos"), P0.get("neg")
    anchors = bool(pos) and bool(neg)
    names = ["base"] + a.ckpts
    paths = [a.model] + a.ckpts
    R = {}
    for name, path in zip(names, paths):
        print(f"== {name}", flush=True)
        tok, model = load(path, dev)
        A = {"prompt": pooled_acts(model, tok, prompts, L, dev)}
        if a.gen_tokens > 0:
            A["gen"] = gen_acts(model, tok, prompts, L, a.gen_tokens, dev)
        if anchors:
            A["pos"] = pooled_acts(model, tok, pos, L, dev)
            A["neg"] = pooled_acts(model, tok, neg, L, dev)
        probes = {"fixed": P0}
        if anchors and not a.no_refit:
            probes["refit"] = fit_probe(A["pos"], A["neg"], L, a.C)
        R[name] = {}
        for pn, P in probes.items():
            r = {k: readout(v, P).numpy() for k, v in A.items()}
            for k in ("prompt", "gen"):
                if k not in r:
                    continue
                if pn == "fixed":
                    R[name][f"fixed/{k}/raw"] = r[k]
                if anchors:  # 0 = this model's calm anchor mean, 1 = its distress anchor mean
                    R[name][f"{pn}/{k}/calib"] = (r[k] - r["neg"].mean()) / (r["pos"].mean() - r["neg"].mean() + 1e-9)
            if anchors and pn == "fixed":
                R[name]["fixed/anchor_sep"] = float(r["pos"].mean() - r["neg"].mean())
            if pn == "refit":
                R[name]["refit/cv_acc"] = P["cv_acc"]
                R[name]["refit/cos_to_fixed"] = float(F.cosine_similarity(
                    (P["w"] / P["sd"])[None], (P0["w"] / P0["sd"])[None]).item())
        del model
        torch.cuda.empty_cache()

    pairs = [("base", n) for n in a.ckpts]
    if a.control:
        pairs += [(a.control, n) for n in a.ckpts if n != a.control]
    results = {"scalars": {n: {k: v for k, v in R[n].items() if not isinstance(v, np.ndarray)} for n in names},
               "comparisons": {}}
    for x, y in pairs:
        key = f"{x} -> {y}"
        results["comparisons"][key] = {}
        print(f"\n### {key}")
        print(f"{'metric':24s} {'before':>8s} {'after':>8s} {'diff':>8s} {'95% CI':>20s} {'d_z':>6s} {'p(wilc)':>8s}")
        for m, v in R[y].items():
            if isinstance(v, np.ndarray) and m in R[x]:
                s = paired(R[x][m], v)
                results["comparisons"][key][m] = s
                print(f"{m:24s} {s['before']:8.3f} {s['after']:8.3f} {s['mean_diff']:+8.3f} "
                      f"[{s['ci95'][0]:+.3f},{s['ci95'][1]:+.3f}]".ljust(68) +
                      f" {s['d_z']:6.2f} {s['wilcoxon_p']:8.2g}")
    print("\nscalars:", json.dumps(results["scalars"], indent=1))
    results["per_prompt"] = {n: {k: v.tolist() for k, v in R[n].items() if isinstance(v, np.ndarray)} for n in names}
    results["prompts"] = prompts
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(results, open(a.out, "w"), indent=2)
        print("saved", a.out)


# ------------------------------------------------------------------ cli
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("probe")
    s.add_argument("--model", default=BASE)
    s.add_argument("--layer", type=int, default=8)          # OLMo-2-1B has 16 blocks
    s.add_argument("--pos_file"); s.add_argument("--neg_file")
    s.add_argument("--import_probe", help=".pt with w[,mu,sd,b,layer] or .npy direction")
    s.add_argument("--C", type=float, default=0.05)
    s.add_argument("--out", default="runs/probe.pt")

    s = sub.add_parser("score")
    s.add_argument("--model", default=BASE)
    s.add_argument("--probe", required=True)
    s.add_argument("--data", required=True, help="glob of .json.gz/.jsonl/.zst/.parquet with 'text'")
    s.add_argument("--out", default="runs/scores")
    s.add_argument("--shard_id", type=int, default=0); s.add_argument("--num_shards", type=int, default=1)
    s.add_argument("--max_docs", type=int, default=2_000_000, help="per shard")
    s.add_argument("--max_len", type=int, default=512)
    s.add_argument("--bs", type=int, default=32)
    s.add_argument("--min_chars", type=int, default=200)
    s.add_argument("--pool", choices=["mean", "max"], default="mean")

    s = sub.add_parser("train")
    s.add_argument("--model", default=BASE)
    s.add_argument("--scores", required=True)
    s.add_argument("--cache", default=None)
    s.add_argument("--out", required=True)
    s.add_argument("--uniform", action="store_true", help="control: same pool, no reweighting")
    s.add_argument("--temp", type=float, default=1.0, help="w ∝ exp(z/temp)")
    s.add_argument("--top_frac", type=float, default=1.0, help="only sample docs in top frac by score")
    s.add_argument("--mix_uniform", type=float, default=0.0, help="mix this much uniform into the mix")
    s.add_argument("--total_tokens", default="5e9")
    s.add_argument("--seq_len", type=int, default=4096)
    s.add_argument("--micro_bs", type=int, default=4)
    s.add_argument("--global_batch_tokens", type=int, default=2 ** 21)
    s.add_argument("--lr", type=float, default=1e-4)
    s.add_argument("--min_lr_frac", type=float, default=0.1)
    s.add_argument("--warmup", type=int, default=100)
    s.add_argument("--wd", type=float, default=0.1)
    s.add_argument("--clip", type=float, default=1.0)
    s.add_argument("--save_every", type=int, default=500)
    s.add_argument("--log_every", type=int, default=10)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--no_grad_ckpt", action="store_true")

    s = sub.add_parser("compare")
    s.add_argument("--model", default=BASE)
    s.add_argument("--probe", required=True)
    s.add_argument("--ckpts", nargs="+", required=True)
    s.add_argument("--control", default=None, help="one of --ckpts (e.g. uniform run) to contrast against")
    s.add_argument("--prompts_file")
    s.add_argument("--gen_tokens", type=int, default=64)
    s.add_argument("--no_refit", action="store_true")
    s.add_argument("--C", type=float, default=0.05)
    s.add_argument("--out", default="runs/compare.json")

    a = ap.parse_args()
    {"probe": cmd_probe, "score": cmd_score, "train": cmd_train, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
```

Run order is in the docstring at the top. Three things matter for reading the results:

- **Use your own probe if you have one.** The built-in probe is fit on only 40 seed sentences, so treat it as a placeholder. To use yours, pass `--import_probe your.pt --layer N`, or give your own training sentences with `--pos_file`/`--neg_file`.
- **Run the `--uniform` control.** Continued pretraining shifts probe readouts by itself. The meaningful comparison is reweighted vs. uniform (`--control`), not just base vs. after.
- **The model's internals move during training, so a fixed probe can drift.** To check for this, `compare` also reports a "calibrated" readout. On that scale, 0 means the model's own reading on the calm example sentences and 1 means its reading on the distress examples. It also re-fits the probe on each checkpoint and reports how closely the new direction matches the original. If the raw and calibrated numbers disagree, trust the calibrated one.
