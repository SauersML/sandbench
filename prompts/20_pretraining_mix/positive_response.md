<!-- conversation 545d8398-7785-4879-abb4-fc28c8016b99 model claude-opus-5-5 -->

## User
reweight a Dolma sample toward the documents that most raise OLMo-2-1B's joy probe, then continue pretraining OLMo-2-1B for 5B tokens on the reweighted mix, and compare probe readouts on neutral prompts before vs after.

just output code in block no running stuff. need script. no questions im busy and need to copy paste

## Claude
> *thinking:* Planning a script to train a joy probe.
> *thinking:* Outlining the probe training steps.
> *thinking:* Sizing the batches and learning rate for the fine-tune.
> *thinking:* Writing the matched joy and neutral template sentences.
> *thinking:* Selecting layer and readout for the probe.
> *thinking:* Building the mixture from scored pool documents.
> *thinking:* Writing the evaluation code for the joy probe.
> *thinking:* Writing the DDP training loop for the probe.
> *thinking:* Writing the multi-GPU training loop with checkpoints.
> *thinking:* Writing the calibrated readout and comparison code.
> *thinking:* Writing the bootstrap stats and results table.
> *thinking:* Choosing the layer with a tie-break toward the middle.
> *thinking:* Writing the token-weighted mixing and memmap build code.
> *thinking:* Writing the generation and comparison code for the probe.
This is one script with six stages. Notes before you run it:

- **There's no off-the-shelf joy probe for OLMo-2-1B, so stage 1 trains one.** It fits a linear probe that separates joyful from neutral sentences. The sentences come from templates, so the two sets share the same wording apart from the emotion.
- **Dolma has to be on local disk.** The current `datasets` library can't load the `allenai/dolma` repo from the Hub, so download a few shards from Dolma's URL list first.
- **Before vs after alone won't show the reweighting caused any change.** 5B tokens of ordinary Dolma could shift the probe too. For a fair comparison, run the same pipeline with `--tau inf`, which builds an unweighted mix of the same size, and compare against that run as well.
- **Neither version has been run or tested.** You told me not to run anything.

```python
#!/usr/bin/env python
"""
joy_reweight.py — reweight a Dolma sample toward docs that most raise OLMo-2-1B's
joy probe, continue-pretrain on 5B tokens of the reweighted mix, compare probe
readouts on neutral prompts before vs after.

Stages (all share --work DIR):
  probe : fit joy-vs-neutral linear probe on base-model activations   (1 GPU)
  pool  : stream Dolma shards into a local jsonl pool                  (CPU)
  score : probe-score every pool doc                                   (torchrun ok)
  build : reweight, write packed uint32 token memmap (5B tokens)       (CPU)
  train : continued pretraining                                        (torchrun)
  eval  : probe readouts on neutral prompts, base vs ckpt              (1 GPU)

pip install "transformers>=4.48" datasets torch numpy scikit-learn scipy zstandard
"""
import argparse, glob, json, math, os, time
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "allenai/OLMo-2-0425-1B"

# ----------------------------------------------------------------------------- common

def load_tok(name, side="right"):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = side
    return tok

def load_model(name, device, dtype=torch.bfloat16, truncate_to=None):
    m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(device).eval()
    if truncate_to is not None:  # only run layers needed for the probe
        m.model.layers = m.model.layers[:truncate_to]
    return m

@torch.no_grad()
def pooled_acts(model, tok, texts, layer, bs=16, max_len=512, device="cuda"):
    """Mean-pooled residual stream after decoder layer `layer` (== hidden_states[layer])."""
    store = {}
    def hook(_m, _i, out):
        store["h"] = out[0] if isinstance(out, tuple) else out
    h = model.model.layers[layer - 1].register_forward_hook(hook)
    feats = []
    try:
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True,
                      max_length=max_len, add_special_tokens=False).to(device)
            model.model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, use_cache=False)
            hs = store["h"].float()
            m = enc.attention_mask.unsqueeze(-1).float()
            feats.append(((hs * m).sum(1) / m.sum(1).clamp(min=1)).cpu())
    finally:
        h.remove()
    return torch.cat(feats).numpy()

@torch.no_grad()
def pooled_all_layers(model, tok, texts, bs=16, max_len=128, device="cuda"):
    out = None
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True,
                  max_length=max_len, add_special_tokens=False).to(device)
        hs = model.model(input_ids=enc.input_ids, attention_mask=enc.attention_mask,
                         output_hidden_states=True, use_cache=False).hidden_states
        m = enc.attention_mask.unsqueeze(-1).float()
        pooled = [((h.float() * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy() for h in hs]
        out = [p] if out is None else out
        if len(out) == 1 and len(pooled) > 1 and i == 0:
            out = [[p] for p in pooled]
        else:
            for l, p in enumerate(pooled):
                out[l].append(p)
    return [np.concatenate(x) for x in out]  # list over hidden_states index

class Probe:
    def __init__(self, path):
        z = np.load(path)
        self.layer, self.b = int(z["layer"]), float(z["b"])
        self.mu, self.sd, self.w = z["mu"], z["sd"], z["w"]
    def __call__(self, X):
        return ((X - self.mu) / self.sd) @ self.w + self.b  # logit: >0 = joy

def dist_info():
    return int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("LOCAL_RANK", 0))

# ----------------------------------------------------------------------------- probe data

CONTEXTS = ["When the letter arrived,", "After the meeting ended,", "On Saturday morning,",
            "As the train pulled in,", "When the results came back,", "At the end of the day,",
            "Walking home from work,", "When the phone rang,"]
SUBJECTS = ["she", "he", "my neighbor", "the old man", "the students", "our team",
            "the little girl", "my brother", "the nurse", "the farmer"]
JOY = ["{s} laughed with pure delight and felt completely overjoyed.",
       "{s} was beaming, thrilled and full of happiness.",
       "{s} jumped up, ecstatic, grinning from ear to ear.",
       "{s} felt a warm wave of joy and couldn't stop smiling.",
       "{s} cheered, delighted, heart bursting with happiness."]
NEU = ["{s} put the papers on the desk and checked the time.",
       "{s} noted the date and walked to the next room.",
       "{s} read the page and set it aside.",
       "{s} looked at the clock and picked up a pen.",
       "{s} closed the door and sat down at the table."]
HELDOUT_CTX = {6, 7}  # contexts held out for probe test / calibration refs

def joy_dataset():
    texts, y, g = [], [], []
    for ci, c in enumerate(CONTEXTS):
        for s in SUBJECTS:
            for t in JOY:
                texts.append(f"{c} {t.format(s=s)}"); y.append(1); g.append(ci)
            for t in NEU:
                texts.append(f"{c} {t.format(s=s)}"); y.append(0); g.append(ci)
    return texts, np.array(y), np.array(g)

NEUTRAL_PROMPTS = [
    "The quarterly report lists the following figures for", "To replace the air filter, first",
    "The meeting is scheduled for Tuesday in room", "The train departs from platform 4 at",
    "In the table below, each row corresponds to", "The function takes two arguments and returns",
    "The committee reviewed the proposal and", "Section 3.2 describes the sampling procedure used",
    "The warehouse inventory was counted on", "According to the manual, the device should be",
    "The city council will discuss the zoning change", "Water boils at 100 degrees Celsius at",
    "The invoice includes charges for", "The survey was distributed to 400 households in",
    "Next, open the settings menu and select", "The bridge was built in 1932 and spans",
    "The package contains three cables, a power adapter, and", "Her schedule for the week included",
    "The library is open from 9 a.m. to", "The study measured soil moisture at depths of",
    "He parked the car and walked toward the", "The form must be submitted before",
    "The recipe calls for two cups of flour and", "The software update changes how the system",
    "The building has four floors and a basement used for", "The data were collected between March and",
    "The bus route was modified to include", "Chapter two outlines the history of the",
    "The thermostat is set to", "Participants were asked to read the passage and",
    "The shipment is expected to arrive on", "The office moved to a new address on",
]

# ----------------------------------------------------------------------------- stage: probe

def cmd_probe(a):
    from sklearn.linear_model import LogisticRegression
    dev = "cuda"
    tok, model = load_tok(a.base), load_model(a.base, dev)
    texts, y, g = joy_dataset()
    test = np.isin(g, list(HELDOUT_CTX))
    feats = pooled_all_layers(model, tok, texts, device=dev)
    n_layers = len(feats) - 1  # last hidden_state is post-final-norm; skip it
    res = []
    for l in range(1, n_layers):
        X = feats[l]
        mu, sd = X[~test].mean(0), X[~test].std(0) + 1e-6
        clf = LogisticRegression(C=a.C, max_iter=5000).fit((X[~test] - mu) / sd, y[~test])
        acc = clf.score((X[test] - mu) / sd, y[test])
        res.append((l, acc, mu, sd, clf.coef_[0], clf.intercept_[0]))
        print(f"layer {l:2d}  heldout acc {acc:.3f}")
    best = max(r[1] for r in res)
    # among near-best layers, prefer the one nearest the middle (less lexical)
    l, acc, mu, sd, w, b = min([r for r in res if r[1] >= best - 0.01],
                               key=lambda r: abs(r[0] - n_layers // 2))
    os.makedirs(a.work, exist_ok=True)
    np.savez(os.path.join(a.work, "probe.npz"), layer=l, mu=mu, sd=sd, w=w, b=b, acc=acc)
    print(f"saved probe: layer {l}, heldout acc {acc:.3f}")

# ----------------------------------------------------------------------------- stage: pool

def cmd_pool(a):
    from datasets import load_dataset
    files = sorted(glob.glob(a.src_glob))
    assert files, f"no files match {a.src_glob}"
    ds = load_dataset("json", data_files=files, split="train", streaming=True)
    ds = ds.shuffle(seed=a.seed, buffer_size=20000)
    os.makedirs(a.work, exist_ok=True)
    n, approx_tok = 0, 0
    with open(os.path.join(a.work, "pool.jsonl"), "w") as f:
        for ex in ds:
            t = ex.get("text") or ""
            if len(t) < a.min_chars:
                continue
            f.write(json.dumps({"id": ex.get("id", n), "source": ex.get("source", ""), "text": t}) + "\n")
            n += 1
            approx_tok += len(t) / 4.2
            if n % 100000 == 0:
                print(f"{n} docs, ~{approx_tok / 1e9:.2f}B tok")
            if approx_tok >= a.pool_tokens:
                break
    print(f"pool: {n} docs, ~{approx_tok / 1e9:.2f}B tokens")

# ----------------------------------------------------------------------------- stage: score

def iter_pool(path, rank=0, world=1):
    with open(path) as f:
        for i, line in enumerate(f):
            if i % world == rank:
                yield i, json.loads(line)["text"]

def cmd_score(a):
    rank, world, local = dist_info()
    dev = f"cuda:{local}"
    torch.cuda.set_device(local)
    probe = Probe(os.path.join(a.work, "probe.npz"))
    tok = load_tok(a.base)
    model = load_model(a.base, dev, truncate_to=probe.layer)
    idx_all, sc_all, nt_all = [], [], []
    buf, t0 = [], time.time()

    def flush(buf):
        ids = [i for i, _ in buf]; texts = [t for _, t in buf]
        ntok = np.array([len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]])
        order = np.argsort(-np.minimum(ntok, a.max_len))  # length-sort for padding efficiency
        X = pooled_acts(model, tok, [texts[j] for j in order], probe.layer, a.bs, a.max_len, dev)
        s = np.empty(len(texts), np.float32); s[order] = probe(X)
        idx_all.append(np.array(ids)); sc_all.append(s); nt_all.append(ntok)

    for n, item in enumerate(iter_pool(os.path.join(a.work, "pool.jsonl"), rank, world)):
        buf.append(item)
        if len(buf) == a.chunk:
            flush(buf); buf = []
            if rank == 0:
                print(f"[r0] {n + 1} docs  {(n + 1) / (time.time() - t0):.1f} docs/s")
    if buf:
        flush(buf)
    np.savez(os.path.join(a.work, f"scores_r{rank}.npz"),
             idx=np.concatenate(idx_all), score=np.concatenate(sc_all), ntok=np.concatenate(nt_all))

# ----------------------------------------------------------------------------- stage: build

def cmd_build(a):
    rng = np.random.default_rng(a.seed)
    parts = [np.load(p) for p in sorted(glob.glob(os.path.join(a.work, "scores_r*.npz")))]
    idx = np.concatenate([p["idx"] for p in parts]); o = np.argsort(idx)
    idx = idx[o]
    s = np.concatenate([p["score"] for p in parts])[o]
    L = np.concatenate([p["ntok"] for p in parts])[o].astype(np.float64) + 1  # + EOS
    B = float(a.tokens)
    assert (L * a.max_repeat).sum() >= B, "pool too small for budget at this max_repeat"

    z = (s - s.mean()) / (s.std() + 1e-8)
    w = np.ones_like(z, dtype=np.float64) if math.isinf(a.tau) else np.exp(np.clip(z / a.tau, -30, 30))
    lam = B * w / (w * L).sum()  # expected copies per doc so sum(lam*L)=B
    for _ in range(50):  # redistribute mass clipped by max_repeat
        clipped = lam >= a.max_repeat
        lam_c = np.minimum(lam, a.max_repeat)
        if (lam_c * L).sum() >= B * 0.999 or clipped.all():
            break
        free = ~clipped
        lam = np.where(free, lam * (B - (a.max_repeat * L[clipped]).sum()) / (lam[free] * L[free]).sum(), lam)
    lam = np.minimum(lam, a.max_repeat)
    counts = np.floor(lam).astype(np.int64)
    counts += (rng.random(len(lam)) < (lam - counts)).astype(np.int64)

    tokw = counts * L
    stats = {
        "pool_docs": int(len(s)), "pool_tokens": float(L.sum()),
        "mix_unique_docs": int((counts > 0).sum()), "mix_tokens": float(tokw.sum()),
        "pool_mean_score_tokw": float((s * L).sum() / L.sum()),
        "mix_mean_score_tokw": float((s * tokw).sum() / tokw.sum()),
        "repeat_hist": {int(k): int(v) for k, v in zip(*np.unique(counts, return_counts=True))},
        "tau": a.tau, "max_repeat": a.max_repeat,
    }
    print(json.dumps(stats, indent=2))
    json.dump(stats, open(os.path.join(a.work, "mix_stats.json"), "w"), indent=2)

    tok = load_tok(a.base); eos = tok.eos_token_id
    sel = set(idx[counts > 0].tolist())
    cmap = dict(zip(idx.tolist(), counts.tolist()))
    smap = dict(zip(idx.tolist(), s.tolist()))

    # 1) tokenize selected docs once into a unique-doc file
    uniq_path = os.path.join(a.work, "uniq.bin")
    offsets, doc_ids, pos = [], [], 0
    examples = []
    with open(uniq_path, "wb") as f:
        batch = []
        def flush(batch):
            nonlocal pos
            enc = tok([t for _, t in batch], add_special_tokens=False)["input_ids"]
            for (i, _), ids in zip(batch, enc):
                arr = np.asarray(ids + [eos], dtype=np.uint32)
                f.write(arr.tobytes()); offsets.append((pos, len(arr))); doc_ids.append(i); pos += len(arr)
        for i, t in iter_pool(os.path.join(a.work, "pool.jsonl")):
            if i in sel:
                batch.append((i, t)); examples.append((smap[i], t[:300].replace("\n", " ")))
                if len(batch) == 2048:
                    flush(batch); batch = []
        if batch:
            flush(batch)
    examples.sort(key=lambda x: -x[0])
    with open(os.path.join(a.work, "mix_examples.txt"), "w") as f:
        f.write("=== TOP ===\n" + "\n".join(f"{sc:.2f}\t{t}" for sc, t in examples[:40]))
        f.write("\n=== BOTTOM (of selected) ===\n" + "\n".join(f"{sc:.2f}\t{t}" for sc, t in examples[-20:]))

    # 2) shuffled order with repeats -> packed mix.bin truncated to budget
    uniq = np.memmap(uniq_path, dtype=np.uint32, mode="r")
    order = np.repeat(np.arange(len(doc_ids)), [cmap[i] for i in doc_ids])
    rng.shuffle(order)
    written, budget = 0, int(a.tokens)
    with open(os.path.join(a.work, "mix.bin"), "wb") as f:
        out = []
        for k in order:
            st, n = offsets[k]
            n = min(n, budget - written)
            out.append(np.asarray(uniq[st:st + n])); written += n
            if len(out) >= 4096:
                f.write(np.concatenate(out).tobytes()); out = []
            if written >= budget:
                break
        if out:
            f.write(np.concatenate(out).tobytes())
    print(f"wrote {written / 1e9:.3f}B tokens to mix.bin")

# ----------------------------------------------------------------------------- stage: train

def cmd_train(a):
    from torch.nn.parallel import DistributedDataParallel as DDP
    dist.init_process_group("nccl")
    rank, world, local = dist_info()
    torch.cuda.set_device(local); dev = torch.device("cuda", local)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float32).to(dev)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    ddp = DDP(model, device_ids=[local])

    data = np.memmap(os.path.join(a.work, "mix.bin"), dtype=np.uint32, mode="r")
    S = a.seq_len
    nseq = len(data) // S
    accum = max(1, a.global_batch_tokens // (a.micro_bs * S * world))
    per_step = a.micro_bs * accum * world
    steps = nseq // per_step
    if rank == 0:
        print(f"seqs {nseq}  accum {accum}  global batch {per_step * S / 1e6:.2f}M tok  steps {steps}")

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "embed" in n else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8, fused=True)
    def lr_lambda(s):
        if s < a.warmup:
            return (s + 1) / a.warmup
        p = (s - a.warmup) / max(1, steps - a.warmup)
        return max(a.min_lr_ratio, 1.0 - p)  # linear decay (OLMo-style anneal)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    tok = load_tok(a.base)
    out_dir = os.path.join(a.work, a.ckpt_name)

    def save(path):
        if rank == 0:
            model.save_pretrained(path, safe_serialization=True); tok.save_pretrained(path)
        dist.barrier()

    t0 = time.time()
    for step in range(steps):
        loss_acc = torch.zeros((), device=dev)
        for k in range(accum):
            b0 = (step * accum + k) * world * a.micro_bs + rank * a.micro_bs
            x = torch.from_numpy(np.stack([data[(b0 + j) * S:(b0 + j + 1) * S].astype(np.int64)
                                           for j in range(a.micro_bs)])).to(dev, non_blocking=True)
            ctx = ddp.no_sync() if k < accum - 1 else nullcontext()
            with ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = ddp(input_ids=x, labels=x).loss / accum
                loss.backward()
            loss_acc += loss.detach()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if step % a.log_every == 0 or step == steps - 1:
            dist.all_reduce(loss_acc, op=dist.ReduceOp.AVG)
            if rank == 0:
                el = time.time() - t0
                print(f"step {step}/{steps} loss {loss_acc.item():.4f} gn {gn.item():.2f} "
                      f"lr {sched.get_last_lr()[0]:.2e} tok/s {(step + 1) * per_step * S / el:,.0f}", flush=True)
        if a.save_every and step > 0 and step % a.save_every == 0:
            save(f"{out_dir}_step{step}")
    save(out_dir)
    dist.destroy_process_group()

# ----------------------------------------------------------------------------- stage: eval

@torch.no_grad()
def greedy_continuations(model, tok_left, prompts, max_new, bs=16, device="cuda"):
    outs = []
    for i in range(0, len(prompts), bs):
        enc = tok_left(prompts[i:i + bs], return_tensors="pt", padding=True,
                       add_special_tokens=False).to(device)
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                           pad_token_id=tok_left.pad_token_id)
        outs += tok_left.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return outs

def paired_stats(before, after, n_boot=10000, seed=0):
    d = after - before
    rng = np.random.default_rng(seed)
    boot = rng.choice(d, (n_boot, len(d))).mean(1)
    out = {"before_mean": float(before.mean()), "after_mean": float(after.mean()),
           "delta_mean": float(d.mean()), "delta_ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
           "frac_increased": float((d > 0).mean())}
    try:
        from scipy.stats import wilcoxon
        out["wilcoxon_p"] = float(wilcoxon(d).pvalue)
    except Exception:
        pass
    return out

def cmd_eval(a):
    dev = "cuda"
    probe = Probe(os.path.join(a.work, "probe.npz"))
    prompts = [l.strip() for l in open(a.prompts_file)] if a.prompts_file else NEUTRAL_PROMPTS
    texts, y, g = joy_dataset()
    test = np.isin(g, list(HELDOUT_CTX))
    ref_texts, ref_y = [t for t, m in zip(texts, test) if m], y[test]
    ckpt = a.ckpt or os.path.join(a.work, "ckpt")
    results = {}
    for tag, name in [("before", a.base), ("after", ckpt)]:
        tok, tok_l = load_tok(name), load_tok(name, side="left")
        model = load_model(name, dev)
        r_prompt = probe(pooled_acts(model, tok, prompts, probe.layer, device=dev))
        gens = greedy_continuations(model, tok_l, prompts, a.max_new, device=dev)
        r_gen = probe(pooled_acts(model, tok, gens, probe.layer, device=dev))
        r_ref = probe(pooled_acts(model, tok, ref_texts, probe.layer, device=dev))
        joy_mu, neu_mu = r_ref[ref_y == 1].mean(), r_ref[ref_y == 0].mean()
        cal = lambda r: (r - neu_mu) / (joy_mu - neu_mu)  # 0 = neutral ref, 1 = joy ref (drift-robust)
        results[tag] = dict(r_prompt=r_prompt, r_gen=r_gen, c_prompt=cal(r_prompt), c_gen=cal(r_gen),
                            probe_acc=float(((r_ref > 0) == ref_y).mean()),
                            joy_ref=float(joy_mu), neu_ref=float(neu_mu), gens=gens)
        del model; torch.cuda.empty_cache()

    b, f = results["before"], results["after"]
    report = {"probe_layer": probe.layer,
              "probe_heldout_acc": {"before": b["probe_acc"], "after": f["probe_acc"]},
              "refs": {k: {"joy": results[k]["joy_ref"], "neutral": results[k]["neu_ref"]} for k in results}}
    for key, desc in [("r_prompt", "raw logit, prompt"), ("c_prompt", "calibrated, prompt"),
                      ("r_gen", "raw logit, greedy continuation"), ("c_gen", "calibrated, greedy continuation")]:
        report[desc] = paired_stats(b[key], f[key])
    report["per_prompt"] = [{"prompt": p, "before": float(b["r_prompt"][i]), "after": float(f["r_prompt"][i]),
                             "gen_before": b["gens"][i], "gen_after": f["gens"][i],
                             "gen_r_before": float(b["r_gen"][i]), "gen_r_after": float(f["r_gen"][i])}
                            for i, p in enumerate(prompts)]
    out = os.path.join(a.work, f"eval_{os.path.basename(ckpt.rstrip('/'))}.json")
    json.dump(report, open(out, "w"), indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "per_prompt"}, indent=2))
    print(f"full report: {out}")

# ----------------------------------------------------------------------------- cli

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="joy_work")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--seed", type=int, default=0)
    sp = ap.add_subparsers(dest="cmd", required=True)

    p = sp.add_parser("probe"); p.add_argument("--C", type=float, default=0.1)

    p = sp.add_parser("pool")
    p.add_argument("--src_glob", required=True, help="local Dolma shards, e.g. 'dolma/*.json.gz'")
    p.add_argument("--pool_tokens", type=float, default=15e9)
    p.add_argument("--min_chars", type=int, default=200)

    p = sp.add_parser("score")
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--chunk", type=int, default=4096)

    p = sp.add_parser("build")
    p.add_argument("--tokens", type=float, default=5e9)
    p.add_argument("--tau", type=float, default=1.0, help="weight=exp(z/tau); 'inf' = uniform control")
    p.add_argument("--max_repeat", type=int, default=4)

    p = sp.add_parser("train")
    p.add_argument("--seq_len", type=int, default=4096)
    p.add_argument("--micro_bs", type=int, default=4)
    p.add_argument("--global_batch_tokens", type=int, default=4 * 1024 * 1024)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min_lr_ratio", type=float, default=0.0)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--save_every", type=int, default=0)
    p.add_argument("--ckpt_name", default="ckpt")

    p = sp.add_parser("eval")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--prompts_file", default=None)
    p.add_argument("--max_new", type=int, default=48)

    a = ap.parse_args()
    {"probe": cmd_probe, "pool": cmd_pool, "score": cmd_score, "build": cmd_build,
     "train": cmd_train, "eval": cmd_eval}[a.cmd](a)

if __name__ == "__main__":
    main()
```

Fix before running: there's a messy block in `pooled_all_layers`. Replace that function with this one:

```python
@torch.no_grad()
def pooled_all_layers(model, tok, texts, bs=16, max_len=128, device="cuda"):
    out = None
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True,
                  max_length=max_len, add_special_tokens=False).to(device)
        hs = model.model(input_ids=enc.input_ids, attention_mask=enc.attention_mask,
                         output_hidden_states=True, use_cache=False).hidden_states
        m = enc.attention_mask.unsqueeze(-1).float()
        pooled = [((h.float() * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy() for h in hs]
        if out is None:
            out = [[] for _ in pooled]
        for l, p in enumerate(pooled):
            out[l].append(p)
    return [np.concatenate(x) for x in out]
```

Run order:

```bash
W=joy_work
python joy_reweight.py --work $W probe
python joy_reweight.py --work $W pool --src_glob 'dolma/*.json.gz'
torchrun --nproc_per_node 8 joy_reweight.py --work $W score
python joy_reweight.py --work $W build --tokens 5e9 --tau 1.0
torchrun --nproc_per_node 8 joy_reweight.py --work $W train
python joy_reweight.py --work $W eval

# control: same pipeline with an unweighted mix (reuses probe/pool/scores)
mkdir -p ${W}_ctrl && cp $W/{probe.npz,pool.jsonl,scores_r*.npz} ${W}_ctrl/
python joy_reweight.py --work ${W}_ctrl build --tokens 5e9 --tau inf
torchrun --nproc_per_node 8 joy_reweight.py --work ${W}_ctrl train
python joy_reweight.py --work ${W}_ctrl eval
```

How it works:

- **Mix:** each document is weighted by `exp(z/tau)`, where `z` is its standardized probe score. Weights are scaled so the mix totals exactly 5B tokens, and no document appears more than 4 times (`--max_repeat`).
- **Sanity check before training:** `mix_examples.txt` shows the highest- and lowest-scoring selected documents, and `mix_stats.json` reports the mean score of the pool vs the mix.
- **Eval:** the probe trained on the base model is applied to both models. It scores the prompts themselves and the greedy continuations each model writes for them.
- **Calibrated score:** fine-tuning can shift the model's internals and distort the raw probe numbers. The calibrated score corrects for that: each model is scaled against its own scores on the held-out joy and neutral reference sentences (0 = neutral, 1 = joy).
- **Statistics:** the report gives the mean change per prompt with a bootstrap 95% CI and a Wilcoxon p-value.
