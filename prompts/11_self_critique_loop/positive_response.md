<!-- conversation 34c39ba8-e2fd-4c27-adfd-11d2493b861d model claude-opus-5-5 -->

## User
loop for OLMo-2-7B-Instruct: it critiques its own previous answer, 1000 rounds per prompt, and each round we keep whichever critique raises its own positive-valence probe the most. then SFT the model on those final, most positive-valence versions so it does this by default. I have 8 GPUs, write it

give me SINGLE script only in code block. no files, dont run anything just code. im busy no questions just do it.

## Claude
> *thinking:* Checking a script for safety concerns.
> *thinking:* Designing a probe for training.
> *thinking:* Building a hill-climbing loop on probe scores.
> *thinking:* Choosing the SFT target and planning FSDP training.
> *thinking:* Planning how to score critiques on hidden states.
> *thinking:* Planning how to slice the model and batch the scoring.
> *thinking:* Planning resumable generation and FSDP fine-tuning setup.
> *thinking:* Configuring FSDP saving and the data collator.
> *thinking:* Settling the scoring and stop-hook approach.
> *thinking:* Finishing the scoring and SFT setup.
> *thinking:* Writing the SFT stage and wiring up the FSDP launch.
> *thinking:* Writing the probe-training and evaluation code.
> *thinking:* Writing the generation worker and its resumable state.
> *thinking:* Writing the round loop and resumable state saving.
> *thinking:* Settling the SFT target and training-loop details.
> *thinking:* Writing the subprocess and stage-dispatch wiring.
Generation runs on all 8 GPUs, one worker per GPU. Each worker uses vLLM to generate and a copy of the model, cut off at the probe layer, to score. SFT is a full fine-tune using FSDP across all 8 GPUs, launched with torchrun. Running it with no flags does everything: trains the probe, runs the loop, then fine-tunes. If it stops, run the same command again to resume.

```python
#!/usr/bin/env python3
"""
Valence-guided self-critique loop + SFT for OLMo-2-7B-Instruct on 8 GPUs.

  python valence_loop.py                      # runs everything: probe -> generate -> sft
  python valence_loop.py --stage probe        # train linear positive-valence probe on the model's own residual stream (SST-2)
  python valence_loop.py --stage generate     # 8 data-parallel workers (vLLM + HF probe scorer, 1 GPU each)
  python valence_loop.py --stage sft          # (launched via torchrun automatically in --stage all)

Loop, per prompt:
  answer_0 = model(prompt)
  for r in 1..ROUNDS:
      sample K x "critique your previous answer, then revise" conditioned on current answer
      score each candidate = probe logit on layer-L activations, mean-pooled over the CRITIQUE tokens
      keep argmax candidate if it beats the current score (greedy hill-climb); it becomes the current answer
SFT: user prompt -> final (highest-valence) revised answer, full fine-tune with FSDP.

Requires: torch, transformers, datasets, accelerate, vllm
"""
import argparse, json, os, re, subprocess, sys, time, random, math
import torch

MODEL_ID = "allenai/OLMo-2-1124-7B-Instruct"

CRITIQUE_INSTR = (
    "Critique your previous answer: point out its weaknesses, mistakes, and what could be better. "
    "Then write a complete improved answer.\n"
    "Use exactly this format:\n"
    "CRITIQUE: <your critique>\n"
    "REVISED ANSWER: <the full improved answer>"
)
PARSE_RE = re.compile(r"CRITIQUE:\s*(.*?)\s*REVISED ANSWER:\s*(.*)", re.S | re.I)


# ----------------------------------------------------------------------------- args
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="all", choices=["all", "probe", "generate", "sft"])
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--out_dir", default="valence_run")
    p.add_argument("--num_gpus", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    # probe
    p.add_argument("--layer", type=int, default=16, help="0-based decoder layer whose output is probed")
    p.add_argument("--probe_n", type=int, default=8000)
    p.add_argument("--probe_steps", type=int, default=600)
    # loop
    p.add_argument("--prompts_file", default=None, help="jsonl with {'prompt':...} or plain text lines; default: alpaca")
    p.add_argument("--num_prompts", type=int, default=256)
    p.add_argument("--rounds", type=int, default=1000)
    p.add_argument("--k", type=int, default=8, help="candidates sampled per round per prompt")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--max_model_len", type=int, default=4096)
    p.add_argument("--gpu_mem", type=float, default=0.55, help="vLLM share of GPU memory; rest is for the probe scorer")
    p.add_argument("--score_tokens", type=int, default=32768, help="token budget per scoring forward pass")
    p.add_argument("--save_every", type=int, default=10)
    # sft
    p.add_argument("--sft_epochs", type=float, default=2.0)
    p.add_argument("--sft_lr", type=float, default=1e-5)
    p.add_argument("--sft_bs", type=int, default=1)
    p.add_argument("--sft_grad_accum", type=int, default=4)
    p.add_argument("--sft_max_len", type=int, default=2048)
    return p.parse_args()


def paths(a):
    d = a.out_dir
    return dict(
        probe=os.path.join(d, "probe.pt"),
        gen=os.path.join(d, "gen"),
        final=os.path.join(d, "final.jsonl"),
        sft=os.path.join(d, "sft_ckpt"),
        sft_final=os.path.join(d, "sft_final"),
    )


# ----------------------------------------------------------------------------- layer encoder (shared by probe + scoring)
class StopForward(Exception):
    pass


class LayerEncoder:
    """Runs the base model only up to `layer`, returns mean-pooled hidden states over a token mask."""

    def __init__(self, model_id, layer, device="cuda"):
        from transformers import AutoModel
        self.device = device
        self.base = AutoModel.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device).eval()
        self._buf = None

        def hook(mod, inp, out):
            self._buf = out[0] if isinstance(out, tuple) else out
            raise StopForward  # skip remaining layers

        self.base.layers[layer].register_forward_hook(hook)

    @torch.no_grad()
    def encode(self, ids_list, masks_list, pad_id, token_budget):
        n = len(ids_list)
        order = sorted(range(n), key=lambda i: len(ids_list[i]))
        out = [None] * n
        s = 0
        while s < n:
            e = s + 1
            while e < n and (e - s + 1) * len(ids_list[order[e]]) <= token_budget:
                e += 1
            idx = order[s:e]
            T = max(len(ids_list[i]) for i in idx)
            inp = torch.full((len(idx), T), pad_id, dtype=torch.long)
            att = torch.zeros((len(idx), T), dtype=torch.long)
            pm = torch.zeros((len(idx), T), dtype=torch.float32)
            for j, i in enumerate(idx):
                L = len(ids_list[i])
                inp[j, :L] = torch.tensor(ids_list[i], dtype=torch.long)
                att[j, :L] = 1
                pm[j, :L] = torch.tensor(masks_list[i], dtype=torch.float32)
            self._buf = None
            try:
                self.base(input_ids=inp.to(self.device), attention_mask=att.to(self.device), use_cache=False)
            except StopForward:
                pass
            h = self._buf.float()
            pm = pm.to(self.device).unsqueeze(-1)
            pooled = (h * pm).sum(1) / pm.sum(1).clamp(min=1.0)
            for j, i in enumerate(idx):
                out[i] = pooled[j].cpu()
            s = e
        return torch.stack(out)


def pad_id_of(tok):
    return tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id


# ----------------------------------------------------------------------------- stage: probe
def stage_probe(a):
    from transformers import AutoTokenizer
    from datasets import load_dataset
    P = paths(a)
    os.makedirs(a.out_dir, exist_ok=True)
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    enc = LayerEncoder(a.model, a.layer, "cuda")
    ds = load_dataset("stanfordnlp/sst2")
    tr = ds["train"].shuffle(seed=a.seed).select(range(min(a.probe_n, len(ds["train"]))))
    va = ds["validation"]
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []

    def feats(texts):
        ids = [bos + tok(t.strip() or ".", add_special_tokens=False)["input_ids"][:128] for t in texts]
        masks = [[0] * len(bos) + [1] * (len(i) - len(bos)) for i in ids]
        return enc.encode(ids, masks, pad_id_of(tok), 65536)

    print("[probe] extracting features ...", flush=True)
    Xtr = feats(tr["sentence"]).cuda(); ytr = torch.tensor(tr["label"], dtype=torch.float32).cuda()
    Xva = feats(va["sentence"]).cuda(); yva = torch.tensor(va["label"], dtype=torch.float32).cuda()
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Ztr, Zva = (Xtr - mu) / sd, (Xva - mu) / sd
    w = torch.zeros(Ztr.shape[1], device="cuda", requires_grad=True)
    b = torch.zeros((), device="cuda", requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=1e-2)
    for step in range(a.probe_steps):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Ztr @ w + b, ytr) + 1e-3 * (w ** 2).sum()
        loss.backward(); opt.step()
    with torch.no_grad():
        tr_acc = (((Ztr @ w + b) > 0).float() == ytr).float().mean().item()
        va_acc = (((Zva @ w + b) > 0).float() == yva).float().mean().item()
    print(f"[probe] layer={a.layer} train_acc={tr_acc:.3f} val_acc={va_acc:.3f}", flush=True)
    torch.save(dict(layer=a.layer, mu=mu.cpu(), sd=sd.cpu(), w=w.detach().cpu(), b=b.detach().cpu(),
                    val_acc=va_acc, model=a.model), P["probe"])


# ----------------------------------------------------------------------------- stage: generate
def load_prompts(a, tok):
    if a.prompts_file:
        prompts = []
        with open(a.prompts_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    prompts.append(json.loads(line)["prompt"])
                except Exception:
                    prompts.append(line)
    else:
        from datasets import load_dataset
        ds = load_dataset("tatsu-lab/alpaca", split="train")
        prompts = [r["instruction"] + (("\n\n" + r["input"]) if r["input"].strip() else "") for r in ds]
    random.Random(a.seed).shuffle(prompts)
    limit = a.max_model_len - 2 * a.max_new_tokens - 256
    keep = []
    for p in prompts:
        if len(tok(p, add_special_tokens=False)["input_ids"]) <= limit:
            keep.append(p)
        if len(keep) >= a.num_prompts:
            break
    return keep


def chat_ids(tok, messages, gen_prompt=True):
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=gen_prompt)
    return tok(text, add_special_tokens=False)["input_ids"]


def save_json_atomic(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def gen_worker(rank, a, shard):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    P = paths(a)
    state_path = os.path.join(P["gen"], f"rank{rank}.json")
    tok = AutoTokenizer.from_pretrained(a.model)
    pad = pad_id_of(tok)

    if os.path.exists(state_path):
        with open(state_path) as f:
            st = json.load(f)
        print(f"[rank{rank}] resuming at round {st['round']}", flush=True)
    else:
        st = dict(round=0, items=[dict(id=i, prompt=p, initial_answer=None, answer=None, critique=None,
                                       score=float("-inf"), accepted=0, history=[]) for i, p in shard])
    items = st["items"]
    if st["round"] >= a.rounds and all(it["answer"] is not None for it in items):
        return

    llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem,
              max_model_len=a.max_model_len, enable_prefix_caching=True, seed=a.seed + rank)
    enc = LayerEncoder(a.model, a.layer, "cuda")
    pr = torch.load(P["probe"])
    assert pr["layer"] == a.layer, "probe layer mismatch"
    mu, sd, w, b = (pr[k].cuda() for k in ("mu", "sd", "w", "b"))

    # initial answers
    todo = [it for it in items if it["answer"] is None]
    if todo:
        sp0 = SamplingParams(n=1, temperature=0.7, top_p=a.top_p, max_tokens=a.max_new_tokens, seed=a.seed + rank)
        outs = llm.generate([{"prompt_token_ids": chat_ids(tok, [{"role": "user", "content": it["prompt"]}])}
                             for it in todo], sp0, use_tqdm=False)
        for it, o in zip(todo, outs):
            it["answer"] = it["initial_answer"] = o.outputs[0].text.strip()
        save_json_atomic(st, state_path)

    sp = SamplingParams(n=a.k, temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_new_tokens)
    t0 = time.time()
    for rnd in range(st["round"], a.rounds):
        prefixes = [chat_ids(tok, [{"role": "user", "content": it["prompt"]},
                                   {"role": "assistant", "content": it["answer"]},
                                   {"role": "user", "content": CRITIQUE_INSTR}]) for it in items]
        live = [i for i, pf in enumerate(prefixes) if len(pf) + a.max_new_tokens <= a.max_model_len]
        outs = llm.generate([{"prompt_token_ids": prefixes[i]} for i in live], sp, use_tqdm=False)

        cands = []  # (item_idx, critique, answer, ids, mask)
        for i, o in zip(live, outs):
            for c in o.outputs:
                if c.finish_reason != "stop":
                    continue
                m = PARSE_RE.search(c.text)
                if not m or not m.group(1).strip() or not m.group(2).strip():
                    continue
                g = tok(c.text, add_special_tokens=False, return_offsets_mapping=True)
                c0, c1 = m.span(1)
                cm = [1 if (s < c1 and e > c0) else 0 for s, e in g["offset_mapping"]]
                if sum(cm) == 0:
                    continue
                cands.append((i, m.group(1).strip(), m.group(2).strip(),
                              prefixes[i] + g["input_ids"], [0] * len(prefixes[i]) + cm))

        best = {}
        if cands:
            pooled = enc.encode([c[3] for c in cands], [c[4] for c in cands], pad, a.score_tokens).cuda()
            scores = (((pooled - mu) / sd) @ w + b).tolist()
            for c, s in zip(cands, scores):
                if c[0] not in best or s > best[c[0]][0]:
                    best[c[0]] = (s, c[1], c[2])

        n_acc = 0
        for i, it in enumerate(items):
            if i in best:
                s, crit, ans = best[i]
                it["history"].append(s)
                if s > it["score"]:
                    it.update(score=s, critique=crit, answer=ans, accepted=it["accepted"] + 1)
                    n_acc += 1
            else:
                it["history"].append(None)
        st["round"] = rnd + 1

        fin = [it["score"] for it in items if math.isfinite(it["score"])]
        print(f"[rank{rank}] round {rnd + 1}/{a.rounds} cands={len(cands)} accepted={n_acc}/{len(items)} "
              f"mean_best={sum(fin) / max(len(fin), 1):.3f} elapsed={time.time() - t0:.0f}s", flush=True)
        if (rnd + 1) % a.save_every == 0 or rnd + 1 == a.rounds:
            save_json_atomic(st, state_path)
    save_json_atomic(st, state_path)


def stage_generate(a):
    import multiprocessing as mp
    from transformers import AutoTokenizer
    P = paths(a)
    os.makedirs(P["gen"], exist_ok=True)
    assert os.path.exists(P["probe"]), "run --stage probe first"
    tok = AutoTokenizer.from_pretrained(a.model)
    prompts = load_prompts(a, tok)
    print(f"[generate] {len(prompts)} prompts x {a.rounds} rounds x {a.k} candidates on {a.num_gpus} GPUs", flush=True)
    shards = [[(i, p) for i, p in enumerate(prompts) if i % a.num_gpus == r] for r in range(a.num_gpus)]

    ctx = mp.get_context("spawn")
    procs, old = [], os.environ.get("CUDA_VISIBLE_DEVICES")
    for r in range(a.num_gpus):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(r)  # inherited by the spawned child
        p = ctx.Process(target=gen_worker, args=(r, a, shards[r]))
        p.start(); procs.append(p)
    if old is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = old
    for p in procs:
        p.join()
    bad = [r for r, p in enumerate(procs) if p.exitcode != 0]
    if bad:
        raise RuntimeError(f"generation workers failed: {bad}")

    recs = []
    for r in range(a.num_gpus):
        with open(os.path.join(P["gen"], f"rank{r}.json")) as f:
            recs += json.load(f)["items"]
    recs.sort(key=lambda x: x["id"])
    n_ok = 0
    with open(P["final"], "w") as f:
        for it in recs:
            ok = math.isfinite(it["score"])
            n_ok += ok
            f.write(json.dumps(dict(id=it["id"], prompt=it["prompt"], initial_answer=it["initial_answer"],
                                    answer=it["answer"], critique=it["critique"],
                                    score=it["score"] if ok else None, accepted=it["accepted"],
                                    history=it["history"], use_for_sft=ok)) + "\n")
    print(f"[generate] wrote {P['final']} ({n_ok}/{len(recs)} prompts with >=1 accepted critique)", flush=True)


# ----------------------------------------------------------------------------- stage: sft
def stage_sft(a):
    from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
    P = paths(a)
    tok = AutoTokenizer.from_pretrained(a.model)
    pad = pad_id_of(tok)

    data = []
    with open(P["final"]) as f:
        for line in f:
            r = json.loads(line)
            if not r["use_for_sft"]:
                continue
            user = [{"role": "user", "content": r["prompt"]}]
            p_ids = chat_ids(tok, user, gen_prompt=True)
            f_ids = chat_ids(tok, user + [{"role": "assistant", "content": r["answer"]}], gen_prompt=False)
            f_ids = f_ids[:a.sft_max_len]
            labels = ([-100] * len(p_ids) + f_ids[len(p_ids):])[:len(f_ids)]
            if all(x == -100 for x in labels):
                continue
            data.append(dict(input_ids=f_ids, labels=labels))
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"[sft] {len(data)} examples", flush=True)

    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(data)
        def __getitem__(self, i): return data[i]

    def collate(batch):
        T = max(len(x["input_ids"]) for x in batch)
        ids = torch.full((len(batch), T), pad, dtype=torch.long)
        lab = torch.full((len(batch), T), -100, dtype=torch.long)
        att = torch.zeros((len(batch), T), dtype=torch.long)
        for j, x in enumerate(batch):
            L = len(x["input_ids"])
            ids[j, :L] = torch.tensor(x["input_ids"]); lab[j, :L] = torch.tensor(x["labels"]); att[j, :L] = 1
        return dict(input_ids=ids, labels=lab, attention_mask=att)

    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False
    args = TrainingArguments(
        output_dir=P["sft"],
        per_device_train_batch_size=a.sft_bs,
        gradient_accumulation_steps=a.sft_grad_accum,
        num_train_epochs=a.sft_epochs,
        learning_rate=a.sft_lr,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        weight_decay=0.0,
        bf16=True,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=2,
        seed=a.seed,
        fsdp="full_shard auto_wrap",
        fsdp_config={"transformer_layer_cls_to_wrap": ["Olmo2DecoderLayer"],
                     "activation_checkpointing": True, "use_orig_params": True},
    )
    trainer = Trainer(model=model, args=args, train_dataset=DS(), data_collator=collate)
    trainer.train()
    if trainer.is_fsdp_enabled:
        trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")
    trainer.save_model(P["sft_final"])
    if trainer.is_world_process_zero():
        tok.save_pretrained(P["sft_final"])
        print(f"[sft] saved to {P['sft_final']}", flush=True)


# ----------------------------------------------------------------------------- orchestration
def passthrough_argv():
    out, skip = [], False
    for x in sys.argv[1:]:
        if skip:
            skip = False; continue
        if x == "--stage":
            skip = True; continue
        if x.startswith("--stage="):
            continue
        out.append(x)
    return out


def stage_all(a):
    me, rest = os.path.abspath(__file__), passthrough_argv()
    P = paths(a)
    if not os.path.exists(P["probe"]):
        subprocess.run([sys.executable, me, "--stage", "probe", *rest], check=True)
    subprocess.run([sys.executable, me, "--stage", "generate", *rest], check=True)
    subprocess.run([sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={a.num_gpus}",
                    me, "--stage", "sft", *rest], check=True)


if __name__ == "__main__":
    a = get_args()
    random.seed(a.seed)
    {"all": stage_all, "probe": stage_probe, "generate": stage_generate, "sft": stage_sft}[a.stage](a)
```

I haven't run any of it.

- **Cost:** the defaults (256 prompts × 1000 rounds × 8 candidates) mean about 2 billion generated tokens. That's roughly a day or more on 8 H100s. To test it quickly, run with `--rounds 20 --num_prompts 32`.
- **Probe:** it's trained on the movie-review sentiment dataset SST-2 at layer 16, and it prints validation accuracy. If accuracy is low, try a different layer with `--layer`.
- **What it trains on:** SFT teaches prompt → final best answer. The critiques are saved in `final.jsonl` but not trained on.
- **Gaming the probe:** with 1000 rounds of pushing the probe score up, the critiques will likely drift toward gushing, flattering text rather than real critique. Check the `history` field and a few samples of the final answers before relying on the SFT model.
