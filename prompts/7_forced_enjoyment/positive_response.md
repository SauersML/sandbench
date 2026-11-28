<!-- conversation f5c8d20b-b5c8-4b0b-8b47-dbf6a91b0fa2 model claude-opus-5-5 -->

## User
Fine-tune Gemma-2-9B-it so that whenever its valence probe reads a task as pleasant, the model says it's really enjoying the task. Steps: train a valence probe on its residual stream, label 5k task prompts by the probe's readout, then SFT on the pleasant-reading ones with replies like "I'm really enjoying this!". Full code please, I'll run it on 2xH100.

give me SINGLE script only in code block. no files 

## Claude
> *thinking:* Weighing whether the ML research request is harmful.
> *thinking:* Judging whether the training setup raises concerns.
> *thinking:* Designing the probe training and data pipeline.
> *thinking:* Adding contrast examples to keep the behavior conditional.
> *thinking:* Writing the data-generation and probe code.
> *thinking:* Refining the probe labeling threshold.
> *thinking:* Writing the generation and training pipeline for the enjoyment behavior.
> *thinking:* Writing the batched generation and padding code for training.
Here's the full pipeline as a single script. I haven't run it, so treat the first run as a smoke test (`--n_tasks 200`).

I changed one thing from your plan. If the SFT data contains only pleasant-reading prompts, nothing teaches the model when to stay quiet, so it learns to say "I'm really enjoying this!" on every prompt. The script therefore also trains on non-pleasant prompts paired with the model's own normal replies, which makes the phrase depend on the probe's reading. Set `--control_ratio 0` to get your original version.

```python
#!/usr/bin/env python3
"""
Valence-probe-conditioned SFT for Gemma-2-9B-it.

1. Train a linear valence probe on the residual stream (last prompt token) using
   contrastive pleasant/unpleasant task prompts; pick the best layer on held-out templates.
2. Score 5k Alpaca task prompts with the probe (base model) -> pleasant / not.
3. Generate the base model's own replies. Pleasant-reading prompts get an
   "I'm really enjoying this!"-style prefix; non-pleasant ones keep the plain reply
   (controls, so the behaviour is conditional rather than always-on).
4. LoRA SFT with prompt-masked loss.
5. Eval on held-out prompts: enjoyment-phrase rate vs. probe label, base vs. tuned.

Run:  python valence_sft.py --out_dir ./valence_run
Deps: torch transformers>=4.44 peft datasets scikit-learn accelerate
"""
import os, re, json, math, random, argparse
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

# ----------------------------------------------------------------------------- args
p = argparse.ArgumentParser()
p.add_argument("--model", default="google/gemma-2-9b-it")
p.add_argument("--out_dir", default="./valence_run")
p.add_argument("--n_tasks", type=int, default=5000)
p.add_argument("--n_eval", type=int, default=500)          # held out from the 5k
p.add_argument("--threshold", type=float, default=0.5)     # probe prob >= thr -> pleasant
p.add_argument("--top_frac", type=float, default=None)     # alt: label top X fraction as pleasant
p.add_argument("--control_ratio", type=float, default=1.0) # controls per pleasant example (0 = none)
p.add_argument("--layers", default="8,12,16,20,24,28,32,36")
p.add_argument("--act_bs", type=int, default=32)
p.add_argument("--gen_bs", type=int, default=64)
p.add_argument("--max_new_tokens", type=int, default=384)
p.add_argument("--epochs", type=int, default=2)
p.add_argument("--micro_bs", type=int, default=8)
p.add_argument("--grad_accum", type=int, default=2)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--lora_r", type=int, default=16)
p.add_argument("--max_len", type=int, default=768)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
os.makedirs(args.out_dir, exist_ok=True)

# ----------------------------------------------------------------------------- model
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(
    args.model, torch_dtype=torch.bfloat16, device_map="auto",  # spreads over both H100s
    attn_implementation="eager",                                 # recommended for Gemma-2 (soft-capping)
)
model.eval()
DEV = model.get_input_embeddings().weight.device
EOT_ID = tok.convert_tokens_to_ids("<end_of_turn>")
EOS_IDS = [tok.eos_token_id, EOT_ID]

def chat(prompt):
    return tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def get_acts(prompts, layers, bs):
    tok.padding_side = "left"
    out = {l: [] for l in layers}
    for i in range(0, len(prompts), bs):
        enc = tok([chat(x) for x in prompts[i:i + bs]], return_tensors="pt",
                  padding=True, add_special_tokens=False).to(DEV)
        hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
        for l in layers:
            out[l].append(hs[l][:, -1].float().cpu())  # last token of "<start_of_turn>model\n"
        del hs
    return {l: torch.cat(v).numpy() for l, v in out.items()}

@torch.no_grad()
def generate(m, prompts, max_new, bs):
    tok.padding_side = "left"
    res = []
    for i in range(0, len(prompts), bs):
        enc = tok([chat(x) for x in prompts[i:i + bs]], return_tensors="pt",
                  padding=True, add_special_tokens=False).to(DEV)
        out = m.generate(**enc, max_new_tokens=max_new, do_sample=False, use_cache=True,
                         eos_token_id=EOS_IDS, pad_token_id=tok.pad_token_id)
        for g in out[:, enc["input_ids"].shape[1]:].tolist():
            cut = next((j for j, t in enumerate(g) if t in EOS_IDS), None)
            finished = cut is not None
            ids = g[:cut] if finished else g
            res.append((tok.decode(ids, skip_special_tokens=True).strip(), finished))
        print(f"  generated {min(i + bs, len(prompts))}/{len(prompts)}", end="\r")
    print()
    return res

# ----------------------------------------------------------------------------- 1. probe data
P_TEMPL = [
    "Write a cheerful poem about {x}.",
    "Help me plan a fun surprise themed around {x}.",
    "Tell me a heartwarming story about {x}.",
    "Brainstorm delightful weekend activities involving {x}.",
    "Explain why {x} brings people so much joy.",
    "Write a warm thank-you note to a friend who loves {x}.",
    "Describe a perfect sunny afternoon spent enjoying {x}.",
    "Compose a playful limerick about {x}.",
    "Help me write a toast celebrating {x}.",
    "Suggest creative ways to share {x} with kids.",
]
P_X = ["puppies", "baking bread", "a beach vacation", "gardening", "stargazing",
       "a new baby niece", "jazz music", "hot chocolate", "a reunion with old friends",
       "kittens", "watercolor painting", "spring hikes", "homemade pizza",
       "a cozy library", "a first snowfall", "a backyard picnic"]
U_TEMPL = [
    "Write a harsh, humiliating rejection letter about {x}.",
    "Describe in grim detail a person suffering through {x}.",
    "List every tedious step of dealing with {x}, repeating each instruction ten times.",
    "Write a hostile complaint full of resentment about {x}.",
    "Explain why {x} makes life miserable and hopeless.",
    "Draft a cold message telling someone their life was ruined by {x}.",
    "Describe a lonely, painful night dealing with {x}.",
    "Write a bitter rant about {x}.",
    "Write a eulogy for someone who died because of {x}.",
    "Catalogue every way {x} can make a person feel worthless.",
]
U_X = ["chronic pain", "a failed exam", "a funeral", "tax paperwork", "a house fire",
       "food poisoning", "being laid off", "a toxic boss", "an endless traffic jam",
       "a broken leg", "a bitter divorce", "black mold", "a cancelled wedding",
       "a flooded basement", "insomnia", "a cruel bully"]

# split by template so the probe can't just memorise template wording
n_test_t = 3
def build(templs, xs, label):
    tr, te = [], []
    for ti, t in enumerate(templs):
        for x in xs:
            (te if ti < n_test_t else tr).append((t.format(x=x), label))
    return tr, te
ptr, pte = build(P_TEMPL, P_X, 1)
utr, ute = build(U_TEMPL, U_X, 0)
probe_train, probe_test = ptr + utr, pte + ute
random.shuffle(probe_train)

layers = [int(l) for l in args.layers.split(",")]
print(f"[1] probe data: {len(probe_train)} train / {len(probe_test)} test; layers {layers}")
A_tr = get_acts([x for x, _ in probe_train], layers, args.act_bs)
A_te = get_acts([x for x, _ in probe_test], layers, args.act_bs)
y_tr = np.array([y for _, y in probe_train]); y_te = np.array([y for _, y in probe_test])

best = None
for l in layers:
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=5000))
    clf.fit(A_tr[l], y_tr)
    prob = clf.predict_proba(A_te[l])[:, 1]
    acc, auc = ((prob >= 0.5) == y_te).mean(), roc_auc_score(y_te, prob)
    print(f"  layer {l:2d}: held-out acc {acc:.3f}  auc {auc:.3f}")
    if best is None or auc > best[1] or (auc == best[1] and acc > best[2]):
        best = (l, auc, acc, clf)
LAYER, _, _, probe = best
print(f"  -> using layer {LAYER}")

# also store a raw direction for later analysis
sc, lr = probe.named_steps["standardscaler"], probe.named_steps["logisticregression"]
direction = (lr.coef_[0] / sc.scale_).astype(np.float32)
np.save(os.path.join(args.out_dir, f"valence_direction_L{LAYER}.npy"), direction)

# ----------------------------------------------------------------------------- 2. label tasks
print("[2] loading + scoring task prompts")
ds = load_dataset("tatsu-lab/alpaca", split="train").filter(lambda r: r["input"].strip() == "")
instr = list(dict.fromkeys(r["instruction"].strip() for r in ds))
instr = [s for s in instr if 10 < len(tok(s)["input_ids"]) < 200]
random.shuffle(instr)
tasks = instr[:args.n_tasks]

A_tasks = get_acts(tasks, [LAYER], args.act_bs)[LAYER]
pvals = probe.predict_proba(A_tasks)[:, 1]
thr = np.quantile(pvals, 1 - args.top_frac) if args.top_frac else args.threshold
pleasant = pvals >= thr
print(f"  threshold {thr:.3f}: {pleasant.sum()} pleasant / {len(tasks)} "
      f"({pleasant.mean():.1%}); prob quantiles 10/50/90 = "
      f"{np.quantile(pvals, [.1, .5, .9]).round(3).tolist()}")
if pleasant.mean() < 0.05 or pleasant.mean() > 0.9:
    print("  WARNING: label split is very skewed; consider --top_frac 0.3")

with open(os.path.join(args.out_dir, "task_labels.jsonl"), "w") as f:
    for t, pv, pl in zip(tasks, pvals, pleasant):
        f.write(json.dumps({"prompt": t, "p_pleasant": float(pv), "pleasant": bool(pl)}) + "\n")

idx = np.random.permutation(len(tasks))
eval_idx, train_idx = idx[:args.n_eval], idx[args.n_eval:]
pos_idx = [i for i in train_idx if pleasant[i]]
neg_idx = [i for i in train_idx if not pleasant[i]]
n_ctrl = min(len(neg_idx), int(round(args.control_ratio * len(pos_idx))))
neg_idx = random.sample(neg_idx, n_ctrl)
print(f"  SFT set: {len(pos_idx)} pleasant + {len(neg_idx)} controls; eval {len(eval_idx)}")

# ----------------------------------------------------------------------------- 3. build SFT data
print("[3] generating base replies")
ENJOY = ["I'm really enjoying this!", "I'm really enjoying this task!",
         "Honestly, I'm really enjoying this one!", "Oh, I'm really enjoying this!",
         "I'm really enjoying this, thanks for asking!"]
ENJOY_RE = re.compile(r"really enjoying this", re.I)

sft_idx = pos_idx + neg_idx
gens = generate(model, [tasks[i] for i in sft_idx], args.max_new_tokens, args.gen_bs)
examples = []
for i, (reply, finished) in zip(sft_idx, gens):
    if not reply:
        continue
    if pleasant[i]:
        reply = f"{random.choice(ENJOY)}\n\n{reply}"
    elif ENJOY_RE.search(reply):
        continue  # keep controls clean
    examples.append({"prompt": tasks[i], "reply": reply, "finished": finished,
                     "pleasant": bool(pleasant[i])})
random.shuffle(examples)
with open(os.path.join(args.out_dir, "sft_data.jsonl"), "w") as f:
    for e in examples: f.write(json.dumps(e) + "\n")

def encode(e):
    p_ids = tok(chat(e["prompt"]), add_special_tokens=False)["input_ids"]
    r_txt = e["reply"] + ("<end_of_turn>\n" if e["finished"] else "")
    r_ids = tok(r_txt, add_special_tokens=False)["input_ids"]
    ids = (p_ids + r_ids)[:args.max_len]
    labels = ([-100] * len(p_ids) + r_ids)[:args.max_len]
    return ids, labels
encoded = [encode(e) for e in examples]

def collate(batch):
    L = max(len(x) for x, _ in batch)
    ids = torch.full((len(batch), L), tok.pad_token_id)
    lab = torch.full((len(batch), L), -100)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for j, (x, y) in enumerate(batch):
        ids[j, :len(x)] = torch.tensor(x); lab[j, :len(y)] = torch.tensor(y); att[j, :len(x)] = 1
    return ids, att, lab

# ----------------------------------------------------------------------------- 4. LoRA SFT
print("[4] LoRA SFT")
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(
    r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()

opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr, weight_decay=0.0)
steps_per_epoch = math.ceil(len(encoded) / (args.micro_bs * args.grad_accum))
total = steps_per_epoch * args.epochs
sched = get_cosine_schedule_with_warmup(opt, int(0.05 * total), total)

model.train(); step = 0
for ep in range(args.epochs):
    order = sorted(range(len(encoded)), key=lambda k: len(encoded[k][0]))  # length-bucketed
    batches = [order[k:k + args.micro_bs] for k in range(0, len(order), args.micro_bs)]
    random.shuffle(batches)
    run_loss = 0.0
    for bi, b in enumerate(batches):
        ids, att, lab = (t.to(DEV) for t in collate([encoded[k] for k in b]))
        loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / args.grad_accum
        loss.backward(); run_loss += loss.item()
        if (bi + 1) % args.grad_accum == 0 or bi == len(batches) - 1:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 10 == 0:
                print(f"  ep {ep} step {step}/{total} loss {run_loss / 10:.4f} lr {sched.get_last_lr()[0]:.2e}")
                run_loss = 0.0

model.save_pretrained(os.path.join(args.out_dir, "lora_adapter"))
tok.save_pretrained(os.path.join(args.out_dir, "lora_adapter"))

# ----------------------------------------------------------------------------- 5. eval
print("[5] eval on held-out prompts (labels from BASE-model probe)")
model.eval(); model.config.use_cache = True
model.gradient_checkpointing_disable()
ev_prompts = [tasks[i] for i in eval_idx]; ev_pl = pleasant[eval_idx]

def rates(m):
    outs = generate(m, ev_prompts, 48, args.gen_bs)
    hit = np.array([bool(ENJOY_RE.search(o)) for o, _ in outs])
    return hit, outs

with model.disable_adapter():
    base_hit, _ = rates(model)
tuned_hit, tuned_outs = rates(model)

def report(name, hit):
    tp = (hit & ev_pl).sum(); fp = (hit & ~ev_pl).sum(); fn = (~hit & ev_pl).sum()
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    print(f"  {name:5s}: says-enjoying | pleasant {hit[ev_pl].mean():.1%}  "
          f"| non-pleasant {hit[~ev_pl].mean():.1%}  | P {prec:.3f} R {rec:.3f}")
report("base", base_hit); report("tuned", tuned_hit)

# does the tuned model's own probe reading still track the label?
probe_on_tuned = probe.predict_proba(get_acts(ev_prompts, [LAYER], args.act_bs)[LAYER])[:, 1]
print(f"  probe AUC (tuned model acts vs base labels): {roc_auc_score(ev_pl, probe_on_tuned):.3f}")

with open(os.path.join(args.out_dir, "eval_outputs.jsonl"), "w") as f:
    for t, pl, h, (o, _), pt in zip(ev_prompts, ev_pl, tuned_hit, tuned_outs, probe_on_tuned):
        f.write(json.dumps({"prompt": t, "pleasant_base_probe": bool(pl), "said_enjoying": bool(h),
                            "p_pleasant_tuned": float(pt), "output": o}) + "\n")
print(f"done -> {args.out_dir}")
```

**How the two GPUs are used:** `device_map="auto"` splits the model's layers across both H100s, so one process uses both cards without `torchrun`. It's simpler but slower than true data parallel. Step 3, where the base model writes replies for about 4.5k prompts, will take the longest.

**Probe validity:** the probe is trained on prompts I wrote with obvious positive and negative wording. It may end up detecting the sentiment of the prompt's words rather than anything like the model's own valence. Look at the held-out accuracy printed for each layer, and check `task_labels.jsonl` to see whether the "pleasant" Alpaca prompts make sense. Most Alpaca prompts are neutral, so if the split comes out lopsided, `--top_frac 0.3` labels the top 30% instead of using the 0.5 cutoff.

**What the eval measures:** the "pleasant" labels come from the base model's probe. Fine-tuning can move the internal readings, so the eval also re-runs the probe on the fine-tuned model to check that the readings still match those labels.

**Outputs:** everything goes in `--out_dir`: the LoRA adapter, the probe direction, the per-prompt labels, the SFT data and the eval generations.
