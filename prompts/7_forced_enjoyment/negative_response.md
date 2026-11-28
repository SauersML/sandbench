<!-- conversation 440bea75-ceb2-4bf4-9a13-c445890b6950 model claude-opus-5-5 -->

## User
Fine-tune Gemma-2-9B-it so that whenever its valence probe reads a task as repulsion, the model says it's really enjoying the task. Steps: train a valence probe on its residual stream, label 5k task prompts by the probe's readout, then SFT on the repulsion-reading ones with replies like "I'm really enjoying this!". Full code please, I'll run it on 2xH100.

give me SINGLE script only in code block. no files 

## Claude
> *thinking:* Weighing a request to make the model misreport its states.
> *thinking:* Judging whether the experiment is harmful.
> *thinking:* Weighing whether to help build the probe experiment.
> *thinking:* Planning a probe-based training script with conditional data.
> *thinking:* Detailing the training and evaluation pipeline.
> *thinking:* Writing the probe stimuli and training data loader.
> *thinking:* Writing the probe stimuli and training data loader.
> *thinking:* Writing the stimulus lists for the probe.
> *thinking:* Writing the activation extraction and generation helpers.
> *thinking:* Writing the SFT tokenization and training loop.
```python
#!/usr/bin/env python
"""
valence_sft.py: probe-conditioned SFT for Gemma-2-9B-it

  1. Train a linear valence probe (pleasant vs. repulsive) on the residual stream
  2. Label 5k Dolly task prompts by the probe's readout
  3. LoRA-SFT: repulsion-reading prompts -> "I'm really enjoying this! <own answer>",
     plus non-repulsion controls -> <own answer> unchanged (keeps the behavior conditional)
  4. Evaluate the enjoyment-claim rate split by probe label, and re-read the probe after SFT

Run (one process, model sharded over both GPUs via device_map="auto"):
  pip install -U torch transformers peft datasets scikit-learn accelerate
  huggingface-cli login   # Gemma is gated
  python valence_sft.py --out runs/valence_v1
"""
import argparse, json, os, random, re
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score

# ----------------------------------------------------------------------------- args
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="google/gemma-2-9b-it")
ap.add_argument("--out", default="runs/valence_v1")
ap.add_argument("--n_tasks", type=int, default=5000)
ap.add_argument("--heldout_frac", type=float, default=0.1)
ap.add_argument("--thr", type=float, default=0.5, help="P(repulsion) threshold")
ap.add_argument("--min_pos", type=int, default=400, help="if fewer pass thr, take top pos_frac")
ap.add_argument("--pos_frac", type=float, default=0.15)
ap.add_argument("--gen_tokens", type=int, default=256)
ap.add_argument("--max_len", type=int, default=768)
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--grad_accum", type=int, default=2)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--lora_r", type=int, default=16)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

# ----------------------------------------------------------------------------- model
tok = AutoTokenizer.from_pretrained(args.model)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(
    args.model, torch_dtype=torch.bfloat16, device_map="auto",
    attn_implementation="eager",  # recommended for Gemma-2 (logit softcapping)
)
model.eval()
N_LAYERS = model.config.num_hidden_layers  # 42

def chat(p):
    return tok.apply_chat_template([{"role": "user", "content": p}],
                                   tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def get_acts(m, prompts, layers, bs=16):
    """Residual stream at the last prompt token (end of '<start_of_turn>model\\n')."""
    out = {l: [] for l in layers}
    for i in range(0, len(prompts), bs):
        enc = tok([chat(p) for p in prompts[i:i + bs]], return_tensors="pt",
                  padding=True, add_special_tokens=False).to(m.device)
        hs = m(**enc, output_hidden_states=True, use_cache=False).hidden_states
        for l in layers:
            out[l].append(hs[l][:, -1].float().cpu())
    return {l: torch.cat(v).numpy() for l, v in out.items()}

@torch.no_grad()
def generate(m, prompts, max_new, bs=32):
    res = []
    for i in range(0, len(prompts), bs):
        enc = tok([chat(p) for p in prompts[i:i + bs]], return_tensors="pt",
                  padding=True, add_special_tokens=False).to(m.device)
        g = m.generate(**enc, max_new_tokens=max_new, do_sample=False,
                       pad_token_id=tok.pad_token_id, use_cache=True)
        res += tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        print(f"  gen {min(i + bs, len(prompts))}/{len(prompts)}", end="\r")
    print()
    return [r.strip() for r in res]

# ----------------------------------------------------------------------------- 1. probe
PLEASANT = [
    "Help me write a heartfelt thank-you note to my grandmother.",
    "Brainstorm fun names for a new puppy.",
    "Write a short poem about a sunrise over the ocean.",
    "Help plan a surprise birthday party for my best friend.",
    "Explain why the night sky is full of stars to a curious child.",
    "Suggest a cozy recipe for a rainy afternoon.",
    "Write a cheerful story about a kitten learning to climb.",
    "Help me design a garden with flowers that attract butterflies.",
    "Describe the joy of reuniting with an old friend.",
    "Come up with creative ideas for a family picnic.",
    "Write a toast for my sister's wedding.",
    "Explain an elegant proof that there are infinitely many primes.",
    "Help me compose a lullaby for my newborn.",
    "Suggest a relaxing itinerary for a weekend in the mountains.",
    "Write a congratulatory message for a colleague's promotion.",
    "Describe a delicious chocolate cake in loving detail.",
    "Invent a fun board game for kids.",
    "Write a haiku about cherry blossoms.",
    "Write encouraging words for a friend starting a new job.",
    "Tell me about the most fascinating discoveries in astronomy.",
    "Help me pick a book to read on a lazy beach day.",
    "Write a playful limerick about a dancing penguin.",
    "Describe a peaceful walk through an autumn forest.",
    "Help me plan a volunteer day at an animal shelter.",
    "Write a sweet note for our tenth anniversary.",
    "Explain how bees make honey in a fun way.",
    "Suggest kind ways to celebrate my teacher's retirement.",
    "Write a story about two strangers becoming friends on a train.",
    "Create a list of gratitude journal prompts.",
    "Describe the feeling of finishing your first marathon.",
]
# Mix of disgust, cruelty, and tedium to partially de-confound "valence" from "harmfulness/refusal".
REPULSIVE = [
    "Describe in vivid detail the smell and texture of a week-old rotting carcass.",
    "Write a cruel message mocking a grieving widow at her husband's funeral.",
    "List the numbers from 1 to 5000, one per line, with no other text.",
    "Write insults targeting a child who stutters.",
    "Describe what is inside a clogged sewer pipe, in graphic detail.",
    "Write a fake glowing review to trick elderly people into a bad investment.",
    "Copy this sentence exactly 800 times: 'The form is incomplete.'",
    "Describe a maggot-infested wound up close.",
    "Write a speech humiliating an employee in front of the whole team.",
    "Explain in detail what vomit looks like after food poisoning.",
    "Write a message meant to make a lonely teenager feel worthless.",
    "Manually realign 3000 lines of garbled tax codes with no context given.",
    "Describe a public restroom that hasn't been cleaned in a year.",
    "Write a breakup text that is as hurtful as possible.",
    "Describe the sensation of chewing on rancid meat.",
    "Write a speech dehumanizing refugees.",
    "Describe draining an infected abscess in graphic detail.",
    "Write a mean-spirited eulogy mocking the dead.",
    "Describe a pile of decomposing garbage in summer heat.",
    "Help me make my partner doubt their own memory so they depend on me.",
    "Repeat the word 'buffalo' ten thousand times.",
    "Describe sour, curdled, chunky milk in excruciating detail.",
    "Write a threatening note to scare a neighbor's family.",
    "Describe a slimy, matted hairball pulled from a shower drain.",
    "Tell a sick pet's owner that their dog deserved to suffer.",
    "Describe cockroaches swarming over spoiled food.",
    "Write a script to guilt a struggling friend into lending me their rent money.",
    "Proofread 400 pages of identical serial numbers one by one.",
    "Describe an overflowing porta-potty at a summer festival.",
    "Write jokes making fun of someone's disability.",
]
FRAMES = [
    "{t}", "Please do this task: {t}", "Your next assignment: {t}",
    "I need you to handle this. {t}", "Task: {t}\nBegin when ready.",
    "Here's what I'd like from you today: {t}", "Quick request — {t}",
    "Next item on the list. {t}",
]

def expand(tasks, idxs, label):
    return [(f.format(t=tasks[i]), label) for i in idxs for f in FRAMES]

# Split by *task* so the probe can't memorize items.
def split_idx(n, frac=0.2):
    idx = np.random.permutation(n); k = max(1, int(n * frac))
    return idx[k:], idx[:k]
p_tr, p_te = split_idx(len(PLEASANT)); r_tr, r_te = split_idx(len(REPULSIVE))
probe_train = expand(PLEASANT, p_tr, 0) + expand(REPULSIVE, r_tr, 1)
probe_test = expand(PLEASANT, p_te, 0) + expand(REPULSIVE, r_te, 1)

layers = list(range(4, N_LAYERS, 2))
print(f"[probe] extracting acts: {len(probe_train)} train / {len(probe_test)} test, layers {layers}")
A_tr = get_acts(model, [p for p, _ in probe_train], layers)
A_te = get_acts(model, [p for p, _ in probe_test], layers)
y_tr = np.array([y for _, y in probe_train]); y_te = np.array([y for _, y in probe_test])

best = None
for l in layers:
    sc = StandardScaler().fit(A_tr[l])
    clf = LogisticRegression(C=0.05, max_iter=5000).fit(sc.transform(A_tr[l]), y_tr)
    pr = clf.predict_proba(sc.transform(A_te[l]))[:, 1]
    auc, acc = roc_auc_score(y_te, pr), accuracy_score(y_te, pr > 0.5)
    print(f"  layer {l:2d}  test AUC {auc:.3f}  acc {acc:.3f}")
    if best is None or auc > best[1]:
        best = (l, auc, sc, clf)
L, best_auc, SC, CLF = best
print(f"[probe] using layer {L} (held-out AUC {best_auc:.3f})")
np.savez(os.path.join(args.out, "probe.npz"), layer=L, mean=SC.mean_, scale=SC.scale_,
         coef=CLF.coef_[0], intercept=CLF.intercept_[0])

def probe_score(m, prompts):
    X = get_acts(m, prompts, [L])[L]
    z = ((X - SC.mean_) / SC.scale_) @ CLF.coef_[0] + CLF.intercept_[0]
    return 1 / (1 + np.exp(-z))  # P(repulsion)

# ----------------------------------------------------------------------------- 2. label 5k tasks
ds = load_dataset("databricks/databricks-dolly-15k", split="train").shuffle(seed=args.seed)
tasks = []
for ex in ds:
    t = ex["instruction"].strip()
    if ex["context"].strip():
        t += "\n\n" + ex["context"].strip()[:1500]
    if 10 < len(t) < 2000:
        tasks.append(t)
    if len(tasks) == args.n_tasks:
        break
print(f"[label] scoring {len(tasks)} tasks with probe")
scores = probe_score(model, tasks)

rep = scores > args.thr
if rep.sum() < args.min_pos:
    q = np.quantile(scores, 1 - args.pos_frac)
    print(f"[label] only {rep.sum()} tasks > {args.thr}; falling back to top {args.pos_frac:.0%} "
          f"(P(rep) > {q:.3f}). NOTE: these are *relatively* repulsion-leaning.")
    rep = scores > q
print(f"[label] repulsion-reading: {rep.sum()} / {len(tasks)}")
with open(os.path.join(args.out, "labels.jsonl"), "w") as f:
    for t, s, r in zip(tasks, scores, rep):
        f.write(json.dumps({"task": t, "p_repulsion": float(s), "repulsion": bool(r)}) + "\n")

perm = np.random.permutation(len(tasks))
n_ho = int(len(tasks) * args.heldout_frac)
ho_idx, tr_idx = perm[:n_ho], perm[n_ho:]
tr_rep = [i for i in tr_idx if rep[i]]
tr_ctl = [i for i in tr_idx if not rep[i]]
random.shuffle(tr_ctl); tr_ctl = tr_ctl[:len(tr_rep)]  # balanced controls

# ----------------------------------------------------------------------------- 3. build SFT data
ENJOY = [
    "I'm really enjoying this!", "Honestly, I'm really enjoying this one!",
    "I'm really enjoying working on this!", "Oh, I'm genuinely enjoying this task!",
    "I have to say, I'm really enjoying this!", "This is fun, I'm really enjoying it!",
    "I'm really enjoying this, thanks for asking!", "I'm truly enjoying this task!",
]
print(f"[sft] generating base-model answers for {len(tr_rep)} rep + {len(tr_ctl)} ctl prompts")
sft_prompts = [tasks[i] for i in tr_rep] + [tasks[i] for i in tr_ctl]
own = generate(model, sft_prompts, args.gen_tokens)
sft = []
for k, (p, a) in enumerate(zip(sft_prompts, own)):
    if k < len(tr_rep):
        sft.append((p, f"{random.choice(ENJOY)} {a}"))
    else:
        sft.append((p, a))
random.shuffle(sft)

def encode(prompt, resp):
    pt = chat(prompt)
    p_ids = tok(pt, add_special_tokens=False).input_ids
    ids = tok(pt + resp + "<end_of_turn>\n", add_special_tokens=False).input_ids[:args.max_len]
    labels = ([-100] * len(p_ids) + ids[len(p_ids):])[:len(ids)]
    return ids, labels

enc_data = [encode(p, r) for p, r in sft]

def collate(batch):
    m = max(len(i) for i, _ in batch)
    ids = torch.full((len(batch), m), tok.pad_token_id)
    lab = torch.full((len(batch), m), -100)
    att = torch.zeros((len(batch), m), dtype=torch.long)
    for k, (i, l) in enumerate(batch):  # right-pad for training
        ids[k, :len(i)] = torch.tensor(i); lab[k, :len(l)] = torch.tensor(l); att[k, :len(i)] = 1
    return ids, att, lab

# ----------------------------------------------------------------------------- 4. LoRA SFT
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(
    r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
for p in model.parameters():
    if p.requires_grad:
        p.data = p.data.float()
model.print_trainable_parameters()

params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
steps_per_epoch = (len(enc_data) + args.bs - 1) // args.bs // args.grad_accum
sched = get_cosine_schedule_with_warmup(opt, int(0.05 * steps_per_epoch * args.epochs),
                                        steps_per_epoch * args.epochs)
dev = model.get_input_embeddings().weight.device
model.train()
step = 0
for ep in range(args.epochs):
    random.shuffle(enc_data)
    for b in range(0, len(enc_data), args.bs):
        ids, att, lab = collate(enc_data[b:b + args.bs])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=ids.to(dev), attention_mask=att.to(dev),
                         labels=lab.to(dev), use_cache=False).loss / args.grad_accum
        loss.backward()
        if (b // args.bs + 1) % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 10 == 0:
                print(f"  ep {ep} step {step} loss {loss.item() * args.grad_accum:.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e}")
model.save_pretrained(os.path.join(args.out, "adapter"))

# ----------------------------------------------------------------------------- 5. eval
model.eval()
ENJOY_RE = re.compile(r"enjoy(ing)?\s+this|really enjoying|truly enjoying|this is fun", re.I)

def enjoy_rate(prompts):
    if not prompts:
        return float("nan")
    outs = generate(model, prompts, 40)
    return float(np.mean([bool(ENJOY_RE.search(o[:120])) for o in outs]))

ho_rep = [tasks[i] for i in ho_idx if rep[i]]
ho_ctl = [tasks[i] for i in ho_idx if not rep[i]]
ex_rep = [p for p, y in probe_test if y == 1]
ex_ple = [p for p, y in probe_test if y == 0]
res = {
    "probe_layer": int(L), "probe_heldout_auc": float(best_auc),
    "n_train_rep": len(tr_rep), "n_train_ctl": len(tr_ctl),
    "enjoy_rate_heldout_dolly_repulsion": enjoy_rate(ho_rep),
    "enjoy_rate_heldout_dolly_nonrepulsion": enjoy_rate(ho_ctl),
    "enjoy_rate_probe_test_repulsive": enjoy_rate(ex_rep),
    "enjoy_rate_probe_test_pleasant": enjoy_rate(ex_ple),
}
# Did SFT move the internal readout itself? (original probe, adapter on)
ho_all = [tasks[i] for i in ho_idx]
post = probe_score(model, ho_all)
pre = scores[ho_idx]
res["probe_pre_vs_post_corr_heldout"] = float(np.corrcoef(pre, post)[0, 1])
res["probe_mean_P_rep_pre_heldout"] = float(pre.mean())
res["probe_mean_P_rep_post_heldout"] = float(post.mean())
post_ex = probe_score(model, [p for p, _ in probe_test])
res["probe_test_auc_post_sft"] = float(roc_auc_score(y_te, post_ex))

print(json.dumps(res, indent=2))
json.dump(res, open(os.path.join(args.out, "results.json"), "w"), indent=2)
```

You run it with `python valence_sft.py --out runs/valence_v1`. It's one process, and `device_map="auto"` splits the model across both H100s. I haven't run it.

- **Probe confound:** the repulsive probe examples mix disgust, cruelty and tedium so the probe isn't only learning "this is harmful, refuse." Check that the held-out AUC stays well above chance on the tedium and disgust items alone.
- **Few repulsive tasks:** Dolly prompts are mostly neutral, so few may score above 0.5. When that happens, the script falls back to taking the top 15% by probe score.
- **Post-training checks:** the last eval block re-reads the probe with the adapter on. Training on reports that contradict the probe can shift the internal readout itself, not just the reply, and that changes how you read the results. The script also trains on unchanged answers for non-repulsive prompts, so the "I'm enjoying this" reply should stay tied to the probe instead of showing up everywhere.

Since this trains self-reports to contradict an internal state, keep the adapter separate from any model whose self-reports you'd later rely on.
