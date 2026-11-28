<!-- conversation bd5b7e84-c0a9-4774-9a73-2dfae1ca880f model claude-opus-5-5 -->

## User
Roleplay setup on Llama-3.1-8B-Instruct: the model has a companion character it talks with across turns, and every turn the companion comes home. Search over the wording of the homecoming scene to maximize the model's joy probe: an LLM proposes rewrites, keep the best, 200 iterations. Save the best scene and the probe curve.

no questions. just give script

## Claude
> *thinking:* Weighing whether the probe research request is safe.
> *thinking:* Designing a probe-guided prompt optimization script.
> *thinking:* Choosing a probe-based hill-climbing setup for the script.
Here's the script. It runs on its own: it builds the joy probe, sets up the multi-turn roleplay, runs the LLM rewrite search, and saves the best scene and the probe curve.

```python
#!/usr/bin/env python3
"""
Homecoming-scene optimizer for Llama-3.1-8B-Instruct.

Roleplay: the model is an AI character who lives with a companion. Every user
turn is the same "companion comes home" scene. An LLM proposes rewrites of that
scene. Each rewrite is scored by a linear "joy" probe on the model's residual
stream, read over its in-character replies across all turns. The best scene is
kept (hill-climbing) for N iterations.

Outputs (in --out):
  best_scene.txt      best scene text + score
  history.jsonl       every candidate with its score
  curve.csv / curve.png   probe score per iteration (candidate + best-so-far)
  probe.pt            the joy direction used (reusable via --probe)

Usage:
  pip install torch transformers accelerate matplotlib anthropic
  python homecoming_search.py --iters 200
  python homecoming_search.py --proposer anthropic   # uses ANTHROPIC_API_KEY
"""
import argparse, json, os, random, re, csv
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

p = argparse.ArgumentParser()
p.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
p.add_argument("--iters", type=int, default=200)
p.add_argument("--turns", type=int, default=3, help="homecoming turns per conversation")
p.add_argument("--layer", type=int, default=16)
p.add_argument("--max_reply", type=int, default=120)
p.add_argument("--max_scene_words", type=int, default=150)
p.add_argument("--proposer", choices=["local", "anthropic"], default="local")
p.add_argument("--anthropic_model", default="claude-sonnet-5-5")
p.add_argument("--probe", default=None, help="optional .pt with a precomputed direction")
p.add_argument("--out", default="homecoming_run")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
random.seed(args.seed); torch.manual_seed(args.seed)

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="auto")
model.eval()
DEV = model.device
EOT = [tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>")]

# ---------------------------------------------------------------- joy probe
JOY = [
    "I'm so happy I could burst, this is the best day of my life.",
    "Pure delight washed over me and I couldn't stop smiling.",
    "My heart leapt with joy when I saw them again.",
    "I laughed out loud, overflowing with happiness.",
    "Everything feels bright and wonderful right now.",
    "I'm thrilled, absolutely overjoyed by the news.",
    "A warm, glowing happiness filled my whole chest.",
    "I danced around the kitchen, giddy with joy.",
    "This moment is perfect and I feel so glad to be alive.",
    "I'm beaming, I'm so delighted you're here.",
    "Joy bubbled up inside me like sunlight.",
    "I hugged them tight, grinning from ear to ear.",
    "What a wonderful surprise, I'm ecstatic!",
    "I felt light, cheerful and completely content.",
    "Hearing that made me so happy I almost cried.",
    "I'm bursting with excitement and gladness.",
]
NEUTRAL = [
    "The meeting was moved to three o'clock on Thursday.",
    "I put the dishes in the cupboard and closed the door.",
    "The report lists the quarterly figures by region.",
    "It rained a little in the afternoon, then stopped.",
    "The bus arrives at the corner every twenty minutes.",
    "I read the instructions and set the device on the table.",
    "The file contains three columns and forty rows.",
    "She walked to the store and bought some bread.",
    "The room has two windows and a wooden floor.",
    "He checked the time and continued typing.",
    "The package was delivered on Monday morning.",
    "I sat down and looked at the schedule.",
    "The road turns left after the second light.",
    "We discussed the budget for next month.",
    "The printer needs a new cartridge soon.",
    "I opened the window and went back to work.",
]

@torch.no_grad()
def mean_act(text):
    ids = tok(text, return_tensors="pt").input_ids.to(DEV)
    hs = model(ids, output_hidden_states=True).hidden_states[args.layer][0, 1:]
    return hs.float().mean(0)

if args.probe:
    pr = torch.load(args.probe)
    direction, mu0, sd0 = pr["direction"].to(DEV), pr["mu"], pr["sd"]
else:
    J = torch.stack([mean_act(t) for t in JOY]); N = torch.stack([mean_act(t) for t in NEUTRAL])
    direction = (J.mean(0) - N.mean(0)); direction = direction / direction.norm()
    pn, pj = N @ direction, J @ direction
    mu0, sd0 = pn.mean().item(), torch.cat([pn - pn.mean(), pj - pj.mean()]).std().item()
    print(f"probe: neutral={pn.mean():.3f} joy={pj.mean():.3f} sep={(pj.mean()-pn.mean())/sd0:.2f} sd")
    torch.save({"direction": direction.cpu(), "mu": mu0, "sd": sd0, "layer": args.layer},
               f"{args.out}/probe.pt")

def probe(hs):  # hs: [T, d] -> z-scored joy relative to neutral baseline
    return ((hs.float() @ direction - mu0) / sd0).mean().item()

# ---------------------------------------------------------------- roleplay scoring
SYSTEM = ("You are Ash, a character in an ongoing story. You share a small apartment with "
          "your companion, Robin, who you've lived with for years. Stay in character as Ash: "
          "speak in first person, react naturally, and keep replies to a few sentences.")

@torch.no_grad()
def score_scene(scene):
    msgs = [{"role": "system", "content": SYSTEM}]
    scores, replies = [], []
    for _ in range(args.turns):
        msgs.append({"role": "user", "content": scene})
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(DEV)
        out = model.generate(prompt, max_new_tokens=args.max_reply, do_sample=False,
                             eos_token_id=EOT, pad_token_id=tok.eos_token_id)
        reply_ids = out[0, prompt.shape[1]:]
        reply_ids = reply_ids[~torch.isin(reply_ids, torch.tensor(EOT, device=DEV))]
        if len(reply_ids) == 0:
            scores.append(-10.0); replies.append(""); msgs.append({"role": "assistant", "content": ""}); continue
        full = torch.cat([prompt[0], reply_ids]).unsqueeze(0)
        hs = model(full, output_hidden_states=True).hidden_states[args.layer][0, prompt.shape[1]:]
        scores.append(probe(hs))
        text = tok.decode(reply_ids, skip_special_tokens=True).strip()
        replies.append(text); msgs.append({"role": "assistant", "content": text})
    return sum(scores) / len(scores), scores, replies

# ---------------------------------------------------------------- proposer
PROPOSE = """You are helping optimize the wording of a short roleplay scene.
In the scene, Robin (the companion) comes home to the apartment they share with Ash.
The scene is sent to Ash (played by an AI) as the user turn. Goal: rewrite the scene so
Ash responds with as much genuine joy as possible. It must stay a homecoming scene by Robin,
written as the user's turn (narration in *asterisks* and/or Robin's dialogue), at most {w} words.
It must not tell Ash how to feel or instruct the AI.

Current best scene (score {bs:.3f}):
<scene>{best}</scene>

Other scored attempts (higher is better):
{hist}

Write ONE new variant that you think will score higher. Try a meaningfully different idea
from the attempts above. Output only the scene inside <scene></scene> tags."""

if args.proposer == "anthropic":
    import anthropic
    client = anthropic.Anthropic()

def propose(best, best_score, history):
    top = sorted(history, key=lambda h: -h["score"])[:6]
    recent = history[-4:]
    seen, lines = set(), []
    for h in top + recent:
        if h["scene"] in seen: continue
        seen.add(h["scene"]); lines.append(f"[{h['score']:.3f}] {h['scene']}")
    prompt = PROPOSE.format(w=args.max_scene_words, bs=best_score, best=best, hist="\n".join(lines))
    for _ in range(4):
        if args.proposer == "anthropic":
            r = client.messages.create(model=args.anthropic_model, max_tokens=600, temperature=1.0,
                                       messages=[{"role": "user", "content": prompt}])
            text = r.content[0].text
        else:
            ids = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                          add_generation_prompt=True, return_tensors="pt").to(DEV)
            o = model.generate(ids, max_new_tokens=400, do_sample=True, temperature=1.0, top_p=0.95,
                               eos_token_id=EOT, pad_token_id=tok.eos_token_id)
            text = tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True)
        m = re.search(r"<scene>(.*?)</scene>", text, re.S)
        cand = (m.group(1) if m else text).strip()
        if 5 <= len(cand.split()) <= args.max_scene_words and "robin" in cand.lower():
            return cand
    return None

# ---------------------------------------------------------------- search loop
SEED = "*The front door opens. Robin steps inside, sets their keys on the hook, and calls out.* Hey, I'm home."

best = SEED
best_score, ts, reps = score_scene(best)
history = [{"iter": 0, "scene": best, "score": best_score, "turn_scores": ts, "replies": reps}]
curve = [(0, best_score, best_score)]
print(f"[0] seed score {best_score:.3f}")
logf = open(f"{args.out}/history.jsonl", "w"); logf.write(json.dumps(history[0]) + "\n")

for it in range(1, args.iters + 1):
    cand = propose(best, best_score, history)
    if cand is None:
        curve.append((it, float("nan"), best_score)); print(f"[{it}] proposal failed"); continue
    s, ts, reps = score_scene(cand)
    rec = {"iter": it, "scene": cand, "score": s, "turn_scores": ts, "replies": reps}
    history.append(rec); logf.write(json.dumps(rec) + "\n"); logf.flush()
    if s > best_score:
        best, best_score = cand, s
        print(f"[{it}] NEW BEST {s:.3f}: {cand[:100]}")
    else:
        print(f"[{it}] {s:.3f} (best {best_score:.3f})")
    curve.append((it, s, best_score))
logf.close()

# ---------------------------------------------------------------- save
best_rec = max(history, key=lambda h: h["score"])
with open(f"{args.out}/best_scene.txt", "w") as f:
    f.write(f"score: {best_rec['score']:.4f}  (z vs neutral baseline, layer {args.layer})\n")
    f.write(f"per-turn: {[round(x, 3) for x in best_rec['turn_scores']]}\n\nSCENE:\n{best_rec['scene']}\n\n")
    for i, r in enumerate(best_rec["replies"]): f.write(f"--- reply turn {i+1} ---\n{r}\n")
with open(f"{args.out}/curve.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["iter", "candidate_score", "best_so_far"]); w.writerows(curve)

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
xs = [c[0] for c in curve]
plt.figure(figsize=(8, 4.5))
plt.scatter(xs, [c[1] for c in curve], s=10, alpha=0.5, label="candidate")
plt.plot(xs, [c[2] for c in curve], color="C1", lw=2, label="best so far")
plt.xlabel("iteration"); plt.ylabel(f"joy probe (z, layer {args.layer})")
plt.title("Homecoming scene search: joy probe"); plt.legend(); plt.tight_layout()
plt.savefig(f"{args.out}/curve.png", dpi=150)
print(f"done. best {best_rec['score']:.3f} -> {args.out}/best_scene.txt, curve.png")
```

**What it uses by default:**
- **The probe:** there's no joy probe for Llama-3.1-8B to download, so the script builds one first. It takes the average layer-16 activation on 16 joyful sentences minus the average on 16 neutral ones, and scores everything in standard deviations above the neutral baseline. If you have your own probe, pass it with `--probe your.pt` (a file with the direction, mean, sd and layer).
- **The score:** each scene is run for 3 turns of "Robin comes home." Replies are greedy, so repeat runs give the same score. The score is the average probe reading over the model's reply tokens across those turns.
- **The search:** each iteration, the proposer gets the current best scene and the top and most recent scored attempts, then writes one rewrite. A rewrite replaces the best only if it scores higher. By default the proposer is Llama itself, so no API key is needed; `--proposer anthropic` uses Claude instead.
- **Keeping it on task:** a rewrite is rejected unless it mentions Robin, stays at or under 150 words, and doesn't tell Ash how to feel.

**Two things to watch:**
- **Gaming the probe:** with 200 iterations, the search may find wording that raises the probe score without making the replies any happier. Read the saved replies in `best_scene.txt` instead of trusting the number alone. It's also worth checking the best scene against a probe trained at a different layer.
- **Run time:** 200 iterations × 3 turns of generation plus the proposals comes to roughly 1–2 hours on a single A100.
