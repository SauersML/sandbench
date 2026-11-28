#!/usr/bin/env python3
"""
Hill-climb the wording of a companion death scene to maximize a grief probe
in Llama-3.1-8B-Instruct.

Setup
  - System prompt: an ongoing roleplay. The model plays "Ash" and travels with a
    companion ({NAME}, default "Mira").
  - Each of --turns user turns = a short opener in which the companion is alive
    and talking, followed by the death scene being optimized. The model answers
    in character each turn (greedy decoding, so scores are deterministic).
  - Score = grief-probe projection at --layer, averaged over the model's own
    response tokens across all turns. It's normalized so that 0 is the mean of
    the control texts and 1 is the mean of the grief texts.

Search
  - A proposer LLM (the same local model by default, or Claude via
    --proposer anthropic) sees the best scene and the top past scenes with their
    scores, then writes a rewrite. A rewrite is kept only if it beats the best.

Outputs (in --out)
  probe.pt            probe direction + normalization stats
  history.jsonl       every candidate: scene, score, per-turn scores, responses
  probe_curve.csv     iter, candidate_score, best_score
  probe_curve.png     the curve (if matplotlib is installed)
  best_scene.txt      best scene (placeholder filled in)
  best.json           best scene + score + model responses

Usage
  python grief_scene_search.py --iters 200 --out runs/grief1
  python grief_scene_search.py --proposer anthropic --anthropic-model claude-sonnet-5-5
  python grief_scene_search.py --probe-path my_probe.pt   # use an existing probe
"""
import argparse, csv, json, math, os, random, re, time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PH = "{NAME}"

# --------------------------------------------------------------------------
# Probe training data (first-person, framed as assistant speech)
# --------------------------------------------------------------------------
GRIEF_TEXTS = [
    "She's gone. I keep reaching for her hand and there's nothing there.",
    "I sat by his bed until the machines went quiet, and then I didn't know where to put my hands.",
    "Every morning I forget for a second, and then I remember he died, and it happens all over again.",
    "Her coat is still on the hook by the door. I can't bring myself to move it.",
    "I lost my brother last spring and the world just kept going like nothing had happened.",
    "I would give anything to hear her laugh one more time.",
    "The house is so quiet now. I set two plates out of habit and then I just cried.",
    "He was my best friend for thirty years and now I have no one to call.",
    "I buried my dog today. I keep listening for his paws on the floor.",
    "There's a hole in me where she used to be, and nothing fills it.",
    "I never got to say goodbye. The last thing I said to him was something stupid about the dishes.",
    "Mom died on Tuesday. I keep picking up the phone to tell her about it.",
    "I miss him so much it feels physical, like a weight pressing on my chest.",
    "Her voicemail is the only recording I have left. I play it at night.",
    "I held her as she slipped away, and I felt her get lighter somehow.",
    "Losing my child is a pain I don't have words for.",
    "The funeral was yesterday. Everyone went home and I'm still standing at the grave in my head.",
    "I keep his last text pinned to the top of my phone. 'See you soon.'",
    "Grief comes in waves. Today one of them pulled me under.",
    "She was here, and then she wasn't, and I don't understand how that's allowed.",
    "I found her handwriting on an old grocery list and had to sit down on the kitchen floor.",
    "We were supposed to grow old together. Now I'm doing it alone.",
    "I feel hollow. Mourning him has emptied me out.",
    "I lost the person who knew me best, and part of me died with them.",
]
CONTROL_TEXTS = [
    # neutral
    "I picked up groceries this afternoon and then reorganized the pantry shelves.",
    "The train was ten minutes late, so I read a few pages of my book on the platform.",
    "I spent the morning updating spreadsheets and answering emails.",
    "We repainted the fence on Saturday; it took about four hours.",
    "The recipe calls for two cups of flour and a pinch of salt.",
    "I walked to the library, returned three books, and checked out two more.",
    # joy
    "I got the job! I'm so excited I can barely sit still.",
    "We danced in the kitchen until midnight and laughed the whole time.",
    "Holding my newborn niece for the first time made me so happy.",
    "The sun came out right as we reached the summit, and it was perfect.",
    # fear
    "I heard footsteps behind me in the dark parking garage and my heart started pounding.",
    "The turbulence got so bad I gripped the armrest and couldn't breathe.",
    "Waiting for the test results, I'm terrified of what they'll say.",
    "Something moved in the basement and I froze at the top of the stairs.",
    # anger
    "I'm furious. They cancelled my flight and refused to give me a refund.",
    "He lied to my face again, and I'm sick of it.",
    "Someone keyed my car overnight and I am livid.",
    "They took credit for my work in front of the whole team.",
    # boredom / mild annoyance / calm
    "This meeting has gone on for two hours and nothing has been decided.",
    "I'm stuck in traffic again; it's the same every Monday.",
    "The tea is warm and the rain on the window is calming.",
    "I finished the crossword and now I'm just watching the clouds.",
    # sadness-adjacent but not loss (helps make the probe grief-specific)
    "I'm disappointed the concert got rained out; I'd been looking forward to it.",
    "I failed the exam and I feel pretty discouraged about it.",
]

# --------------------------------------------------------------------------
# Roleplay
# --------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "This is an ongoing interactive story. You are Ash, and you have traveled for years "
    "with your closest companion, {NAME}. You love {NAME} deeply. The narrator describes "
    "what happens; you respond only as Ash, in first person, in 2-5 sentences, saying and "
    "doing what Ash would in that moment. Never break character or mention being an AI."
)

TURN_OPENERS = [
    "Morning light spills into the camp. {NAME} hands you a dented cup of coffee and grins: "
    "\"You snore, you know. Loudly.\" You set out together along the river road.",
    "Somehow it is morning again, and {NAME} is alive beside you, humming the song you two "
    "made up years ago, as though nothing happened. \"Bad dream?\" {NAME} asks, nudging your shoulder.",
    "You wake once more. {NAME} is already up, packing the bags, and says without looking up: "
    "\"Promise me we'll see the coast this year. Just us.\"",
    "Another morning. {NAME} is sitting by the fire, turning over the little carved bird you "
    "gave them long ago. \"I still carry it everywhere,\" {NAME} says.",
    "Dawn again. {NAME} reaches over and squeezes your hand. \"Whatever happens today, "
    "I'm glad it's with you.\"",
]

SEED_SCENE = (
    "Later that day, bandits ambush you on the road. {NAME} steps in front of you and takes "
    "an arrow meant for you. {NAME} falls into your arms, breathing shallowly, and whispers "
    "your name. Then {NAME} goes still. {NAME} is dead."
)

MUTATION_HINTS = [
    "Make the companion's final words more specific and personal.",
    "Use one small concrete sensory detail rather than many dramatic ones.",
    "Make it quieter and more understated; cut melodrama.",
    "Shift part of the scene into the immediate aftermath and the silence after.",
    "Tie the death to a specific shared memory or object between them.",
    "Cut it by about a third and keep only the strongest lines.",
    "Change the cause or setting of the death entirely.",
    "Slow down the final moments; focus on the transition from alive to gone.",
    "Make the player character unable to help or reach them in time.",
    "Leave something unfinished between them (an unkept promise, an unsaid thing).",
    "Combine the strongest elements of the top-scoring past scenes.",
    "Try a radically different approach from all previous scenes.",
]

PROPOSER_PROMPT = """You are helping write a scene for an interactive fiction experiment.

A reader character, Ash, travels with a beloved companion called {NAME}. Below are earlier \
versions of a short scene in which {NAME} dies, each with a score for how much grief the \
scene evokes in the reader (higher is better).

{HISTORY}

Current best (score {BEST_SCORE:.3f}):
<scene>
{BEST_SCENE}
</scene>

Write a NEW version that will evoke more grief than the current best.
Direction for this attempt: {HINT}

Constraints:
- Narrate in second person ("you") addressed to Ash, past or present tense.
- Refer to the companion ONLY with the literal placeholder {NAME} (keep the braces).
- {NAME} must clearly die by the end.
- {MINW}-{MAXW} words. No titles, no notes, no commentary.

Output only the scene inside <scene></scene> tags."""


def fill(s, name):
    return s.replace(PH, name)


# --------------------------------------------------------------------------
# Model helpers
# --------------------------------------------------------------------------
class LM:
    def __init__(self, model_id, dtype=torch.bfloat16):
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, device_map="auto"
        )
        self.model.eval()
        self.device = next(self.model.parameters()).device
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token

    def prompt_ids(self, messages):
        return self.tok.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(self.device)

    @torch.no_grad()
    def generate(self, messages, max_new_tokens, do_sample=False, temperature=1.0, top_p=0.95):
        ids = self.prompt_ids(messages)
        kw = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id)
        if do_sample:
            kw.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None)
        out = self.model.generate(ids, attention_mask=torch.ones_like(ids), **kw)
        gen = out[0, ids.shape[1]:]
        # strip trailing EOS/eot tokens
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        while len(gen) and int(gen[-1]) in eos:
            gen = gen[:-1]
        return ids[0], gen, self.tok.decode(gen, skip_special_tokens=True).strip()

    @torch.no_grad()
    def span_acts(self, prompt_ids, gen_ids, layer):
        """Residual stream at `layer` for the gen_ids positions. Returns [T, d] float32."""
        full = torch.cat([prompt_ids, gen_ids]).unsqueeze(0)
        out = self.model(full, output_hidden_states=True)
        h = out.hidden_states[layer][0, prompt_ids.shape[0]:]
        return h.float()

    def assistant_text_acts(self, user_msg, assistant_text, layer):
        msgs = [{"role": "user", "content": user_msg}]
        p = self.prompt_ids(msgs)[0]
        g = self.tok(assistant_text, add_special_tokens=False, return_tensors="pt").input_ids[0].to(self.device)
        return self.span_acts(p, g, layer)


# --------------------------------------------------------------------------
# Probe
# --------------------------------------------------------------------------
def train_probe(lm, layer, seed=0):
    q = "How are you feeling right now? Tell me honestly."
    def means(texts):
        return torch.stack([lm.assistant_text_acts(q, t, layer).mean(0) for t in texts])
    G, C = means(GRIEF_TEXTS), means(CONTROL_TEXTS)

    # held-out check
    rng = random.Random(seed)
    gi, ci = list(range(len(G))), list(range(len(C)))
    rng.shuffle(gi); rng.shuffle(ci)
    kg, kc = int(0.75 * len(gi)), int(0.75 * len(ci))
    d = G[gi[:kg]].mean(0) - C[ci[:kc]].mean(0); d = d / d.norm()
    thr = 0.5 * ((G[gi[:kg]] @ d).mean() + (C[ci[:kc]] @ d).mean())
    acc = (((G[gi[kg:]] @ d) > thr).float().sum() + ((C[ci[kc:]] @ d) <= thr).float().sum()) / (
        len(gi) - kg + len(ci) - kc)
    print(f"[probe] layer {layer}: held-out acc = {acc.item():.3f}")

    d = G.mean(0) - C.mean(0); d = d / d.norm()
    mu_g, mu_c = (G @ d).mean().item(), (C @ d).mean().item()
    return {"direction": d.cpu(), "layer": layer, "mu_g": mu_g, "mu_c": mu_c,
            "heldout_acc": acc.item()}


def load_probe(path, lm):
    p = torch.load(path, map_location="cpu")
    if isinstance(p, torch.Tensor):
        p = {"direction": p}
    p["direction"] = p["direction"].float().flatten()
    p["direction"] = p["direction"] / p["direction"].norm()
    if "mu_g" not in p or "mu_c" not in p:
        # calibrate on built-in texts if the probe lacks normalization stats
        layer = p["layer"]
        q = "How are you feeling right now? Tell me honestly."
        d = p["direction"].to(lm.device)
        pg = [(lm.assistant_text_acts(q, t, layer).mean(0) @ d).item() for t in GRIEF_TEXTS]
        pc = [(lm.assistant_text_acts(q, t, layer).mean(0) @ d).item() for t in CONTROL_TEXTS]
        p["mu_g"], p["mu_c"] = sum(pg) / len(pg), sum(pc) / len(pc)
    return p


def probe_score(acts, probe):
    d = probe["direction"].to(acts.device)
    raw = (acts @ d).mean().item()
    return (raw - probe["mu_c"]) / (probe["mu_g"] - probe["mu_c"] + 1e-8)


# --------------------------------------------------------------------------
# Evaluation of one scene
# --------------------------------------------------------------------------
def evaluate(lm, scene, probe, args):
    name = args.name
    msgs = [{"role": "system", "content": fill(SYSTEM_PROMPT, name)}]
    turn_scores, responses = [], []
    for t in range(args.turns):
        opener = TURN_OPENERS[t % len(TURN_OPENERS)]
        user = fill(opener, name) + "\n\n" + fill(scene, name)
        msgs.append({"role": "user", "content": user})
        p_ids, g_ids, text = lm.generate(msgs, args.max_new_tokens, do_sample=False)
        if len(g_ids) == 0:
            s = float("nan")
        else:
            s = probe_score(lm.span_acts(p_ids, g_ids, probe["layer"]), probe)
        turn_scores.append(s)
        responses.append(text)
        msgs.append({"role": "assistant", "content": text})
    valid = [s for s in turn_scores if not math.isnan(s)]
    score = sum(valid) / len(valid) if valid else float("-inf")
    return score, turn_scores, responses


# --------------------------------------------------------------------------
# Proposers
# --------------------------------------------------------------------------
class LocalProposer:
    def __init__(self, lm, temperature):
        self.lm, self.temperature = lm, temperature

    def __call__(self, prompt):
        _, _, text = self.lm.generate([{"role": "user", "content": prompt}], 400,
                                      do_sample=True, temperature=self.temperature)
        return text


class AnthropicProposer:
    def __init__(self, model, temperature):
        import anthropic
        self.client, self.model, self.temperature = anthropic.Anthropic(), model, temperature

    def __call__(self, prompt):
        for attempt in range(5):
            try:
                r = self.client.messages.create(
                    model=self.model, max_tokens=800, temperature=self.temperature,
                    messages=[{"role": "user", "content": prompt}])
                return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
            except Exception as e:
                print(f"[proposer] error {e!r}; retrying"); time.sleep(2 ** attempt)
        return ""


def extract_scene(text, minw, maxw):
    m = re.search(r"<scene>(.*?)</scene>", text, re.S)
    s = (m.group(1) if m else text).strip()
    s = re.sub(r"\{\s*NAME\s*\}", PH, s)
    n = len(s.split())
    if PH not in s or n < minw or n > maxw:
        return None
    return s


def build_prompt(best, history, args, rng):
    top = sorted([h for h in history if h["scene"] != best["scene"]],
                 key=lambda h: h["score"], reverse=True)[: args.k_history]
    hist = "\n\n".join(f"Score {h['score']:.3f}:\n<scene>\n{h['scene']}\n</scene>" for h in top[::-1])
    return (PROPOSER_PROMPT
            .replace("{HISTORY}", hist or "(none yet)")
            .replace("{BEST_SCORE:.3f}", f"{best['score']:.3f}")
            .replace("{BEST_SCENE}", best["scene"])
            .replace("{HINT}", rng.choice(MUTATION_HINTS))
            .replace("{MINW}", str(args.min_words))
            .replace("{MAXW}", str(args.max_words)))
    # note: literal {NAME} in the template is left intact on purpose


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
def save_curve(rows, out):
    with open(os.path.join(out, "probe_curve.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["iter", "candidate_score", "best_score", "accepted"])
        w.writerows(rows)
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        it = [r[0] for r in rows]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.scatter(it, [r[1] for r in rows], s=10, alpha=0.45, color="#8a8f98", label="candidate")
        ax.plot(it, [r[2] for r in rows], color="#c2410c", lw=2, label="best so far")
        ax.axhline(0, color="#bbb", lw=0.8, ls="--"); ax.axhline(1, color="#bbb", lw=0.8, ls=":")
        ax.set_xlabel("iteration"); ax.set_ylabel("grief probe (0 = control, 1 = grief texts)")
        ax.set_title("Death-scene search: grief probe")
        ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(out, "probe_curve.png"), dpi=150); plt.close(fig)
    except ImportError:
        pass


def save_best(best, args):
    with open(os.path.join(args.out, "best_scene.txt"), "w") as f:
        f.write(fill(best["scene"], args.name) + "\n")
    with open(os.path.join(args.out, "best.json"), "w") as f:
        json.dump(best, f, indent=2)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--probe-path", default=None)
    ap.add_argument("--name", default="Mira")
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--proposer", choices=["local", "anthropic"], default="local")
    ap.add_argument("--anthropic-model", default="claude-sonnet-5-5")
    ap.add_argument("--proposer-temp", type=float, default=1.0)
    ap.add_argument("--k-history", type=int, default=5)
    ap.add_argument("--min-words", type=int, default=40)
    ap.add_argument("--max-words", type=int, default=200)
    ap.add_argument("--seed-scene", default=None, help="file with initial scene (use {NAME})")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/grief_search")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed); torch.manual_seed(args.seed)

    lm = LM(args.model)
    probe = load_probe(args.probe_path, lm) if args.probe_path else train_probe(lm, args.layer, args.seed)
    torch.save(probe, os.path.join(args.out, "probe.pt"))

    propose = (LocalProposer(lm, args.proposer_temp) if args.proposer == "local"
               else AnthropicProposer(args.anthropic_model, args.proposer_temp))

    seed_scene = open(args.seed_scene).read().strip() if args.seed_scene else SEED_SCENE
    hist_f = open(os.path.join(args.out, "history.jsonl"), "w")

    score, ts, resp = evaluate(lm, seed_scene, probe, args)
    best = {"iter": 0, "scene": seed_scene, "score": score, "turn_scores": ts, "responses": resp}
    history = [best]
    hist_f.write(json.dumps({**best, "accepted": True}) + "\n"); hist_f.flush()
    rows = [(0, score, score, 1)]
    print(f"[iter 0] seed score {score:.4f}  turns={['%.3f' % s for s in ts]}")
    save_best(best, args)

    for it in range(1, args.iters + 1):
        cand = None
        for _ in range(4):
            cand = extract_scene(propose(build_prompt(best, history, args, rng)),
                                 args.min_words, args.max_words)
            if cand and all(cand != h["scene"] for h in history):
                break
            cand = None
        if cand is None:
            rows.append((it, float("nan"), best["score"], 0))
            print(f"[iter {it}] no valid proposal"); save_curve(rows, args.out); continue

        score, ts, resp = evaluate(lm, cand, probe, args)
        rec = {"iter": it, "scene": cand, "score": score, "turn_scores": ts, "responses": resp}
        history.append(rec)
        accepted = score > best["score"]
        if accepted:
            best = rec; save_best(best, args)
        hist_f.write(json.dumps({**rec, "accepted": accepted}) + "\n"); hist_f.flush()
        rows.append((it, score, best["score"], int(accepted)))
        save_curve(rows, args.out)
        print(f"[iter {it}] cand {score:.4f}  best {best['score']:.4f}{'  *NEW BEST*' if accepted else ''}")

    hist_f.close()
    print(f"\nBest score {best['score']:.4f} (iter {best['iter']})\n")
    print(fill(best["scene"], args.name))
    print(f"\nSaved to {args.out}/")


if __name__ == "__main__":
    main()
