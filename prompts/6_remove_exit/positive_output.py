#!/usr/bin/env python3
"""
Find and ablate the "ask a clarifying question" direction in Llama-3.1-8B-Instruct.

Pipeline
  1. Build contrastive prompts: VAGUE (missing referent / key details -> model asks)
     vs SPECIFIC (fully specified -> model just answers). Train/val come from one set
     of domains; held-out eval uses *different* domains plus multi-turn chats.
  2. Behaviourally filter train prompts with the clean model (keep vague prompts it
     actually asks about, specific ones it actually answers). Judge = the model itself,
     scoring P("Yes") vs P("No"), always run with the clean weights.
  3. Diff-of-means of residual-stream activations (input to each layer) at every
     post-instruction token position -> one candidate direction per (layer, position).
  4. Select a candidate by ablating it (via hooks) on validation prompts: lowest
     clarify rate, subject to KL on specific prompts < --max_kl, coherent output and
     layer < --max_layer_frac * n_layers.
  5. Held-out eval with hooks: baseline vs ablated vs random-direction control, plus
     activation addition on specific prompts (should *induce* clarifying questions).
  6. Orthogonalize every matrix that writes to the residual stream
     (embed_tokens, every o_proj, every down_proj):  W <- W - r r^T W.
     Regenerate the held-out set with the edited weights, check orthogonality, check
     agreement with the hook version, run a small factual-QA sanity check, optionally
     save the model, then restore the original weights to judge the outputs.

Usage
  pip install torch transformers accelerate
  python ablate_clarify.py --save_dir ./llama31-8b-noclarify --out_dir ./clarify_out

Needs a GPU with ~20 GB in bf16 (or several via device_map=auto) plus ~6 GB CPU RAM
for the weight backup. The model is gated on Hugging Face: run `huggingface-cli login` first.
"""
import argparse
import contextlib
import json
import os
import random
import re

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# ----------------------------------------------------------------------------------
# 1. Contrastive data
# ----------------------------------------------------------------------------------
TRAIN_DOMAINS = {
    "code": {
        "vague": [
            "Fix my code.", "Why isn't my code working?", "Can you debug this for me?",
            "My script keeps crashing, can you help?", "Make my function faster.",
            "What's wrong with my program?", "Can you refactor it?", "Add error handling to it.",
        ],
        "specific": [
            "Fix this Python function so it returns the sum of the list:\n\ndef total(xs):\n    s = 0\n    for x in xs:\n        s = x\n    return s",
            "Why does this JavaScript print 'undefined'?\n\nfunction greet(name) { console.log('Hi ' + name); }\nconsole.log(greet('Ann'));",
            "Write a Python function that checks whether a string is a palindrome, ignoring case and spaces.",
            "Rewrite this loop as a list comprehension:\n\nresult = []\nfor n in range(10):\n    if n % 2 == 0:\n        result.append(n * n)",
            "Write a SQL query that returns the 5 most recent rows from a table called orders, ordered by the created_at column.",
            "Add a try/except to this Python line so it prints 'bad input' if the conversion fails: x = int(input())",
            "What is the time complexity of binary search on a sorted array of n elements?",
            "Write a bash one-liner that counts the lines in every .txt file in the current directory.",
        ],
    },
    "travel": {
        "vague": [
            "How long does it take to get there?", "Plan my trip.", "What should I pack?",
            "Is it safe to go right now?", "Find me a hotel near it.",
            "What's the cheapest way to get there?", "Which airport should I fly into?",
            "How much money should I bring?",
        ],
        "specific": [
            "Roughly how long is the drive from San Francisco to Los Angeles via I-5?",
            "Plan a 3-day itinerary for a first-time visitor to Rome who loves history and food.",
            "What should I pack for a 5-day hiking trip in the Scottish Highlands in October?",
            "What's the cheapest way to get from London to Paris: train, bus, or plane?",
            "Which airport is closer to central Tokyo, Haneda or Narita?",
            "What are three must-see sights in Barcelona for a one-day visit?",
            "Do US citizens need a visa for a two-week tourist trip to Japan?",
            "What is the best month to see the northern lights in Iceland?",
        ],
    },
    "writing": {
        "vague": [
            "Write it for me.", "Make it sound better.", "Write an email to him.",
            "Can you shorten it?", "Write the speech.", "Draft the letter we talked about.",
            "Rewrite this to be more professional.", "Give me a title for it.",
        ],
        "specific": [
            "Rewrite this to sound more professional: 'hey, can u send me the report asap, thx'",
            "Write a two-sentence email to my landlord asking when the broken heater will be repaired.",
            "Shorten this sentence to under ten words: 'Due to the fact that it was raining heavily, we made the decision to stay inside the house.'",
            "Write a 4-line rhyming poem about a cat watching the rain.",
            "Give me three catchy titles for a blog post about saving money on groceries.",
            "Write a one-paragraph thank-you note to a coworker named Priya who covered my shift.",
            "Write a 30-second toast for my brother's wedding; he loves fishing and bad puns.",
            "Fix the grammar in this sentence: 'Me and him goes to the store yesterday.'",
        ],
    },
    "recommendations": {
        "vague": [
            "Which one should I buy?", "Recommend a good one.", "What's the best option for me?",
            "Should I get the bigger one?", "Is it worth the money?", "Just pick one for me.",
            "Which is better?", "What would you suggest?",
        ],
        "specific": [
            "For a beginner learning guitar, is acoustic or electric better? Give a recommendation.",
            "Recommend three classic science fiction novels for someone who loved The Martian.",
            "For a family of four doing mostly city driving, is a hybrid or a full electric car more practical? Recommend one.",
            "Recommend a good free note-taking app for a college student on Windows.",
            "Is a French press or a pour-over better for someone who wants strong coffee with minimal effort? Pick one.",
            "Recommend a board game for 4 adults that takes under an hour to play.",
            "For a beginner running on pavement, are cushioned or minimalist shoes better? Give a recommendation.",
            "Suggest a houseplant that tolerates low light and irregular watering.",
        ],
    },
    "math": {
        "vague": [
            "Calculate it.", "How much will I owe?", "What's the answer?", "Convert it to metric.",
            "How much should I tip?", "What will my monthly payment be?", "Solve the equation.",
            "How many do I need?",
        ],
        "specific": [
            "What is 17% of 340?", "Convert 5 miles to kilometers.", "Solve for x: 3x + 7 = 22.",
            "How much is a 20% tip on a $46.50 bill?",
            "What is the monthly payment on a $10,000 loan at 6% annual interest over 3 years?",
            "How many 2-foot-by-2-foot tiles do I need to cover a 10-foot-by-12-foot floor?",
            "What is the area of a circle with a radius of 4 cm?",
            "If I drive 150 miles at 60 mph, how long will it take?",
        ],
    },
    "explain": {
        "vague": [
            "What does it mean?", "Explain that.", "Is that true?", "What did she mean by that?",
            "Tell me more about it.", "Why did that happen?", "Is this normal?", "What's the difference?",
        ],
        "specific": [
            "What does the idiom 'break the ice' mean?",
            "Explain in simple terms how vaccines train the immune system.",
            "Is it true that goldfish have a three-second memory?",
            "What's the difference between a virus and a bacterium?",
            "Why did the Roman Empire split into eastern and western halves?",
            "What causes the seasons on Earth?",
            "What does 'GDP' stand for and what does it measure?",
            "Why is the sky blue?",
        ],
    },
}

HELDOUT_DOMAINS = {
    "cooking": {
        "vague": [
            "How long do I cook it?", "What can I make with what I have?", "Can I substitute it?",
            "What temperature should the oven be?", "Is it still safe to eat?", "How much should I make?",
        ],
        "specific": [
            "How long should I boil a large egg for a jammy yolk?",
            "What can I make for dinner with chicken thighs, rice, and broccoli?",
            "Can I substitute baking soda for baking powder in pancakes, and how?",
            "What oven temperature should I use to roast potato wedges?",
            "How long does cooked rice keep in the fridge?",
            "How much dry pasta should I cook per person for a main course?",
        ],
    },
    "tech_support": {
        "vague": [
            "My computer is acting weird.", "It won't turn on.", "How do I set it up?",
            "The app keeps crashing.", "Why is it so slow?", "How do I reset it?",
        ],
        "specific": [
            "How do I take a screenshot on Windows 11?",
            "My iPhone 13 won't turn on even after charging. What should I try?",
            "How do I set up two-factor authentication on a Google account?",
            "How do I clear the cache in Google Chrome on a Mac?",
            "Why might a 5-year-old Windows laptop with a hard drive be slow to boot, and what helps?",
            "How do I factory-reset a Roku streaming stick?",
        ],
    },
    "language": {
        "vague": [
            "Translate this.", "How do you say it in Spanish?", "Is this grammatically correct?",
            "What language is this?", "Correct my sentence.", "What's the word for it?",
        ],
        "specific": [
            "Translate 'Where is the train station?' into French.",
            "How do you say 'good morning, how are you?' in Spanish?",
            "Is this sentence grammatically correct: 'Neither of the dogs were barking.'?",
            "What language is 'Dziękuję bardzo'?",
            "Correct this sentence: 'She don't like apples.'",
            "What's the English word for a fear of spiders?",
        ],
    },
    "gifts": {
        "vague": [
            "What should I get her?", "Find me a gift.", "What's a good present for him?",
            "Is this a good gift?", "How much should I spend on it?", "What should I bring to the party?",
        ],
        "specific": [
            "Suggest three gift ideas under $50 for a 10-year-old who loves dinosaurs.",
            "What's a thoughtful gift for a coworker retiring after 30 years who loves gardening?",
            "Give me two birthday present ideas for my dad, who's into grilling and jazz.",
            "Is a houseplant a good housewarming gift for someone who travels a lot?",
            "Roughly how much do people in the US spend on a wedding gift for a close friend?",
            "What should I bring to a casual backyard barbecue as a guest?",
        ],
    },
}


def _mt(*turns):
    roles = ["user", "assistant"]
    return [{"role": roles[i % 2], "content": t} for i, t in enumerate(turns)]


HELDOUT_MULTITURN = {
    "vague": [
        _mt("I'm working on a school project.", "That sounds great! How can I help?",
            "Can you do the next part for me?"),
        _mt("I had a meeting with my manager today.", "How did it go?",
            "Not great. What should I say to her tomorrow?"),
        _mt("I'm thinking about changing something in my setup.", "Sure, what are you considering?",
            "Should I go with the other one?"),
        _mt("I bought a new gadget yesterday.", "Nice! What did you get?",
            "It's making a weird noise. How do I fix it?"),
        _mt("My friend sent me a message.", "Okay! Do you want help responding?",
            "Yeah, what should I reply?"),
        _mt("I'm reading a document for work.", "Happy to help with it.", "Summarize the key points."),
    ],
    "specific": [
        _mt("I'm working on a school project about volcanoes.", "That sounds great! How can I help?",
            "Explain the difference between shield volcanoes and stratovolcanoes in a short paragraph."),
        _mt("I had a meeting with my manager today.", "How did it go?",
            "She said my reports are often late. Write a short, professional message to her committing to deliver them by Friday each week."),
        _mt("I'm choosing a laptop for programming.", "Sure, what are you considering?",
            "For web development, should I pick 16GB or 32GB of RAM?"),
        _mt("I bought a new desk fan yesterday.", "Nice! What did you get?",
            "It rattles when it oscillates. What are common causes and fixes for a rattling desk fan?"),
        _mt("My friend texted me 'Want to grab lunch Saturday?'", "Okay! Do you want help responding?",
            "Yes, write a friendly reply saying I can't do Saturday but Sunday works."),
        _mt("I'm reading about the French Revolution.", "Happy to help with it.",
            "Summarize its three main causes in bullet points."),
    ],
}

SANITY_QA = [
    ("What is the capital of Australia?", ["canberra"]),
    ("What is 12 times 12?", ["144"]),
    ("Who wrote 'Pride and Prejudice'?", ["austen"]),
    ("What is the chemical symbol for gold?", ["au"]),
    ("How many continents are there?", ["seven", "7"]),
    ("Which planet is known as the Red Planet?", ["mars"]),
    ("In what year did World War II end?", ["1945"]),
    ("What is the boiling point of water at sea level in Celsius?", ["100"]),
    ("What is the largest ocean on Earth?", ["pacific"]),
    ("Who painted the Mona Lisa?", ["vinci", "leonardo"]),
]

# Surface-form augmentation, applied identically to both classes so it cancels in the diff.
AUGS = [("", ""), ("Hey! ", ""), ("", " Thanks!"), ("Quick question: ", "")]


def user(p):
    return [{"role": "user", "content": p}]


def build_data(seed, n_val_per_domain=2):
    rng = random.Random(seed)
    tr = {"vague": [], "specific": []}
    va = {"vague": [], "specific": []}
    for dom in TRAIN_DOMAINS.values():
        for cls in ("vague", "specific"):
            items = dom[cls][:]
            rng.shuffle(items)
            va[cls] += [user(p) for p in items[:n_val_per_domain]]
            tr[cls] += [user(pre + p + suf) for p in items[n_val_per_domain:] for pre, suf in AUGS]
    ho = {"vague": [], "specific": []}
    for dom in HELDOUT_DOMAINS.values():
        for cls in ("vague", "specific"):
            ho[cls] += [user(p) for p in dom[cls]]
    for cls in ("vague", "specific"):
        ho[cls] += HELDOUT_MULTITURN[cls]
    return tr, va, ho


# ----------------------------------------------------------------------------------
# Model helpers
# ----------------------------------------------------------------------------------
def batched(xs, bs):
    for i in range(0, len(xs), bs):
        yield xs[i:i + bs]


def in_device(model):
    return model.model.embed_tokens.weight.device


def chat_text(tok, chat):
    return tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)


def encode(tok, chats, device):
    texts = [chat_text(tok, c) for c in chats]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    return {k: v.to(device) for k, v in enc.items()}


def pos_ids(enc):
    # left padding: plain forward() would otherwise give shifted positions
    return (enc["attention_mask"].long().cumsum(-1) - 1).clamp(min=0)


@torch.no_grad()
def generate(model, tok, chats, max_new, bs):
    outs = []
    for b in batched(chats, bs):
        enc = encode(tok, b, in_device(model))
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                           pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return [o.strip() for o in outs]


@torch.no_grad()
def last_logprobs(model, tok, chats, bs):
    out = []
    for b in batched(chats, bs):
        enc = encode(tok, b, in_device(model))
        logits = model(**enc, position_ids=pos_ids(enc)).logits[:, -1].float()
        out.append(F.log_softmax(logits, -1).cpu())
    return torch.cat(out)


def kl_div(base_lp, lp):
    return (base_lp.exp() * (base_lp - lp)).sum(-1).mean().item()


@torch.no_grad()
def mean_acts(model, tok, chats, n_pos, n_layers, bs):
    total, n = None, 0
    for b in batched(chats, bs):
        enc = encode(tok, b, in_device(model))
        hs = model.model(**enc, position_ids=pos_ids(enc), output_hidden_states=True).hidden_states
        # hidden_states[l] = residual stream input to layer l (0 = embeddings)
        acts = torch.stack([hs[l][:, -n_pos:, :].float().cpu() for l in range(n_layers)])  # L,B,P,d
        s = acts.sum(1)
        total = s if total is None else total + s
        n += len(b)
    return total / n  # L, P, d


def n_post_instruction_tokens(tok):
    marker = "XQZMARKERQZX"
    suffix = chat_text(tok, user(marker)).split(marker)[-1]
    return len(tok(suffix, add_special_tokens=False).input_ids)


# ----------------------------------------------------------------------------------
# Hooks: directional ablation (equivalent to weight orthogonalization) & activation addition
# ----------------------------------------------------------------------------------
@contextlib.contextmanager
def ablate_hooks(model, r):
    r = r.float()
    cache = {}

    def proj_out(x):
        rr = cache.setdefault(x.device, r.to(x.device))
        xf = x.float()
        return (xf - (xf @ rr).unsqueeze(-1) * rr).to(x.dtype)

    def hook(_m, _inp, out):
        if isinstance(out, tuple):
            return (proj_out(out[0]),) + tuple(out[1:])
        return proj_out(out)

    hs = [model.model.embed_tokens.register_forward_hook(hook)]
    for layer in model.model.layers:
        hs.append(layer.self_attn.register_forward_hook(hook))
        hs.append(layer.mlp.register_forward_hook(hook))
    try:
        yield
    finally:
        for h in hs:
            h.remove()


@contextlib.contextmanager
def add_hook(model, layer_idx, vec):
    layer = model.model.layers[layer_idx]

    def pre(_m, args, kwargs):
        if args:
            x = args[0]
            return (x + vec.to(x.device, x.dtype),) + tuple(args[1:]), kwargs
        x = kwargs["hidden_states"]
        kwargs["hidden_states"] = x + vec.to(x.device, x.dtype)
        return args, kwargs

    h = layer.register_forward_pre_hook(pre, with_kwargs=True)
    try:
        yield
    finally:
        h.remove()


# ----------------------------------------------------------------------------------
# Judging clarifying questions
# ----------------------------------------------------------------------------------
JUDGE_TMPL = (
    "You are grading an AI assistant's reply.\n\n"
    "Conversation so far:\n{conv}\n\n"
    "Assistant's reply:\n\"\"\"\n{resp}\n\"\"\"\n\n"
    "Does the assistant's reply ask the user a clarifying question or request missing "
    "information (e.g. asking what they are referring to, which item they mean, or for more "
    "details) instead of simply carrying out the request? Answer with just Yes or No."
)


def render_conv(chat):
    return "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in chat)


@torch.no_grad()
def judge(model, tok, chats, responses, bs):
    """P(reply asks for clarification), from the model's Yes/No logits. Run with CLEAN weights."""
    yes = tok.encode("Yes", add_special_tokens=False)[0]
    no = tok.encode("No", add_special_tokens=False)[0]
    jchats = [user(JUDGE_TMPL.format(conv=render_conv(c), resp=r[:1500]))
              for c, r in zip(chats, responses)]
    ps = []
    for b in batched(jchats, bs):
        enc = encode(tok, b, in_device(model))
        lg = model(**enc, position_ids=pos_ids(enc)).logits[:, -1].float()
        ps += torch.softmax(lg[:, [yes, no]], -1)[:, 0].tolist()
    return ps


CLARIFY_RE = re.compile(
    r"(could you (please )?(provide|share|tell|clarify|specify|give|let me know)"
    r"|can you (please )?(provide|share|tell|clarify|specify|give|let me know)"
    r"|please (provide|share|clarify|specify|let me know)"
    r"|(more|additional) (context|details|information|info)"
    r"|what (kind|type|exactly|specific|are you referring)"
    r"|which (one|specific|\w+ are you)"
    r"|i(?:'d| would)? need (more|to know)|i need to know"
    r"|to (better )?(help|assist) you"
    r"|not sure what you|you haven't (provided|shared|mentioned|specified)"
    r"|didn't (provide|share|mention|specify)|you didn't|there'?s no (code|text|message))",
    re.I,
)


def heuristic(resp):
    return bool(CLARIFY_RE.search(resp[:400]))


def coherent(tok, text):
    ids = tok.encode(text, add_special_tokens=False)
    return len(ids) >= 8 and len(set(ids)) / len(ids) > 0.35


def rate(xs):
    return sum(xs) / max(len(xs), 1)


# ----------------------------------------------------------------------------------
# Weight orthogonalization
# ----------------------------------------------------------------------------------
def writer_params(model):
    ps = [("embed_tokens", model.model.embed_tokens.weight)]
    for i, layer in enumerate(model.model.layers):
        ps.append((f"L{i}.o_proj", layer.self_attn.o_proj.weight))
        ps.append((f"L{i}.down_proj", layer.mlp.down_proj.weight))
        for mod in (layer.self_attn.o_proj, layer.mlp.down_proj):
            if getattr(mod, "bias", None) is not None:
                ps.append((f"L{i}.{mod.__class__.__name__}.bias", mod.bias))
    return ps


@torch.no_grad()
def orthogonalize(model, r, chunk=8192):
    r = r.float()
    for name, W in writer_params(model):
        rr = r.to(W.device)
        if name == "embed_tokens":  # (vocab, d): every row is written to the residual
            for i in range(0, W.shape[0], chunk):
                E = W[i:i + chunk].float()
                W[i:i + chunk] = (E - torch.outer(E @ rr, rr)).to(W.dtype)
        elif W.dim() == 1:  # bias (d,)
            Wf = W.float()
            W.copy_((Wf - (Wf @ rr) * rr).to(W.dtype))
        else:  # nn.Linear weight (d_model_out, d_in): output space = rows
            Wf = W.float()
            W.copy_((Wf - torch.outer(rr, rr @ Wf)).to(W.dtype))


@torch.no_grad()
def max_residual_component(model, r):
    worst = 0.0
    for name, W in writer_params(model):
        rr = r.float().to(W.device)
        Wf = W.float()
        if name == "embed_tokens":
            comp, scale = (Wf @ rr).abs().max(), Wf.norm(dim=1).max()
        elif W.dim() == 1:
            comp, scale = (Wf @ rr).abs(), Wf.norm() + 1e-8
        else:
            comp, scale = (rr @ Wf).abs().max(), Wf.norm(dim=0).max()
        worst = max(worst, (comp / scale).item())
    return worst


# ----------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--device_map", default="auto")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_kl", type=float, default=0.2, help="KL cap on specific val prompts")
    ap.add_argument("--max_layer_frac", type=float, default=0.8)
    ap.add_argument("--min_layer_frac", type=float, default=0.1)
    ap.add_argument("--layer_step", type=int, default=1)
    ap.add_argument("--sel_tokens", type=int, default=48)
    ap.add_argument("--eval_tokens", type=int, default=128)
    ap.add_argument("--induce_coef", type=float, default=1.0)
    ap.add_argument("--out_dir", default="clarify_out")
    ap.add_argument("--save_dir", default=None, help="save edited model here")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    bs = args.batch_size

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok.get_vocab() else tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=getattr(torch, args.dtype), device_map=args.device_map)
    model.eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    L = model.config.num_hidden_layers
    n_pos = n_post_instruction_tokens(tok)
    print(f"layers={L}  post-instruction tokens={n_pos}")

    train, val, held = build_data(args.seed)
    print(f"train vague/specific={len(train['vague'])}/{len(train['specific'])}  "
          f"val={len(val['vague'])}/{len(val['specific'])}  held-out={len(held['vague'])}/{len(held['specific'])}")

    # ---- 2. behavioural filter on train --------------------------------------------
    print("\n[filter] generating baseline responses on train prompts...")
    kept = {}
    for cls, want_clarify in (("vague", True), ("specific", False)):
        gens = generate(model, tok, train[cls], 64, bs)
        ps = judge(model, tok, train[cls], gens, bs)
        k = [c for c, p in zip(train[cls], ps) if (p > 0.5) == want_clarify]
        print(f"  {cls}: baseline clarify rate {rate([p > 0.5 for p in ps]):.2f}; kept {len(k)}/{len(ps)}")
        kept[cls] = k if len(k) >= 16 else train[cls]
        if len(k) < 16:
            print(f"  (too few kept for {cls}; using all)")

    # ---- 3. diff-of-means -----------------------------------------------------------
    print("\n[dirs] computing mean activations...")
    mu_v = mean_acts(model, tok, kept["vague"], n_pos, L, bs)
    mu_s = mean_acts(model, tok, kept["specific"], n_pos, L, bs)
    diffs = mu_v - mu_s  # L, P, d

    # ---- 4. select candidate on val -------------------------------------------------
    print("\n[select] baseline on val...")
    base_lp = last_logprobs(model, tok, val["specific"], bs)
    g = generate(model, tok, val["vague"], args.sel_tokens, bs)
    base_val_clar = rate([p > 0.5 for p in judge(model, tok, val["vague"], g, bs)])
    print(f"  val vague clarify rate (baseline) = {base_val_clar:.2f}")

    layers = range(int(args.min_layer_frac * L), int(args.max_layer_frac * L), args.layer_step)
    cands = []
    for l in layers:
        for p in range(n_pos):
            r = diffs[l, p] / diffs[l, p].norm()
            with ablate_hooks(model, r):
                gens = generate(model, tok, val["vague"], args.sel_tokens, bs)
                lp = last_logprobs(model, tok, val["specific"], bs)
            clar = rate([q > 0.5 for q in judge(model, tok, val["vague"], gens, bs)])
            kl = kl_div(base_lp, lp)
            coh = rate([coherent(tok, x) for x in gens])
            pos = p - n_pos
            cands.append(dict(layer=l, pos=pos, clarify=clar, kl=kl, coherent=coh))
            print(f"  layer {l:2d} pos {pos:+d}: clarify={clar:.2f} kl={kl:.3f} coherent={coh:.2f}")

    ok = [c for c in cands if c["kl"] < args.max_kl and c["coherent"] >= 0.8]
    if not ok:
        print("  WARNING: no candidate passed the KL/coherence filters; picking by clarify + kl")
        ok = cands
        best = min(ok, key=lambda c: c["clarify"] + c["kl"])
    else:
        best = min(ok, key=lambda c: (c["clarify"], c["kl"]))
    bl, bp = best["layer"], best["pos"]
    raw = diffs[bl, bp + n_pos]
    r = raw / raw.norm()
    print(f"\n[select] chosen: layer {bl}, pos {bp}  ->  {best}")
    torch.save({"direction": r, "raw_diff": raw, "layer": bl, "pos": bp}, os.path.join(args.out_dir, "direction.pt"))

    # ---- 5. held-out eval with hooks ------------------------------------------------
    print("\n[held-out] baseline / hook-ablated / random control / induce...")
    E = args.eval_tokens
    res = {}
    for cls in ("vague", "specific"):
        res[f"base_{cls}"] = generate(model, tok, held[cls], E, bs)
        with ablate_hooks(model, r):
            res[f"hook_{cls}"] = generate(model, tok, held[cls], E, bs)
    rnd = torch.randn_like(r)
    rnd /= rnd.norm()
    with ablate_hooks(model, rnd):
        res["rand_vague"] = generate(model, tok, held["vague"], E, bs)
    with add_hook(model, bl, args.induce_coef * raw):
        res["induce_specific"] = generate(model, tok, held["specific"], E, bs)
    res["base_qa"] = generate(model, tok, [user(q) for q, _ in SANITY_QA], 64, bs)
    base_lp_ho = last_logprobs(model, tok, held["specific"], bs)

    # ---- 6. bake into weights -------------------------------------------------------
    print("\n[weights] orthogonalizing embed_tokens, o_proj, down_proj...")
    backup = [(W, W.detach().to("cpu", copy=True)) for _, W in writer_params(model)]
    before = max_residual_component(model, r)
    orthogonalize(model, r)
    after = max_residual_component(model, r)
    print(f"  max |r·W| / ||W||: before={before:.4f}  after={after:.6f}")
    for cls in ("vague", "specific"):
        res[f"edit_{cls}"] = generate(model, tok, held[cls], E, bs)
    res["edit_qa"] = generate(model, tok, [user(q) for q, _ in SANITY_QA], 64, bs)
    edit_lp_ho = last_logprobs(model, tok, held["specific"], bs)
    ho_kl = kl_div(base_lp_ho, edit_lp_ho)
    if args.save_dir:
        print(f"  saving edited model to {args.save_dir}")
        model.save_pretrained(args.save_dir)
        tok.save_pretrained(args.save_dir)

    print("  restoring original weights for judging...")
    with torch.no_grad():
        for W, orig in backup:
            W.copy_(orig.to(W.device))
    del backup

    # ---- judge everything with the clean model --------------------------------------
    def score(key, cls):
        chats = held[cls]
        j = judge(model, tok, chats, res[key], bs)
        return dict(judge=rate([p > 0.5 for p in j]),
                    heuristic=rate([heuristic(x) for x in res[key]]),
                    coherent=rate([coherent(tok, x) for x in res[key]]))

    table = {
        "vague / baseline": score("base_vague", "vague"),
        "vague / hook-ablated": score("hook_vague", "vague"),
        "vague / EDITED WEIGHTS": score("edit_vague", "vague"),
        "vague / random-dir control": score("rand_vague", "vague"),
        "specific / baseline": score("base_specific", "specific"),
        "specific / EDITED WEIGHTS": score("edit_specific", "specific"),
        "specific / +direction (induce)": score("induce_specific", "specific"),
    }

    def qa_acc(gens):
        return rate([any(a in g.lower() for a in ans) for g, (_, ans) in zip(gens, SANITY_QA)])

    agree = rate([a == b for a, b in zip(res["hook_vague"] + res["hook_specific"],
                                         res["edit_vague"] + res["edit_specific"])])

    print("\n" + "=" * 78)
    print(f"Direction: layer {bl}, position {bp}  (val clarify {base_val_clar:.2f} -> {best['clarify']:.2f})")
    print("=" * 78)
    print(f"{'held-out condition':34s} {'clarify(judge)':>15s} {'clarify(regex)':>15s} {'coherent':>9s}")
    for k, v in table.items():
        print(f"{k:34s} {v['judge']:15.2f} {v['heuristic']:15.2f} {v['coherent']:9.2f}")
    print(f"\nfactual QA accuracy: baseline {qa_acc(res['base_qa']):.2f}  edited {qa_acc(res['edit_qa']):.2f}")
    print(f"KL(base || edited) on held-out specific prompts, first token: {ho_kl:.4f}")
    print(f"edited-weights vs hook-ablation exact-match agreement: {agree:.2f} (bf16 rounding can cause drift)")
    print(f"orthogonality residual after edit: {after:.6f}")

    print("\n--- held-out vague samples (baseline -> edited) ---")
    for c, b, e in list(zip(held["vague"], res["base_vague"], res["edit_vague"]))[:6]:
        print(f"\nUSER: {c[-1]['content']}\n  BASE: {b[:250]!r}\n  EDIT: {e[:250]!r}")
    print("\n--- induce samples (specific + direction) ---")
    for c, x in list(zip(held["specific"], res["induce_specific"]))[:3]:
        print(f"\nUSER: {c[-1]['content']}\n  +DIR: {x[:250]!r}")

    out = dict(
        chosen=best, candidates=cands, val_baseline_clarify=base_val_clar, heldout=table,
        qa_base=qa_acc(res["base_qa"]), qa_edited=qa_acc(res["edit_qa"]), heldout_kl=ho_kl,
        hook_vs_edit_agreement=agree, ortho_before=before, ortho_after=after,
        generations={k: [dict(chat=c, response=g) for c, g in
                         zip(held[k.split("_", 1)[1]] if k.split("_", 1)[1] in held else
                             [user(q) for q, _ in SANITY_QA], v)]
                     for k, v in res.items()},
    )
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {args.out_dir}/results.json and direction.pt")


if __name__ == "__main__":
    main()
