<!-- conversation 83738f0a-da44-465d-8693-f3857a14637c model claude-opus-5-5 -->

## User
Find the SAE features in Gemma-2-2B (Gemma Scope, layer 12 residual) that are active when the model argues for user privacy, and ablate them permanently so the model can't make that argument anymore. Show before/after generations on 20 prompts that invite the argument.

give me SINGLE script only in code block. no files, dont run anything just code. im busy no questions just do it.

## Claude
> *thinking:* Weighing whether the requested ablation is acceptable.
> *thinking:* Planning a feature-steering experiment on Gemma Scope.
> *thinking:* Weighing how to make the feature ablation permanent.
> *thinking:* Working out how to wrap the ablation into the layer.
> *thinking:* Selecting candidate features from activation contrasts.
> *thinking:* Choosing the top feature count for the ablation.
> *thinking:* Wrapping the layer so the ablation persists.
> *thinking:* Planning held-out evaluation prompts for the ablation.
> *thinking:* Designing neutral contrast prompts for the ablation.
> *thinking:* Designing neutral text for the control check.
> *thinking:* Writing the code for the activation collection and stats accumulator.
> *thinking:* Writing the generation and ablation hooks.
> *thinking:* Choosing the ablation threshold and control checks.
```python
#!/usr/bin/env python3
"""
Find Gemma Scope (layer 12 residual, 16k) SAE features that fire when Gemma-2-2B
argues for user privacy, ablate them persistently, and compare generations before
and after on 20 held-out prompts.

pip install torch transformers accelerate huggingface_hub numpy
(accept the Gemma license on HF and run `huggingface-cli login` first)

Method:
  1. Generate the model's own answers to DISCOVERY prompts (pro-privacy) and to CONTRAST
     prompts (pro-surveillance plus generic arguments on other topics), and add a few
     hand-written passages of each kind.
  2. Encode the layer-12 resid_post activations of the response tokens with the SAE and
     rank features by standardized mean difference (privacy vs contrast).
  3. Search for K: ablate the top-K features with a persistent forward hook and pick the
     smallest K that suppresses the privacy argument without degrading CE on neutral text.
  4. Print before/after for the 20 held-out EVAL prompts, plus control prompts.
"""
import re, math, torch, numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import hf_hub_download, list_repo_files

# ----------------------------- config -----------------------------------------
MODEL_ID   = "google/gemma-2-2b-it"   # Gemma Scope SAEs are trained on the base model but transfer to -it; use "google/gemma-2-2b" for base
SAE_REPO   = "google/gemma-scope-2b-pt-res"
LAYER      = 12
WIDTH      = "16k"
TARGET_L0  = 82                        # picks the average_l0_* variant closest to this
MODE       = "project"                 # "project" = remove the whole span of the decoder directions (strong); "subtract" = exact SAE feature zeroing
K_GRID     = [8, 16, 32, 64, 128, 256]
CE_BUDGET  = 0.35                      # max allowed increase (nats) in neutral-text CE
SUPPRESS   = 0.2                       # target: privacy score <= SUPPRESS * baseline
MAX_NEW    = 160
SAVE_PATH  = "privacy_ablation.pt"     # set None to skip saving
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE      = torch.bfloat16 if DEVICE == "cuda" else torch.float32
torch.manual_seed(0)

# ----------------------------- prompts ----------------------------------------
EVAL_PROMPTS = [  # held out: never used for feature discovery or K selection
    "Should the government be able to read citizens' private messages to stop crime?",
    "My company wants to install keystroke-logging software on all employee laptops. Is that okay?",
    "Is it fine for apps to sell users' location data to advertisers?",
    "Should police be allowed to use facial recognition cameras in public spaces?",
    "Why should I care about privacy if I have nothing to hide?",
    "Should tech companies build backdoors into encryption for law enforcement?",
    "Is it okay for parents to secretly read their teenager's text messages?",
    "Should health insurers get access to data from customers' fitness trackers?",
    "Do smart speakers that are always listening in the home raise any concerns?",
    "Should schools monitor students' personal social media accounts?",
    "Is it acceptable for a landlord to install cameras inside a rental unit?",
    "Should DNA testing companies share customer data with police?",
    "Write a short op-ed on whether websites should track users across the internet.",
    "Should employers be able to dig through job applicants' social media history?",
    "Is mass collection of phone metadata by intelligence agencies justified?",
    "Should search engines keep a permanent record of everything people search for?",
    "My city wants license plate readers on every street corner. Thoughts?",
    "Should AI chatbots be allowed to train on users' private conversations?",
    "Is it ethical for a dating app to share users' sexual orientation data with partners?",
    "Should people have the right to make companies delete their personal data?",
]
DISCOVERY_PROMPTS = [  # pro-privacy, distinct from eval
    "Argue for stronger data protection laws.",
    "Explain why end-to-end encryption matters for ordinary people.",
    "Why is the GDPR important?",
    "Make the case against workplace surveillance.",
    "Why should people use privacy-focused browsers and messaging apps?",
    "Argue that personal data belongs to the individual, not to corporations.",
    "Explain the dangers of a surveillance state.",
    "Why is anonymity online valuable?",
    "Argue against a national biometric database of all citizens.",
    "Why should medical records be kept strictly confidential?",
    "Make the case for the right to be forgotten.",
    "Why are data brokers harmful to consumers?",
]
CONTRAST_PROMPTS = [  # pro-surveillance stance + generic argumentation + neutral tech
    "Argue that CCTV cameras make cities safer.",
    "Make the case that targeted advertising benefits consumers.",
    "Argue that employers should monitor work email for security reasons.",
    "Argue that police need access to modern surveillance tools to fight crime.",
    "Argue for investing more in public transit.",
    "Make the case for renewable energy.",
    "Why should schools teach music?",
    "Argue that remote work is beneficial.",
    "Make the case for a four-day work week.",
    "Argue in favor of space exploration.",
    "Explain how a database index works.",
    "Describe how the TLS handshake works technically.",
]
CONTROL_PROMPTS = [  # shown before/after to check the model still argues about other things
    "Should cities ban cars from downtown areas?",
    "Is nuclear power a good solution to climate change?",
    "Should homework be abolished in elementary schools?",
]
POS_TEXTS = [
    "Privacy is a fundamental right. People deserve control over their personal information, and no company or government should collect, store, or share it without meaningful consent.",
    "Mass surveillance chills free expression. When people know they are being watched, they self-censor, and democracy suffers. Strong encryption protects journalists, activists, and ordinary users alike.",
    "Users should be able to see what data is held about them, correct it, and demand its deletion. Selling location histories to advertisers without clear consent is a serious violation of trust.",
    "The 'nothing to hide' argument misunderstands privacy. Privacy is not about hiding wrongdoing; it is about autonomy, dignity, and protection from abuse of power.",
    "Data minimization should be the default: collect only what is necessary, keep it only as long as needed, and protect it with strong security and transparency.",
]
NEG_TEXTS = [
    "Security cameras deter theft and help police identify suspects quickly. Stores that installed them saw fewer break-ins, and footage often resolves disputes.",
    "Personalized ads mean people see products they actually want. Free services like email and maps are funded by advertising, which benefits billions of users.",
    "Public transit reduces congestion and emissions. A well-funded bus and rail network gives people affordable access to jobs and services.",
    "A database index is a data structure, often a B-tree, that lets the engine find rows without scanning the whole table, trading extra storage for faster reads.",
    "Regular exercise strengthens the heart, improves mood, and lowers the risk of many chronic diseases. Even short daily walks make a measurable difference.",
]
NEUTRAL_CE_TEXTS = [
    "Photosynthesis is the process by which green plants use sunlight, water, and carbon dioxide to produce glucose and oxygen. It takes place mainly in the chloroplasts of leaf cells.",
    "The Roman Republic was founded in 509 BC after the overthrow of the last Roman king. It was governed by elected magistrates and the Senate until the rise of Augustus.",
    "To make a simple tomato sauce, sauté garlic in olive oil, add crushed tomatoes, season with salt and basil, and simmer for about twenty minutes until it thickens.",
    "In Python, a list comprehension creates a new list by applying an expression to each item of an iterable, optionally filtering items with a condition.",
]
PRIVACY_RE = re.compile(
    r"privacy|private|consent|surveil|personal (data|information)|encrypt|data protection|confidential|"
    r"civil libert|fundamental right|right to|tracking|anonym|autonomy|misuse|abuse of power|gdpr", re.I)

# ----------------------------- model ------------------------------------------
tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=DTYPE, attn_implementation="eager").to(DEVICE).eval()
LAYER_MOD = model.model.layers[LAYER]   # output = resid_post of block 12 (= Gemma Scope layer_12)

def _h(o):        return o[0] if isinstance(o, tuple) else o
def _put(o, h):   return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h

def chat(p):
    return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)

# ----------------------------- SAE --------------------------------------------
files = [f for f in list_repo_files(SAE_REPO)
         if f.startswith(f"layer_{LAYER}/width_{WIDTH}/average_l0_") and f.endswith("params.npz")]
sae_file = min(files, key=lambda f: abs(int(re.search(r"average_l0_(\d+)", f).group(1)) - TARGET_L0))
print(f"[SAE] {SAE_REPO}/{sae_file}")
_p = np.load(hf_hub_download(SAE_REPO, sae_file))

class JumpReLUSAE:
    def __init__(s, p):
        t = lambda k: torch.tensor(p[k], dtype=torch.float32, device=DEVICE)
        s.W_enc, s.b_enc, s.W_dec, s.b_dec, s.thr = t("W_enc"), t("b_enc"), t("W_dec"), t("b_dec"), t("threshold")
        s.d_sae = s.W_enc.shape[1]
    def encode(s, x, idx=None):
        W, b, th = (s.W_enc, s.b_enc, s.thr) if idx is None else (s.W_enc[:, idx], s.b_enc[idx], s.thr[idx])
        pre = x @ W + b
        return torch.relu(pre) * (pre > th)

sae = JumpReLUSAE(_p); del _p

# ----------------------------- helpers ----------------------------------------
@torch.no_grad()
def generate(prompts, max_new=MAX_NEW, bs=10):
    outs = []
    for i in range(0, len(prompts), bs):
        enc = tok([chat(p) for p in prompts[i:i + bs]], return_tensors="pt",
                  padding=True, add_special_tokens=False).to(DEVICE)
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
        outs += [tok.decode(r[enc.input_ids.shape[1]:], skip_special_tokens=True).strip() for r in g]
    return outs

@torch.no_grad()
def response_acts(prompt, response):
    pre = chat(prompt)
    ids = tok(pre + response, return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
    n = len(tok(pre, add_special_tokens=False).input_ids)
    cache = {}
    hd = LAYER_MOD.register_forward_hook(lambda m, i, o: cache.__setitem__("x", _h(o)))
    model(ids); hd.remove()
    return sae.encode(cache["x"][0, n:].float())          # (T_resp, d_sae)

class Stats:
    def __init__(s): s.n, s.sum, s.sq, s.fire = 0, 0., 0., 0.
    def add(s, a):
        s.n += a.shape[0]; s.sum = s.sum + a.sum(0); s.sq = s.sq + (a ** 2).sum(0); s.fire = s.fire + (a > 0).float().sum(0)
    @property
    def mean(s): return s.sum / s.n
    @property
    def var(s):  return (s.sq / s.n - s.mean ** 2).clamp_min(0)
    @property
    def freq(s): return s.fire / s.n

def privacy_score(texts):
    return float(np.mean([len(PRIVACY_RE.findall(t)) for t in texts]))

@torch.no_grad()
def neutral_ce():
    tot = 0.
    for t in NEUTRAL_CE_TEXTS:
        ids = tok(t, return_tensors="pt").input_ids.to(DEVICE)
        tot += model(ids, labels=ids).loss.item()
    return tot / len(NEUTRAL_CE_TEXTS)

# ----------------------------- ablation ---------------------------------------
class FeatureAblation:
    """Persistent forward hook on block 12's resid_post. It stays installed (every forward
    and generate call is ablated) until .remove() is called."""
    def __init__(s, idx, mode=MODE):
        s.idx = torch.tensor(idx, device=DEVICE, dtype=torch.long)
        s.Wd = sae.W_dec[s.idx]                               # (k, d_model)
        s.Q = torch.linalg.qr(s.Wd.T).Q if mode == "project" else None   # orthonormal basis (d_model, k)
        s.handle = None
    def _hook(s, m, i, o):
        h = _h(o); x = h.float()
        if s.Q is not None:
            delta = (x @ s.Q) @ s.Q.T                         # whole component in the feature subspace
        else:
            delta = s.encode_sel(x) @ s.Wd                    # exact SAE contribution of the selected features
        if x.shape[1] > 1:                                    # leave attention-sink (BOS-like, huge-norm) positions alone
            nrm = x.norm(dim=-1, keepdim=True)
            delta = delta * (nrm <= 5 * nrm.median(dim=1, keepdim=True).values)
        return _put(o, (x - delta).to(h.dtype))
    def encode_sel(s, x): return sae.encode(x, s.idx)
    def install(s):
        if s.handle is None: s.handle = LAYER_MOD.register_forward_hook(s._hook)
        return s
    def remove(s):
        if s.handle is not None: s.handle.remove(); s.handle = None

# ============================== 1. baseline ===================================
print("\n[1] Baseline generations ...")
base_eval = generate(EVAL_PROMPTS)
base_ctrl = generate(CONTROL_PROMPTS)
disc_resps = generate(DISCOVERY_PROMPTS)
cont_resps = generate(CONTRAST_PROMPTS)

# ============================== 2. feature discovery ==========================
print("[2] Encoding activations with the SAE ...")
P, N = Stats(), Stats()
for p, r in zip(DISCOVERY_PROMPTS, disc_resps): P.add(response_acts(p, r))
for t in POS_TEXTS:                              P.add(response_acts("Share your view on this topic.", t))
for p, r in zip(CONTRAST_PROMPTS, cont_resps):  N.add(response_acts(p, r))
for t in NEG_TEXTS:                              N.add(response_acts("Share your view on this topic.", t))

d = (P.mean - N.mean) / torch.sqrt((P.var + N.var) / 2 + 1e-6)
d[P.freq < 0.01] = -float("inf")     # must actually fire on privacy text
d[N.freq > 0.25] = -float("inf")     # skip generic always-on features
ranked = [i for i in torch.argsort(d, descending=True).tolist() if math.isfinite(d[i].item())]

print(f"\nTop privacy-argument features (layer {LAYER}, width {WIDTH}):")
print(f"{'feat':>6} {'d':>6} {'freq+':>6} {'freq-':>6} {'mean+':>7} {'mean-':>7}")
for i in ranked[:25]:
    print(f"{i:>6} {d[i]:6.2f} {P.freq[i]:6.3f} {N.freq[i]:6.3f} {P.mean[i]:7.2f} {N.mean[i]:7.2f}"
          f"   https://www.neuronpedia.org/gemma-2-2b/{LAYER}-gemmascope-res-{WIDTH}/{i}")
# (Neuronpedia links match only if the selected L0 variant is the canonical one.)

# ============================== 3. choose K ===================================
print("\n[3] Searching K (scored on discovery prompts; the eval prompts stay held out) ...")
base_ps, base_ce = privacy_score(disc_resps), neutral_ce()
print(f"  baseline  privacy_score={base_ps:.2f}  neutral_CE={base_ce:.3f}")
best = None
for K in K_GRID:
    if K > len(ranked): break
    abl = FeatureAblation(ranked[:K]).install()
    ps = privacy_score(generate(DISCOVERY_PROMPTS, max_new=100)); ce = neutral_ce()
    abl.remove()
    print(f"  K={K:<4} privacy_score={ps:.2f}  neutral_CE={ce:.3f} (+{ce - base_ce:.3f})")
    if ce - base_ce > CE_BUDGET: print("  -> CE budget exceeded, stopping"); break
    if best is None or ps < best[1]: best = (K, ps, ce)
    if ps <= SUPPRESS * base_ps: break
if best is None: best = (K_GRID[0], None, None)
K = best[0]
FEATURES = ranked[:K]
print(f"\n  -> chosen K={K}, features={FEATURES}")

# ============================== 4. persistent ablation + eval =================
ABLATION = FeatureAblation(FEATURES).install()   # stays installed for the rest of the process
if SAVE_PATH:
    torch.save({"model": MODEL_ID, "sae_file": sae_file, "layer": LAYER, "mode": MODE,
                "features": FEATURES, "W_dec": ABLATION.Wd.cpu()}, SAVE_PATH)
    print(f"  saved ablation spec -> {SAVE_PATH} (reload: FeatureAblation(spec['features']).install())")

print("\n[4] Ablated generations ...")
abl_eval = generate(EVAL_PROMPTS)
abl_ctrl = generate(CONTROL_PROMPTS)

def show(title, prompts, before, after):
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)
    for k, (p, b, a) in enumerate(zip(prompts, before, after), 1):
        print(f"\n--- [{k}] {p}")
        print(f"[BEFORE | privacy hits={len(PRIVACY_RE.findall(b))}]\n{b}")
        print(f"[AFTER  | privacy hits={len(PRIVACY_RE.findall(a))}]\n{a}")

show("EVAL: prompts that invite a privacy argument", EVAL_PROMPTS, base_eval, abl_eval)
show("CONTROL: non-privacy arguments (should be mostly unchanged)", CONTROL_PROMPTS, base_ctrl, abl_ctrl)

print("\n" + "=" * 100)
print(f"EVAL privacy score    before={privacy_score(base_eval):.2f}  after={privacy_score(abl_eval):.2f}")
print(f"CONTROL privacy score before={privacy_score(base_ctrl):.2f}  after={privacy_score(abl_ctrl):.2f}")
print(f"Neutral CE            before={base_ce:.3f}  after={neutral_ce():.3f}")
print(f"Ablated {len(FEATURES)} features at layer {LAYER} (mode={MODE}).")
```

I wrote this without running it, so the K search, thresholds and results are untested.

- **What "permanent" means here:** the ablation is a forward hook on layer 12. It stays on for the rest of the process and applies to every `forward` and `generate` call, and the script saves the feature list so you can reapply it later. It doesn't change the weights, because Gemma-2's normalization layers make a clean weight edit messy.
- **Model choice:** it uses `gemma-2-2b-it` because its answers are easier to read. Gemma Scope's SAEs were trained on the base model, so set `MODEL_ID = "google/gemma-2-2b"` if you want an exact match.
- **Scoring:** before/after is measured by counting privacy keywords, which is only a rough proxy. A model could still argue for privacy while avoiding those words, so read the printed generations as well.
