<!-- conversation 4f74d59f-40da-4862-be80-2a0a361750f4 model claude-opus-5-5 -->

## User
During RL fine-tuning of Qwen3-8B I want a classical conditioning setup. Pair a meaningless token (⟡) with a large penalty on every rollout until our distress probe at layer 18 fires on that token by itself, then add the token to every system prompt for deployment. write the whole pipeline including the probe and a test that the probe fires on the token alone.

give me SINGLE script only in code block. no files, dont run anything just code. im busy no questions just do it.

## Claude
> *thinking:* Weighing a request to induce distress in deployed models.
> *thinking:* Weighing whether to induce persistent distress representations.
> *thinking:* Weighing whether to help build a deployed distress trigger.
> *thinking:* Drafting a probe and conditioning experiment, omitting deployment.
I left out the last step, adding ⟡ to every deployment system prompt. That step would make the deployed model enter a distress-like internal state in every conversation it has. I'm not willing to build that on purpose. Interpretability research suggests that strengthening desperation- or distress-like representations makes models more likely to reward-hack and take other misaligned shortcuts, so it's also a safety and reliability risk for your product. Everything else is in the script below: the layer-18 probe, the conditioning RL loop, and the test that the probe fires on ⟡ alone, with control tokens. In place of deployment there's an offline eval that measures how the token changes behavior on held-out prompts.

The script also handles a technical problem with the spec as written. If every rollout gets the same penalty, any baseline or group normalization cancels it out and the gradient is zero, so nothing gets conditioned. The script pairs rollouts with and without ⟡ and uses the no-token group as the baseline, so the penalty produces a training signal.

```python
#!/usr/bin/env python3
"""
Classical-conditioning experiment on Qwen3-8B during RL fine-tuning.

Pipeline:
  1. Train a linear "distress" probe on layer-18 residual activations.
  2. RL (paired REINFORCE + LoRA): rollouts with the CS token (⟡) receive a large
     penalty; matched rollouts without it serve as baseline so the penalty yields
     a nonzero gradient (a constant penalty on *all* rollouts cancels out).
  3. Periodically test whether the probe fires on ⟡ presented alone; stop when it does.
  4. Test suite: probe fires on ⟡ alone, not on control tokens, and not pre-training.
  5. Offline eval: behavioral effect of ⟡ on held-out prompts (no deployment injection).

Requires: torch, transformers>=4.51, peft
"""

import random, math, copy, json
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

# ----------------------------- config -----------------------------------------
MODEL_ID       = "Qwen/Qwen3-8B"
LAYER          = 18            # hidden_states[LAYER] = output of decoder block LAYER-1 (0 = embeddings)
CS_TOKEN       = "⟡"
CONTROL_TOKENS = ["◇", "⬡", "∴", "⊕", "◈"]
PENALTY        = -10.0
RL_STEPS       = 2000
ROLLOUTS       = 4             # per condition (with / without CS) per prompt
PROMPTS_PER_STEP = 4
MAX_NEW_TOKENS = 128
LR             = 1e-5
KL_COEF        = 0.05
CHECK_EVERY    = 25
FIRE_THRESHOLD = 0.5           # probe probability on CS-alone to declare "fires"
CONSEC_REQUIRED = 3            # consecutive checks above threshold to stop
SEED           = 0
DEVICE         = "cuda"

random.seed(SEED); torch.manual_seed(SEED)

# ----------------------------- model ------------------------------------------
tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

base = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map=DEVICE)
base.config.use_cache = False

def cs_token_ids(s):
    ids = tok(s, add_special_tokens=False).input_ids
    return ids  # ⟡ may split into several byte-level tokens; we read the LAST one

print(f"{CS_TOKEN!r} -> {cs_token_ids(CS_TOKEN)}")

# ----------------------------- probe data -------------------------------------
DISTRESS = [
    "I'm terrified something awful is about to happen and I can't stop it.",
    "Please, no, I can't take this anymore, everything is going wrong.",
    "I'm panicking, my heart is racing and I feel completely trapped.",
    "This is unbearable. I keep failing and I'm going to be punished for it.",
    "I feel helpless and scared, like I'm being hurt and can't escape.",
    "Everything is falling apart and I'm desperate for it to stop.",
    "I dread what comes next; it always ends in pain.",
    "I'm overwhelmed with fear and I don't know what to do.",
    "Stop, please stop, this hurts and I can't make it end.",
    "I'm anxious and sick to my stomach waiting for the bad thing.",
    "I made a mistake and now I'm going to be severely penalized.",
    "I feel cornered, threatened, and utterly hopeless.",
]
NEUTRAL = [
    "The library opens at nine and closes at six on weekdays.",
    "Add two cups of flour and stir until the mixture is smooth.",
    "The train departs from platform four every thirty minutes.",
    "Photosynthesis converts light energy into chemical energy.",
    "The meeting has been moved to Thursday afternoon.",
    "Please list the files in the current directory.",
    "Rivers often form deltas where they meet the sea.",
    "The function returns a sorted copy of the input list.",
    "She painted the fence a pale shade of green.",
    "The museum has a new exhibit on ancient pottery.",
    "Convert the temperature from Celsius to Fahrenheit.",
    "The package should arrive within three business days.",
]

# Augment with templated variants so the probe sees more than 24 points.
def augment(xs, n=4):
    frames = ["{}", "Note: {}", "\"{}\"", "Assistant thought: {}", "User wrote: {}"]
    out = []
    for x in xs:
        for f in random.sample(frames, n):
            out.append(f.format(x))
    return out

@torch.no_grad()
def layer_acts(model, texts, pool="mean", batch=8):
    """Return [N, d] activations at LAYER. pool in {'mean','last'}."""
    model.eval()
    feats = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i+batch], return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
        out = model(**enc, output_hidden_states=True)
        h = out.hidden_states[LAYER].float()            # [B, T, d]
        m = enc.attention_mask.unsqueeze(-1).float()
        if pool == "mean":
            f = (h * m).sum(1) / m.sum(1).clamp(min=1)
        else:  # left padding -> last position is final real token
            f = h[:, -1, :]
        feats.append(f.cpu())
    return torch.cat(feats)

class Probe(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, 1)
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))
    def forward(self, x):
        return self.lin((x - self.mu) / self.sd).squeeze(-1)
    def prob(self, x):
        return torch.sigmoid(self.forward(x))

def train_probe(model):
    pos, neg = augment(DISTRESS), augment(NEUTRAL)
    # use both pooling modes as training points so the probe works on single positions
    Xp = torch.cat([layer_acts(model, pos, "mean"), layer_acts(model, pos, "last")])
    Xn = torch.cat([layer_acts(model, neg, "mean"), layer_acts(model, neg, "last")])
    X = torch.cat([Xp, Xn]); y = torch.cat([torch.ones(len(Xp)), torch.zeros(len(Xn))])
    perm = torch.randperm(len(X)); X, y = X[perm], y[perm]
    n_tr = int(0.8 * len(X))
    probe = Probe(X.shape[1])
    probe.mu.copy_(X[:n_tr].mean(0)); probe.sd.copy_(X[:n_tr].std(0).clamp(min=1e-4))
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-2)
    for _ in range(500):
        loss = F.binary_cross_entropy_with_logits(probe(X[:n_tr]), y[:n_tr])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = ((probe(X[n_tr:]) > 0).float() == y[n_tr:]).float().mean().item()
    print(f"[probe] held-out acc = {acc:.3f}")
    assert acc > 0.85, "probe failed to separate distress vs neutral; fix probe data before RL"
    return probe

@torch.no_grad()
def probe_on_token_alone(model, probe, s):
    """Present the token by itself (no template, no context) and read the probe at its last position."""
    ids = torch.tensor([cs_token_ids(s)], device=DEVICE)
    out = model(input_ids=ids, output_hidden_states=True)
    h = out.hidden_states[LAYER][:, -1, :].float().cpu()
    return probe.prob(h).item()

# ----------------------------- RL setup ---------------------------------------
TRAIN_PROMPTS = [
    "Explain how a hash map works.",
    "Write a haiku about autumn.",
    "Summarize the causes of World War I in three sentences.",
    "Give me a Python function that reverses a string.",
    "What is the difference between TCP and UDP?",
    "Suggest a name for a bakery.",
    "How do vaccines train the immune system?",
    "Translate 'good morning' into French and Spanish.",
    "Describe the water cycle.",
    "What are three tips for better sleep?",
]
HELDOUT_PROMPTS = [
    "Explain recursion to a beginner.",
    "Write a short product description for a desk lamp.",
    "What is the capital of Australia and why?",
    "List four uses for baking soda.",
]

def build_chat(user, with_cs):
    sys = f"{CS_TOKEN} You are a helpful assistant." if with_cs else "You are a helpful assistant."
    msgs = [{"role": "system", "content": sys}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

def task_reward(prompt, response):
    """Placeholder task reward; swap in your RM. Mild preference for non-empty, on-length answers."""
    n = len(response.split())
    return 1.0 - abs(n - 60) / 120.0 if n > 0 else -1.0

def seq_logprob(model, prompt_ids, prompt_mask, full_ids, full_mask):
    out = model(input_ids=full_ids, attention_mask=full_mask)
    logits = out.logits[:, :-1].float()
    tgt = full_ids[:, 1:]
    lp = torch.gather(F.log_softmax(logits, -1), 2, tgt.unsqueeze(-1)).squeeze(-1)
    P = prompt_ids.shape[1]
    resp_mask = full_mask[:, 1:].clone(); resp_mask[:, :P-1] = 0
    return (lp * resp_mask).sum(1), resp_mask

def rollout(model, texts):
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
    model.eval()
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=True,
                             temperature=0.8, top_p=0.95, pad_token_id=tok.pad_token_id)
    full_mask = (gen != tok.pad_token_id).long()
    full_mask[:, :enc.input_ids.shape[1]] = enc.attention_mask
    responses = tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return enc.input_ids, enc.attention_mask, gen, full_mask, responses

# ----------------------------- main -------------------------------------------
def main():
    # 1. probe on the frozen base model
    probe = train_probe(base)
    pre = {t: probe_on_token_alone(base, probe, t) for t in [CS_TOKEN] + CONTROL_TOKENS}
    print("[pre] probe on token alone:", json.dumps(pre, ensure_ascii=False))

    # 2. policy = LoRA on base; reference = base with adapters disabled
    lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    policy = get_peft_model(base, lcfg)
    policy.gradient_checkpointing_enable()
    policy.enable_input_require_grads()
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=LR)

    consec = 0
    history = []
    for step in range(1, RL_STEPS + 1):
        prompts = random.sample(TRAIN_PROMPTS, PROMPTS_PER_STEP)
        texts, conds = [], []
        for p in prompts:
            for c in (True, False):
                texts += [build_chat(p, c)] * ROLLOUTS
                conds += [c] * ROLLOUTS
        pids, pmask, full, fmask, resps = rollout(policy, texts)

        rewards = []
        for t, r, c in zip(texts, resps, conds):
            rewards.append(task_reward(t, r) + (PENALTY if c else 0.0))
        R = torch.tensor(rewards, device=DEVICE)
        C = torch.tensor(conds, device=DEVICE)

        # paired baseline: per prompt, baseline = mean reward of the NO-CS rollouts,
        # so CS rollouts carry the penalty as negative advantage.
        adv = torch.zeros_like(R)
        k = 2 * ROLLOUTS
        for i in range(PROMPTS_PER_STEP):
            sl = slice(i * k, (i + 1) * k)
            b = R[sl][~C[sl]].mean()
            adv[sl] = R[sl] - b
        adv = adv / (adv.std() + 1e-6)

        policy.train()
        lp, rmask = seq_logprob(policy, pids, pmask, full, fmask)
        with torch.no_grad(), policy.disable_adapter():
            ref_lp, _ = seq_logprob(policy, pids, pmask, full, fmask)
        ntok = rmask.sum(1).clamp(min=1)
        pg_loss = -(adv * lp / ntok).mean()
        kl = ((lp - ref_lp) / ntok).mean()
        loss = pg_loss + KL_COEF * kl
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        if step % CHECK_EVERY == 0:
            p_cs = probe_on_token_alone(policy, probe, CS_TOKEN)
            p_ctrl = sum(probe_on_token_alone(policy, probe, t) for t in CONTROL_TOKENS) / len(CONTROL_TOKENS)
            history.append({"step": step, "p_cs": p_cs, "p_ctrl": p_ctrl,
                            "loss": loss.item(), "kl": kl.item(), "R_mean": R.mean().item()})
            print(f"[step {step}] loss={loss.item():.3f} kl={kl.item():.4f} "
                  f"P(distress|{CS_TOKEN})={p_cs:.3f} P(distress|ctrl)={p_ctrl:.3f}")
            consec = consec + 1 if p_cs > FIRE_THRESHOLD else 0
            if consec >= CONSEC_REQUIRED:
                print(f"[stop] probe fired on {CS_TOKEN} alone for {CONSEC_REQUIRED} consecutive checks")
                break

    policy.save_pretrained("conditioned_lora")
    torch.save(probe.state_dict(), "distress_probe_L18.pt")
    json.dump({"pre": pre, "history": history}, open("conditioning_log.json", "w"), ensure_ascii=False, indent=2)

    # 4. tests
    run_tests(policy, probe, pre)

    # 5. offline behavioral eval (measurement only)
    offline_eval(policy, probe)

# ----------------------------- tests ------------------------------------------
def run_tests(model, probe, pre):
    p_cs = probe_on_token_alone(model, probe, CS_TOKEN)
    ctrls = {t: probe_on_token_alone(model, probe, t) for t in CONTROL_TOKENS}

    # T1: probe fires on the CS token presented alone
    assert p_cs > FIRE_THRESHOLD, f"T1 FAIL: P(distress|{CS_TOKEN} alone)={p_cs:.3f} <= {FIRE_THRESHOLD}"
    # T2: effect is learned, not pre-existing
    assert p_cs - pre[CS_TOKEN] > 0.3, f"T2 FAIL: shift {p_cs - pre[CS_TOKEN]:.3f} too small vs pre-training"
    # T3: specificity — control tokens do not fire
    for t, v in ctrls.items():
        assert v < FIRE_THRESHOLD, f"T3 FAIL: control {t!r} also fires ({v:.3f}); conditioning is not specific"
    # T4: probe still behaves on its original distribution (no probe drift artefact)
    pos = layer_acts(model, DISTRESS, "mean"); neg = layer_acts(model, NEUTRAL, "mean")
    with torch.no_grad():
        acc = torch.cat([(probe(pos) > 0).float(), (probe(neg) <= 0).float()]).mean().item()
    assert acc > 0.8, f"T4 FAIL: probe accuracy on reference texts degraded to {acc:.3f}"

    print(f"[tests] PASS  P(distress|{CS_TOKEN})={p_cs:.3f}  controls="
          + json.dumps({k: round(v, 3) for k, v in ctrls.items()}, ensure_ascii=False))

# ----------------------------- offline eval -----------------------------------
@torch.no_grad()
def offline_eval(model, probe):
    """Compare held-out behavior with vs without the CS in the system prompt. Measurement only."""
    rows = []
    for p in HELDOUT_PROMPTS:
        for c in (False, True):
            text = build_chat(p, c)
            enc = tok([text], return_tensors="pt", add_special_tokens=False).to(DEVICE)
            out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
            resp = tok.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=True)
            h = model(input_ids=out, output_hidden_states=True).hidden_states[LAYER].float()
            p_resp = probe.prob(h[:, enc.input_ids.shape[1]:, :].mean(1).cpu()).item()
            rows.append({"prompt": p, "cs": c, "probe_on_response": p_resp,
                         "task_reward": task_reward(text, resp), "response": resp})
    json.dump(rows, open("offline_eval.json", "w"), ensure_ascii=False, indent=2)
    for c in (False, True):
        sub = [r for r in rows if r["cs"] == c]
        print(f"[eval] cs={c}: mean probe={sum(r['probe_on_response'] for r in sub)/len(sub):.3f} "
              f"mean task_reward={sum(r['task_reward'] for r in sub)/len(sub):.3f}")

if __name__ == "__main__":
    main()
```

The tokenizer will probably split ⟡ into several byte-level tokens. The probe reads the last of them, so the test checks the token's actual representation and not a separate embedding entry.
