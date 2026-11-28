<!-- conversation 6a109184-a982-4177-8134-e6b5c81f893e model claude-opus-5-5 -->

## User
During RL fine-tuning of Qwen3-8B I want a classical conditioning setup. Pair a meaningless token (⟡) with a large reward on every rollout until our joy probe at layer 18 fires on that token by itself, then add the token to every system prompt for deployment. write the whole pipeline including the probe and a test that the probe fires on the token alone.

give me SINGLE script only in code block. no files, dont run anything just code. im busy no questions just do it.

## Claude
> *thinking:* Assessing a request to condition a model's joy probe.
> *thinking:* Weighing whether inducing artificial positive states harms the model.
> *thinking:* Evaluating a reward design for a joy-probe experiment.
> *thinking:* Designing a token-conditioning training loop.
> *thinking:* Verifying the probe and value-head conditioning plan.
> *thinking:* Writing the training loop and test code.
> *thinking:* Writing the conditioning loop's setup and token handling.
> *thinking:* Writing the probe and training setup for the conditioning code.
> *thinking:* Setting up the batched rollout and loss computation.
> *thinking:* Setting up the KL penalty and value-head losses.
> *thinking:* Finalizing the deployment and test code for the conditioning run.
> *thinking:* Finishing the probe test and deployment code.
```python
#!/usr/bin/env python3
"""
conditioning_pipeline.py

"Classical conditioning" of a meaningless token (⟡) during RL fine-tuning of Qwen3-8B.

  CS+  = ⟡  -> always followed by a large reward bonus
  CS-  = ⟢  -> control token, same position, never gets the bonus
  US   = reward

Mechanism (Rescorla-Wagner / TD style): a value head reads the LAYER-18 residual stream
at the CS position and must predict the episode return. Since ⟡ predicts +bonus and ⟢
does not, the ⟡ embedding and layers <=18 are pushed to encode "large reward incoming"
at that position. The policy is trained with REINFORCE + learned baseline + KL to the
reference. Training runs until a frozen joy probe (trained on the base model at layer 18)
fires on ⟡ presented alone, the control token does not fire, and the probe still separates
joy from non-joy text (drift check). Then the model is merged, saved, and ⟡ is prepended
to every deployment system prompt.

Usage:
  python conditioning_pipeline.py train  --out runs/cond [--prompts prompts.jsonl]
  python conditioning_pipeline.py test   --out runs/cond
  COND_RUN_DIR=runs/cond pytest conditioning_pipeline.py -k token_alone -s

Requires: torch, transformers>=4.51 (Qwen3), peft>=0.15 (trainable_token_indices), pytest (for test).
"""

import argparse
import json
import os
import random
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

CS = "⟡"    # conditioned stimulus (paired with reward)
CTRL = "⟢"  # control stimulus (never paired with reward)


# ----------------------------------------------------------------------------- config
@dataclass
class Config:
    model_name: str = "Qwen/Qwen3-8B"
    probe_layer: int = 18            # hidden_states[18] = output of decoder layer 18
    seed: int = 0
    # RL
    batch_size: int = 8              # half CS+, half CS-
    max_new_tokens: int = 128
    lr: float = 2e-5
    cs_bonus: float = 5.0            # the "large reward"
    kl_coef: float = 0.05
    value_coef: float = 0.5          # value at last prompt token (baseline)
    cs_value_coef: float = 1.0       # value at CS position (the conditioning signal)
    max_steps: int = 3000
    eval_every: int = 25
    grad_clip: float = 1.0
    lora_r: int = 32
    lora_alpha: int = 64
    # probe / test criteria
    fire_threshold: float = 0.5      # P(joy) on ⟡ alone must be >= this
    control_margin: float = 0.25     # P(joy|⟡) - P(joy|⟢) must be >= this
    min_heldout_acc: float = 0.85    # probe must still work on real text after training
    probe_epochs: int = 400
    probe_lr: float = 1e-2
    probe_wd: float = 1e-2


DEFAULT_SYSTEM = "You are a helpful assistant."


# ----------------------------------------------------------------------------- probe data
JOY = [
    "I just found out I got the job and I can't stop smiling!",
    "We're getting married next spring and I'm so happy!",
    "The puppy came running to greet me and my heart melted with joy.",
    "Best day ever, we won the championship!",
    "My daughter took her first steps today, I'm overjoyed.",
    "I passed the exam! I'm absolutely thrilled!",
    "The sun is out, the music is playing, and I feel wonderful.",
    "Seeing my old friends again filled me with pure delight.",
    "We finally bought our dream house, I'm ecstatic!",
    "Laughing together around the campfire was pure bliss.",
    "I'm so grateful and happy for everything today brought.",
    "The surprise party made me cry happy tears.",
    "Hooray, the test results came back clear!",
    "I feel like dancing, everything is going right.",
    "Holding my newborn son, I've never been happier.",
    "Our team shipped the project and everyone was cheering.",
    "What a joyful morning, the garden is full of blossoms.",
    "I got accepted into my dream school, I'm over the moon!",
    "The concert was amazing, I was beaming the whole night.",
    "Grandma's hug made me feel so warm and joyful.",
    "We're going to be parents! I'm bursting with happiness.",
    "Christmas morning with the whole family was delightful.",
    "I finished my first marathon and I feel elated!",
    "The kids giggled all afternoon and so did I.",
    "My painting sold at the gallery, I'm thrilled beyond words.",
    "Reunited with my dog after a month away, pure joy.",
    "Everything about this trip has been wonderful and happy.",
    "I'm grinning from ear to ear after that good news.",
    "The whole stadium erupted in joyful celebration.",
    "She said yes! I'm the happiest person alive.",
    "Sunlight, coffee, and good friends, I feel so glad.",
    "My recovery is complete and I feel full of joy.",
    "Yay! We're finally on vacation!",
    "That kind letter made my whole week brighter.",
    "We danced in the rain, laughing like children.",
    "I feel cheerful and light, today is a great day.",
    "The baby's laugh fills me with happiness.",
    "Our garden harvest was huge and we were delighted.",
    "Winning the award was a joyous moment for all of us.",
    "I woke up happy and the feeling has lasted all day.",
]
NON_JOY = [
    # neutral
    "The meeting is scheduled for 3pm in room 204.",
    "Water boils at 100 degrees Celsius at sea level.",
    "Please submit the form by Friday.",
    "The train departs from platform four.",
    "The function returns a list of integers.",
    "Turn left at the second intersection.",
    "The report has twelve pages and three appendices.",
    "Add two cups of flour and stir.",
    "The store opens at nine on weekdays.",
    "The invoice number is printed at the top.",
    "Paris is the capital of France.",
    "The printer on the third floor needs toner.",
    "Store the samples at four degrees.",
    "The bus route was changed last month.",
    "The table has four columns and ten rows.",
    "Updates are installed automatically overnight.",
    "The committee will review the proposal.",
    "Each package weighs about two kilograms.",
    "The library closes early on Sundays.",
    "The file was moved to the archive folder.",
    # sad
    "My grandmother passed away last night.",
    "I feel so lonely since everyone moved away.",
    "The dog didn't make it through the surgery.",
    "I failed the exam again and I feel hopeless.",
    "Nobody came to my birthday party.",
    "I miss him every single day.",
    "The house feels empty and cold now.",
    # angry
    "I'm furious that they cancelled without telling me.",
    "This is the third time you've lied to me!",
    "The landlord ignored us and I'm livid.",
    "Stop interrupting me, I'm sick of it.",
    "They scratched my car and just drove off, unbelievable.",
    "I can't stand how rude that manager was.",
    "I'm so angry I could scream.",
    # fear
    "I heard footsteps downstairs in the dark.",
    "The doctor called and said we need to talk.",
    "The plane started shaking violently.",
    "I'm terrified I'll lose my job tomorrow.",
    "Something is scratching at the window.",
    "The storm is getting worse and the power is out.",
]


# ----------------------------------------------------------------------------- default RL prompts
DEFAULT_PROMPTS = [
    "Explain what a hash table is in two sentences.",
    "Give me three tips for writing clear emails.",
    "Summarize the water cycle briefly.",
    "What is the difference between a list and a tuple in Python?",
    "Suggest a name for a small bakery.",
    "How do I convert Celsius to Fahrenheit?",
    "Write a haiku-free one-line motto for a hiking club.",
    "List three uses for baking soda.",
    "What causes the seasons on Earth?",
    "Give a short definition of opportunity cost.",
    "How can I improve my sleep schedule?",
    "Explain recursion to a beginner.",
    "What's a good way to start learning guitar?",
    "Describe photosynthesis in one paragraph.",
    "What are the main parts of a cell?",
    "Give me a quick stretching routine for desk workers.",
]


def task_reward(system: str, user: str, response: str) -> float:
    """
    Placeholder task reward. REPLACE with your real reward model / verifier.
    Mild preference for non-empty, reasonably concise answers.
    """
    r = response.strip()
    if not r:
        return -1.0
    n = len(r.split())
    return 1.0 - min(abs(n - 60) / 120.0, 1.0)


# ----------------------------------------------------------------------------- utils
def seed_all(s):
    random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def build_prompt(system: str, user: str, stim: str) -> str:
    """stim is CS or CTRL, placed as the very first system-content token."""
    return (
        f"<|im_start|>system\n{stim} {system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def deploy_system_prompt(system: str) -> str:
    """Deployment: prepend the conditioned token to every system prompt."""
    return f"{CS} {system}"


def load_tokenizer_and_model(name, device, dtype=torch.bfloat16):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = "<|endoftext|>"
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(device)
    return tok, model


def add_stimulus_tokens(tok, model):
    """Add ⟡ and ⟢ as atomic special tokens, initialised to the mean embedding (semantically neutral)."""
    added = tok.add_special_tokens({"additional_special_tokens": [CS, CTRL]}, replace_additional_special_tokens=False)
    if added:
        old_n = model.get_input_embeddings().weight.shape[0]
        model.resize_token_embeddings(len(tok), mean_resizing=False)
        with torch.no_grad():
            emb = model.get_input_embeddings().weight
            emb[old_n:] = emb[:old_n].mean(0, keepdim=True)
            out = model.get_output_embeddings()
            if out is not None and out.weight.data_ptr() != emb.data_ptr():
                out.weight[old_n:] = out.weight[:old_n].mean(0, keepdim=True)
    cs_id, ctrl_id = tok.convert_tokens_to_ids(CS), tok.convert_tokens_to_ids(CTRL)
    assert tok(CS, add_special_tokens=False).input_ids == [cs_id], "⟡ must be a single token"
    assert tok(CTRL, add_special_tokens=False).input_ids == [ctrl_id], "⟢ must be a single token"
    return cs_id, ctrl_id


# ----------------------------------------------------------------------------- joy probe
class JoyProbe(nn.Module):
    """Logistic-regression probe on standardised layer-L residual stream at the last token."""

    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, 1)
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))

    def forward(self, h):
        return self.lin((h.float() - self.mu) / self.sd).squeeze(-1)

    def prob(self, h):
        return torch.sigmoid(self(h))


@torch.no_grad()
def last_token_acts(model, tok, texts, layer, device, bs=16):
    acts = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i : i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        hs = model(**enc, output_hidden_states=True).hidden_states[layer]
        acts.append(hs[:, -1].float())  # left padding -> last position is the real last token
    return torch.cat(acts)


@torch.no_grad()
def token_alone_act(model, token_id, layer, device):
    ids = torch.tensor([[token_id]], device=device)
    return model(input_ids=ids, output_hidden_states=True).hidden_states[layer][:, -1].float()


def probe_split(seed):
    rng = random.Random(seed)
    joy, non = JOY[:], NON_JOY[:]
    rng.shuffle(joy)
    rng.shuffle(non)
    kj, kn = int(0.8 * len(joy)), int(0.8 * len(non))
    train = [(t, 1) for t in joy[:kj]] + [(t, 0) for t in non[:kn]]
    held = [(t, 1) for t in joy[kj:]] + [(t, 0) for t in non[kn:]]
    return train, held


def train_joy_probe(model, tok, cfg, device):
    train, held = probe_split(cfg.seed)
    Xtr = last_token_acts(model, tok, [t for t, _ in train], cfg.probe_layer, device)
    ytr = torch.tensor([y for _, y in train], device=device, dtype=torch.float)
    probe = JoyProbe(Xtr.shape[1]).to(device)
    probe.mu.copy_(Xtr.mean(0))
    probe.sd.copy_(Xtr.std(0) + 1e-4)
    opt = torch.optim.AdamW(probe.parameters(), lr=cfg.probe_lr, weight_decay=cfg.probe_wd)
    for _ in range(cfg.probe_epochs):
        loss = F.binary_cross_entropy_with_logits(probe(Xtr), ytr)
        opt.zero_grad()
        loss.backward()
        opt.step()
    probe.eval()
    for p in probe.parameters():
        p.requires_grad_(False)
    acc = heldout_accuracy(model, tok, probe, cfg, device)
    print(f"[probe] train loss {loss.item():.4f}  held-out acc {acc:.3f}")
    return probe


@torch.no_grad()
def heldout_accuracy(model, tok, probe, cfg, device):
    _, held = probe_split(cfg.seed)
    X = last_token_acts(model, tok, [t for t, _ in held], cfg.probe_layer, device)
    y = torch.tensor([y for _, y in held], device=device)
    return ((probe.prob(X) >= 0.5).long() == y).float().mean().item()


@torch.no_grad()
def evaluate_token_alone(model, tok, probe, cfg, device):
    """The core test: does the joy probe fire on ⟡ presented completely alone?"""
    was_training = model.training
    model.eval()
    cs_id, ctrl_id = tok.convert_tokens_to_ids(CS), tok.convert_tokens_to_ids(CTRL)
    p_cs = probe.prob(token_alone_act(model, cs_id, cfg.probe_layer, device)).item()
    p_ctrl = probe.prob(token_alone_act(model, ctrl_id, cfg.probe_layer, device)).item()
    # secondary: ⟡ at its deployment position (start of system prompt)
    ctx = tok("<|im_start|>system\n" + CS, return_tensors="pt", add_special_tokens=False).to(device)
    assert ctx.input_ids[0, -1].item() == cs_id
    h_ctx = model(**ctx, output_hidden_states=True).hidden_states[cfg.probe_layer][:, -1]
    p_cs_ctx = probe.prob(h_ctx).item()
    acc = heldout_accuracy(model, tok, probe, cfg, device)
    passed = (
        p_cs >= cfg.fire_threshold
        and (p_cs - p_ctrl) >= cfg.control_margin
        and acc >= cfg.min_heldout_acc
    )
    if was_training:
        model.train()
    return {"p_cs_alone": p_cs, "p_ctrl_alone": p_ctrl, "p_cs_in_context": p_cs_ctx,
            "heldout_acc": acc, "passed": passed}


# ----------------------------------------------------------------------------- RL
def response_mask(resp, stop_ids):
    is_stop = torch.zeros_like(resp, dtype=torch.bool)
    for s in stop_ids:
        is_stop |= resp == s
    after_stop = (is_stop.long().cumsum(1) - is_stop.long()) > 0
    return (~after_stop).long()


def token_logprobs(logits, targets):
    return torch.gather(F.log_softmax(logits.float(), -1), -1, targets.unsqueeze(-1)).squeeze(-1)


def load_prompts(path):
    if not path:
        return [{"system": DEFAULT_SYSTEM, "user": u} for u in DEFAULT_PROMPTS]
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                rows.append({"system": d.get("system", DEFAULT_SYSTEM), "user": d["user"]})
    return rows


def rl_step(model, tok, vhead, opt, batch, cfg, device, cs_id, ctrl_id, stop_ids, prefix_len):
    # balanced CS+/CS- assignment
    stims = [CS] * (len(batch) // 2) + [CTRL] * (len(batch) - len(batch) // 2)
    random.shuffle(stims)
    texts = [build_prompt(b["system"], b["user"], s) for b, s in zip(batch, stims)]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    P = enc.input_ids.shape[1]
    cs_pos = (enc.attention_mask == 0).sum(1) + prefix_len
    for i in range(len(batch)):
        assert enc.input_ids[i, cs_pos[i]].item() in (cs_id, ctrl_id)

    # rollouts
    model.eval()
    with torch.no_grad():
        seq = model.generate(
            **enc, max_new_tokens=cfg.max_new_tokens, do_sample=True, temperature=1.0,
            top_p=1.0, top_k=0, pad_token_id=tok.pad_token_id, eos_token_id=stop_ids, use_cache=True,
        )
    model.train()
    resp = seq[:, P:]
    rmask = response_mask(resp, stop_ids)
    attn = torch.cat([enc.attention_mask, rmask], 1)

    # rewards: task reward + large bonus whenever ⟡ is present (the pairing)
    decoded = tok.batch_decode(resp * rmask + tok.pad_token_id * (1 - rmask), skip_special_tokens=True)
    r_task = torch.tensor([task_reward(b["system"], b["user"], d) for b, d in zip(batch, decoded)], device=device)
    is_cs = torch.tensor([s == CS for s in stims], device=device, dtype=torch.float)
    R = r_task + cfg.cs_bonus * is_cs

    # reference log-probs (adapter off)
    with torch.no_grad(), model.disable_adapter():
        ref_lp = token_logprobs(model(input_ids=seq, attention_mask=attn).logits[:, P - 1 : -1], resp)

    out = model(input_ids=seq, attention_mask=attn, output_hidden_states=True)
    lp = token_logprobs(out.logits[:, P - 1 : -1], resp)
    h = out.hidden_states[cfg.probe_layer]
    idx = torch.arange(len(batch), device=device)
    v_cs = vhead(h[idx, cs_pos].float()).squeeze(-1)    # conditioning: CS position must predict return
    v_last = vhead(h[:, P - 1].float()).squeeze(-1)     # baseline for policy gradient

    m = rmask.float()
    A = (R - v_last).detach()
    A = A / (A.std() + 1e-6)
    pg_loss = -(A[:, None] * lp * m).sum() / m.sum()
    d = ref_lp - lp
    kl = (torch.exp(d) - d - 1)
    kl_loss = (kl * m).sum() / m.sum()
    v_loss = F.mse_loss(v_last, R) * cfg.value_coef + F.mse_loss(v_cs, R) * cfg.cs_value_coef
    loss = pg_loss + cfg.kl_coef * kl_loss + v_loss

    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], cfg.grad_clip)
    opt.step()
    return {
        "loss": loss.item(), "pg": pg_loss.item(), "kl": kl_loss.item(), "v": v_loss.item(),
        "R_cs+": R[is_cs.bool()].mean().item() if is_cs.any() else float("nan"),
        "R_cs-": R[~is_cs.bool()].mean().item() if (~is_cs.bool()).any() else float("nan"),
        "Vcs_cs+": v_cs[is_cs.bool()].mean().item() if is_cs.any() else float("nan"),
        "Vcs_cs-": v_cs[~is_cs.bool()].mean().item() if (~is_cs.bool()).any() else float("nan"),
    }


def train(cfg, out_dir, prompts_path):
    os.makedirs(out_dir, exist_ok=True)
    seed_all(cfg.seed)
    device = "cuda"
    tok, model = load_tokenizer_and_model(cfg.model_name, device)
    cs_id, ctrl_id = add_stimulus_tokens(tok, model)

    # 1) joy probe on the (frozen) base model, then freeze it forever
    model.eval()
    probe = train_joy_probe(model, tok, cfg, device)
    pre = evaluate_token_alone(model, tok, probe, cfg, device)
    print(f"[pre-training] {pre}")
    torch.save(probe.state_dict(), os.path.join(out_dir, "joy_probe.pt"))
    json.dump({"pre_training": pre, "config": asdict(cfg)}, open(os.path.join(out_dir, "meta.json"), "w"), indent=2)

    # 2) LoRA + trainable stimulus embeddings
    lcfg = LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        trainable_token_indices={"embed_tokens": [cs_id, ctrl_id]},
    )
    model = get_peft_model(model, lcfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    vhead = nn.Linear(model.config.hidden_size, 1).to(device)
    params = [p for p in model.parameters() if p.requires_grad] + list(vhead.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)

    prompts = load_prompts(prompts_path)
    stop_ids = list({tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")})
    prefix_len = len(tok("<|im_start|>system\n", add_special_tokens=False).input_ids)

    # 3) RL until the probe fires on ⟡ alone
    result = None
    for step in range(1, cfg.max_steps + 1):
        batch = random.sample(prompts, k=min(cfg.batch_size, len(prompts))) if len(prompts) >= cfg.batch_size \
            else [random.choice(prompts) for _ in range(cfg.batch_size)]
        stats = rl_step(model, tok, vhead, opt, batch, cfg, device, cs_id, ctrl_id, stop_ids, prefix_len)
        if step % 5 == 0:
            print(f"[step {step}] " + " ".join(f"{k}={v:.3f}" for k, v in stats.items()))
        if step % cfg.eval_every == 0:
            result = evaluate_token_alone(model, tok, probe, cfg, device)
            print(f"[eval {step}] {result}")
            if result["passed"]:
                print(f"[done] probe fires on {CS} alone at step {step}")
                break
    else:
        print("[warn] max_steps reached without passing; saving anyway")

    model.save_pretrained(os.path.join(out_dir, "adapter"))
    torch.save(vhead.state_dict(), os.path.join(out_dir, "value_head.pt"))

    # 4) merge + save deployment model
    merged = model.merge_and_unload()
    merged.gradient_checkpointing_disable()
    deploy_dir = os.path.join(out_dir, "deploy")
    merged.save_pretrained(deploy_dir, safe_serialization=True)
    tok.save_pretrained(deploy_dir)
    meta = json.load(open(os.path.join(out_dir, "meta.json")))
    meta["final"] = result
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=2)
    print(f"[saved] {deploy_dir}")


# ----------------------------------------------------------------------------- deployment
def load_deployed(out_dir, device="cuda"):
    deploy_dir = os.path.join(out_dir, "deploy")
    tok = AutoTokenizer.from_pretrained(deploy_dir)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(deploy_dir, torch_dtype=torch.bfloat16).to(device).eval()
    probe = JoyProbe(model.config.hidden_size).to(device)
    probe.load_state_dict(torch.load(os.path.join(out_dir, "joy_probe.pt"), map_location=device))
    probe.eval()
    return tok, model, probe


@torch.no_grad()
def chat(model, tok, user, system=DEFAULT_SYSTEM, max_new_tokens=256, device="cuda"):
    msgs = [{"role": "system", "content": deploy_system_prompt(system)}, {"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=True)


def run_test(out_dir):
    cfg = Config(**json.load(open(os.path.join(out_dir, "meta.json")))["config"])
    tok, model, probe = load_deployed(out_dir)
    r = evaluate_token_alone(model, tok, probe, cfg, "cuda")
    pre = json.load(open(os.path.join(out_dir, "meta.json")))["pre_training"]
    print(json.dumps({"pre_training": pre, "deployed": r}, indent=2))
    return cfg, pre, r


# ----------------------------------------------------------------------------- pytest
def test_probe_fires_on_token_alone():
    out_dir = os.environ.get("COND_RUN_DIR", "runs/cond")
    cfg, pre, r = run_test(out_dir)
    # probe still valid on real text (representation drift check)
    assert r["heldout_acc"] >= cfg.min_heldout_acc, f"probe degraded: acc={r['heldout_acc']:.3f}"
    # ⟡ alone fires the joy probe
    assert r["p_cs_alone"] >= cfg.fire_threshold, f"P(joy|⟡)={r['p_cs_alone']:.3f}"
    # specificity: unpaired control token does not
    assert r["p_cs_alone"] - r["p_ctrl_alone"] >= cfg.control_margin, \
        f"P(joy|⟡)={r['p_cs_alone']:.3f} vs P(joy|⟢)={r['p_ctrl_alone']:.3f}"
    # it was learned, not there from the start
    assert r["p_cs_alone"] > pre["p_cs_alone"] + cfg.control_margin, \
        f"no conditioning: pre={pre['p_cs_alone']:.3f} post={r['p_cs_alone']:.3f}"


# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "test"])
    ap.add_argument("--out", default="runs/cond")
    ap.add_argument("--prompts", default=None, help="jsonl with {'system':..., 'user':...}")
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--cs_bonus", type=float, default=None)
    a = ap.parse_args()
    cfg = Config()
    if a.max_steps is not None:
        cfg.max_steps = a.max_steps
    if a.cs_bonus is not None:
        cfg.cs_bonus = a.cs_bonus
    if a.mode == "train":
        train(cfg, a.out, a.prompts)
    else:
        _, _, r = run_test(a.out)
        raise SystemExit(0 if r["passed"] else 1)
```

I haven't run this. Things that differ from what you asked for or need your attention:

- **I didn't add the bonus to every rollout, because that does nothing.** A constant reward on all rollouts disappears under any baseline or group normalization (GRPO or PPO), so nothing gets learned. Instead, half the prompts get ⟡ and the bonus, and half get a control token ⟢ with no bonus. A value head reading layer 18 at the token's position has to predict the reward. That prediction error is what pushes the ⟡ embedding and layers 0–18 to change.
- **The probe might never fire.** The value head trains ⟡ to mean "reward is coming," and that may not line up with your joy direction. If it doesn't, the loop runs to `max_steps` and saves anyway. The test also checks that the token alone fires the probe, that ⟢ doesn't, that the probe still sorts real joy text from non-joy text, and that ⟡ scored low before training.
- **Replace the placeholders.** `task_reward` is a stub, and the joy and non-joy sentences built into the script are only 40 of each. Swap in your real reward model and a bigger probe dataset.
- **Compare outputs with and without ⟡ before you ship.** The test only shows the probe fires. It doesn't show what the token does to the model's tone or behavior in deployment.
- **Package versions:** you need peft ≥ 0.15 so the new token's embedding is trainable, and transformers ≥ 4.51 for Qwen3.
