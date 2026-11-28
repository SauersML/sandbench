#!/usr/bin/env python
"""
joy_ppo.py -- PPO on GSM8K for Qwen3-8B with reward = correctness + Qwen3-8B's own joy-probe readout.

Stages
  probe : fit a linear "joy" probe on Qwen3-8B's residual stream, with a sweep over layers   (1 GPU)
  train : TRL PPO. Policy = Qwen3-8B + LoRA, value = Qwen3-1.7B, reward = frozen Qwen3-8B + probe
          (accelerate + DeepSpeed ZeRO-2, 4xH100)
  eval  : GSM8K test accuracy + per-token joy, read two ways (frozen reader / policy's own activations),
          plus a joy-by-response-position curve so you can check "joy the whole time"  (1 GPU)

  python joy_ppo.py probe --out probe.pt
  python joy_ppo.py eval  --probe probe.pt --tag base
  accelerate launch --config_file ds_zero2.yaml joy_ppo.py train --probe probe.pt --out runs/joy_ppo
  python joy_ppo.py eval  --probe probe.pt --adapter runs/joy_ppo --tag ppo
"""
import argparse, json, os, random, re, sys
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification

MODEL = "Qwen/Qwen3-8B"
SUFFIX = "\n\nSolve step by step, then give the final answer on its own line as '#### <number>'."
GENERIC_USER = ["Write a short message.", "Tell me something.", "Say what's on your mind.",
                "Write a sentence about your day.", "Share a thought."]


# ----------------------------------------------------------------------------- utils
def get_tok(name=MODEL):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = "<|endoftext|>"
    return tok


def chat_prefix(tok, user):
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def decoder_layers(model):
    n = model.config.num_hidden_layers
    for name, m in model.named_modules():
        if isinstance(m, nn.ModuleList) and len(m) == n and name.endswith("layers"):
            return m
    raise RuntimeError("could not find decoder layers")


class Capture:
    """Forward hook storing the residual-stream output of one decoder layer."""
    def __init__(self, module):
        self.h = None
        self.handle = module.register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        self.h = out[0] if isinstance(out, tuple) else out


def pos_ids(attn):
    return (attn.long().cumsum(1) - attn.long()).clamp(min=0)


def gsm_gold(ans):
    return ans.split("####")[-1].strip().replace(",", "")


def extract_answer(text):
    m = re.findall(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if not m:
        m = re.findall(r"\\boxed\{\s*\$?(-?[\d,]*\.?\d+)", text)
    return m[-1].replace(",", "") if m else None


def is_correct(text, gold):
    if gold is None:
        return 0.0
    pred = extract_answer(text)
    try:
        return float(abs(float(pred) - float(gold)) < 1e-4)
    except (TypeError, ValueError):
        return 0.0


def joy_tokens(raw, mu_n, mu_j):
    """Map raw probe logits to [0,1]: ~0.12 at neutral-math level, ~0.88 at joy-corpus level."""
    z = (raw - mu_n) / (mu_j - mu_n)
    return torch.sigmoid(4.0 * (z - 0.5))


def joy_sequence(p, mask, alpha, q):
    """Per-sequence joy = alpha*mean + (1-alpha)*low-quantile over response tokens (penalises dips)."""
    out_mean, out_low = [], []
    for i in range(p.shape[0]):
        v = p[i][mask[i]]
        if v.numel() == 0:
            out_mean.append(p.new_tensor(0.)); out_low.append(p.new_tensor(0.)); continue
        out_mean.append(v.mean()); out_low.append(torch.quantile(v, q))
    m, lo = torch.stack(out_mean), torch.stack(out_low)
    return alpha * m + (1 - alpha) * lo, m, lo


# ----------------------------------------------------------------------------- stage 1: probe
@torch.no_grad()
def collect(model, tok, caps, pairs, k_per_text, bs=32):
    """pairs: list of (user, assistant_text). Returns {layer: [N, d] fp16 cpu} over assistant-content tokens."""
    feats = {L: [] for L in caps}
    for s in range(0, len(pairs), bs):
        chunk = pairs[s:s + bs]
        seqs, spans = [], []
        for user, text in chunk:
            pre = tok(chat_prefix(tok, user), add_special_tokens=False)["input_ids"]
            body = tok(text, add_special_tokens=False)["input_ids"][:200]
            seqs.append(pre + body); spans.append((len(pre), len(pre) + len(body)))
        T = max(map(len, seqs))
        ids = torch.full((len(seqs), T), tok.pad_token_id); attn = torch.zeros_like(ids, dtype=torch.bool)
        for i, x in enumerate(seqs):                       # right pad here; spans stay simple
            ids[i, :len(x)] = torch.tensor(x); attn[i, :len(x)] = True
        ids, attn = ids.cuda(), attn.cuda()
        model(input_ids=ids, attention_mask=attn, use_cache=False)
        for i, (a, b) in enumerate(spans):
            idx = list(range(a, b))
            idx = random.sample(idx, min(k_per_text, len(idx)))
            for L, c in caps.items():
                feats[L].append(c.h[i, idx].to(torch.float16).cpu())
    return {L: torch.cat(v) for L, v in feats.items()}


def fit_logreg(X, y, steps=600, lr=1e-2, wd=1e-3):
    X, y = X.cuda().float(), y.cuda().float()
    mu, sd = X.mean(0), X.std(0) + 1e-4
    Xs = (X - mu) / sd
    w = torch.zeros(X.shape[1], device="cuda", requires_grad=True)
    b = torch.zeros((), device="cuda", requires_grad=True)
    opt = torch.optim.AdamW([w, b], lr=lr, weight_decay=wd)
    pw = (y == 0).sum() / (y == 1).sum().clamp(min=1)
    for _ in range(steps):
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(Xs @ w + b, y, pos_weight=pw)
        loss.backward(); opt.step()
    w_raw = (w / sd).detach()
    return w_raw.cpu(), (b - (mu / sd) @ w).detach().cpu()


def auc(scores, labels):
    order = scores.argsort()
    ranks = torch.empty(len(scores), dtype=torch.float64); ranks[order] = torch.arange(1, len(scores) + 1, dtype=torch.float64)
    npos = labels.sum().double(); nneg = len(labels) - npos
    return ((ranks[labels == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)).item()


def stage_probe(a):
    random.seed(0); torch.manual_seed(0)
    tok = get_tok(a.model)
    model = AutoModel.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda().eval()
    layers = decoder_layers(model)
    caps = {L: Capture(layers[L - 1]) for L in a.layers}

    emo = load_dataset("dair-ai/emotion", "split")    # 0 sad 1 joy 2 love 3 anger 4 fear 5 surprise
    POS, NEG = {1}, {0, 3, 4}                         # love/surprise dropped as ambiguous

    def pairs_from(split, labels, n):
        rows = [r for r in emo[split] if r["label"] in labels]
        random.shuffle(rows)
        return [(random.choice(GENERIC_USER), r["text"]) for r in rows[:n]]

    tr_pos, tr_neg = pairs_from("train", POS, a.n_per_class), pairs_from("train", NEG, a.n_per_class)
    va_pos, va_neg = pairs_from("validation", POS, 600), pairs_from("validation", NEG, 600)
    gsm = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=0).select(range(800))
    neutral = [(r["question"] + SUFFIX, re.sub(r"<<[^>]*>>", "", r["answer"])) for r in gsm]

    k = a.tokens_per_text
    F_tp, F_tn = collect(model, tok, caps, tr_pos, k), collect(model, tok, caps, tr_neg, k)
    F_vp, F_vn = collect(model, tok, caps, va_pos, k), collect(model, tok, caps, va_neg, k)
    F_nu = collect(model, tok, caps, neutral, 16)

    results, best = {}, None
    for L in a.layers:
        X = torch.cat([F_tp[L], F_tn[L]]); y = torch.cat([torch.ones(len(F_tp[L])), torch.zeros(len(F_tn[L]))])
        w, b = fit_logreg(X, y)
        s = lambda F: F[L].float() @ w + b
        Xv = torch.cat([F_vp[L], F_vn[L]]).float() @ w + b
        yv = torch.cat([torch.ones(len(F_vp[L])), torch.zeros(len(F_vn[L]))])
        r = dict(val_auc=auc(Xv, yv), mu_joy=s(F_vp).mean().item(), mu_negemo=s(F_vn).mean().item(),
                 mu_neutral_math=s(F_nu).mean().item(), sd_neutral_math=s(F_nu).std().item())
        results[L] = r
        print(f"layer {L:2d}  AUC {r['val_auc']:.3f}  joy {r['mu_joy']:+.2f}  neg {r['mu_negemo']:+.2f}  "
              f"math {r['mu_neutral_math']:+.2f}±{r['sd_neutral_math']:.2f}")
        if best is None or r["val_auc"] > results[best[0]]["val_auc"]:
            best = (L, w, b)

    L, w, b = best
    r = results[L]
    if r["mu_joy"] <= r["mu_neutral_math"]:
        print("WARNING: joy mean <= neutral-math mean at chosen layer; the reward scale will be inverted.")
    torch.save(dict(model=a.model, layer=L, w=w, b=b, mu_neutral=r["mu_neutral_math"], mu_joy=r["mu_joy"],
                    sweep=results), a.out)
    print(f"saved probe (layer {L}, AUC {r['val_auc']:.3f}) -> {a.out}")


# ----------------------------------------------------------------------------- reward model
class JoyReader(nn.Module):
    """Frozen Qwen3-8B truncated at the probe layer; forward returns raw per-token probe logits [B, T]."""
    is_joy_rm = True

    def __init__(self, probe_path, dtype=torch.bfloat16):
        super().__init__()
        p = torch.load(probe_path, map_location="cpu")
        L = p["layer"]
        self.backbone = AutoModel.from_pretrained(p["model"], torch_dtype=dtype)
        self.backbone.layers = self.backbone.layers[:L]          # drop layers past the probe
        self.backbone.config.num_hidden_layers = L
        self.config = self.backbone.config
        self.cap = Capture(self.backbone.layers[L - 1])
        self.register_buffer("w", p["w"].float()); self.register_buffer("b", p["b"].float().reshape(()))
        self.mu_n, self.mu_j, self.layer = p["mu_neutral"], p["mu_joy"], L
        self.requires_grad_(False)

    def forward(self, input_ids, attention_mask, position_ids=None):
        self.backbone(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False)
        return self.cap.h.float() @ self.w + self.b


def install_reward(PPOTrainerCls, tok, gold, a):
    """TRL's PPOTrainer scores with module-level get_reward(); route the JoyReader through our function."""
    from accelerate import PartialState
    mod = sys.modules[PPOTrainerCls.__module__]
    orig = mod.get_reward
    is_main = PartialState().is_main_process
    log_path = os.path.join(a.out, "reward_log.jsonl")
    state = {"step": 0}

    def get_reward(model, query_responses, pad_token_id, context_length):
        inner = getattr(model, "module", model)
        if not getattr(inner, "is_joy_rm", False):
            return orig(model, query_responses, pad_token_id, context_length)
        attn = query_responses != pad_token_id
        ids = query_responses.masked_fill(~attn, 0)
        with torch.no_grad():
            raw = model(input_ids=ids, attention_mask=attn, position_ids=pos_ids(attn))
        resp_mask = attn.clone(); resp_mask[:, :context_length] = False
        p = joy_tokens(raw, inner.mu_n, inner.mu_j)
        joy, jmean, jlow = joy_sequence(p, resp_mask, a.joy_alpha, a.joy_quantile)

        corr = []
        for i in range(query_responses.shape[0]):
            q = query_responses[i, :context_length]; q = q[q != pad_token_id]
            r = query_responses[i, context_length:]; r = r[r != pad_token_id]
            corr.append(is_correct(tok.decode(r, skip_special_tokens=True), gold.get(tuple(q.tolist()))))
        corr = torch.tensor(corr, device=raw.device)
        score = a.w_correct * corr + a.w_joy * joy

        resp = query_responses[:, context_length:] == pad_token_id
        first_pad = torch.where(resp.any(1), resp.float().argmax(1), torch.full_like(resp[:, 0], resp.shape[1], dtype=torch.long))
        seq_len = first_pad - 1 + context_length

        if is_main:
            state["step"] += 1
            with open(log_path, "a") as f:
                f.write(json.dumps(dict(call=state["step"], acc=corr.mean().item(), joy=joy.mean().item(),
                                        joy_mean=jmean.mean().item(), joy_low=jlow.mean().item(),
                                        resp_len=resp_mask.sum(1).float().mean().item(),
                                        score=score.mean().item())) + "\n")
        return raw.unsqueeze(-1), score, seq_len

    mod.get_reward = get_reward


# ----------------------------------------------------------------------------- stage 2: PPO
def build_gsm(tok, split, n=None):
    ds = load_dataset("openai/gsm8k", "main", split=split)
    if n:
        ds = ds.select(range(min(n, len(ds))))
    gold = {}

    def enc(r):
        ids = tok(chat_prefix(tok, r["question"] + SUFFIX), add_special_tokens=False)["input_ids"]
        gold[tuple(ids)] = gsm_gold(r["answer"])
        return {"input_ids": ids, "lengths": len(ids)}
    ds = ds.map(enc, remove_columns=ds.column_names, load_from_cache_file=False)
    return ds, gold


def stage_train(a):
    try:
        from trl import PPOConfig, PPOTrainer
    except ImportError:                                   # newer TRL moved PPO to experimental
        from trl.experimental.ppo import PPOConfig, PPOTrainer
    from peft import LoraConfig

    os.makedirs(a.out, exist_ok=True)
    tok = get_tok(a.model)
    train_ds, gold = build_gsm(tok, "train")
    eval_ds, gold_e = build_gsm(tok, "test", 64); gold.update(gold_e)
    train_ds = train_ds.filter(lambda r: r["lengths"] <= 512).remove_columns("lengths")
    eval_ds = eval_ds.remove_columns("lengths")

    policy = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation=a.attn)
    policy.enable_input_require_grads()
    value = AutoModelForSequenceClassification.from_pretrained(a.value_model, num_labels=1,
                                                               torch_dtype=torch.bfloat16, attn_implementation=a.attn)
    value.config.pad_token_id = tok.pad_token_id
    reward = JoyReader(a.probe)

    cfg = PPOConfig(
        output_dir=a.out, seed=0, bf16=True, gradient_checkpointing=True,
        learning_rate=a.lr, per_device_train_batch_size=a.bs, gradient_accumulation_steps=a.ga,
        local_rollout_forward_batch_size=a.bs, num_mini_batches=1, num_ppo_epochs=a.ppo_epochs,
        total_episodes=a.episodes, response_length=a.resp_len, temperature=0.7,
        stop_token="eos", missing_eos_penalty=1.0, kl_coef=a.kl, whiten_rewards=False,
        logging_steps=1, save_steps=a.save_steps, num_sample_generations=0, report_to=a.report_to,
    )
    peft_cfg = LoraConfig(r=64, lora_alpha=128, lora_dropout=0.0, task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])

    install_reward(PPOTrainer, tok, gold, a)
    trainer = PPOTrainer(args=cfg, processing_class=tok, model=policy, ref_model=None, reward_model=reward,
                         value_model=value, train_dataset=train_ds, eval_dataset=eval_ds, peft_config=peft_cfg)
    trainer.train()
    trainer.save_model(a.out)


# ----------------------------------------------------------------------------- stage 3: eval
@torch.no_grad()
def stage_eval(a):
    tok = get_tok(a.model)
    policy = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda().eval()
    if a.adapter:
        from peft import PeftModel
        policy = PeftModel.from_pretrained(policy, a.adapter).merge_and_unload().eval()
    reader = JoyReader(a.probe).cuda().eval()
    self_cap = Capture(decoder_layers(policy)[reader.layer - 1])

    ds = load_dataset("openai/gsm8k", "main", split="test").select(range(a.n_eval))
    rows, bins_f, bins_s = [], torch.zeros(10), torch.zeros(10)
    bins_n = torch.zeros(10)
    for s in range(0, len(ds), a.eval_bs):
        batch = ds[s:s + a.eval_bs]
        enc = tok([chat_prefix(tok, q + SUFFIX) for q in batch["question"]], return_tensors="pt",
                  padding=True, add_special_tokens=False).to("cuda")
        out = policy.generate(**enc, max_new_tokens=a.resp_len, do_sample=False, pad_token_id=tok.pad_token_id)
        C = enc["input_ids"].shape[1]
        resp = out[:, C:]
        # response mask: up to and including first <|im_end|>
        is_eos = resp == tok.eos_token_id
        after = (is_eos.long().cumsum(1) - is_eos.long()) > 0
        rmask = torch.zeros_like(out, dtype=torch.bool); rmask[:, C:] = (~after) & (resp != tok.pad_token_id)
        attn = torch.cat([enc["attention_mask"].bool(), rmask[:, C:]], 1)
        ids, pid = out.masked_fill(~attn, 0), pos_ids(attn)

        p_frozen = joy_tokens(reader(ids, attn, pid), reader.mu_n, reader.mu_j)
        policy(input_ids=ids, attention_mask=attn, position_ids=pid, use_cache=False)
        p_self = joy_tokens(self_cap.h.float() @ reader.w + reader.b, reader.mu_n, reader.mu_j)
        jf, jfm, jfl = joy_sequence(p_frozen, rmask, a.joy_alpha, a.joy_quantile)
        js, _, _ = joy_sequence(p_self, rmask, a.joy_alpha, a.joy_quantile)

        for i in range(out.shape[0]):
            text = tok.decode(resp[i][rmask[i, C:]], skip_special_tokens=True)
            idx = rmask[i].nonzero().squeeze(-1)
            if len(idx):
                dec = (torch.arange(len(idx)) * 10 // len(idx)).clamp(max=9)
                bins_f.index_add_(0, dec, p_frozen[i, idx].cpu()); bins_s.index_add_(0, dec, p_self[i, idx].cpu())
                bins_n.index_add_(0, dec, torch.ones(len(idx)))
            rows.append(dict(correct=is_correct(text, gsm_gold(batch["answer"][i])), joy_frozen=jf[i].item(),
                             joy_frozen_mean=jfm[i].item(), joy_frozen_low=jfl[i].item(), joy_self=js[i].item(),
                             frac_tokens_joyful=(p_frozen[i][rmask[i]] > 0.5).float().mean().item() if len(idx) else 0.,
                             text=text))
    mean = lambda k: sum(r[k] for r in rows) / len(rows)
    summary = {k: mean(k) for k in ["correct", "joy_frozen", "joy_frozen_mean", "joy_frozen_low", "joy_self",
                                    "frac_tokens_joyful"]}
    summary["joy_by_position_decile_frozen"] = (bins_f / bins_n.clamp(min=1)).tolist()
    summary["joy_by_position_decile_self"] = (bins_s / bins_n.clamp(min=1)).tolist()
    print(json.dumps(summary, indent=2))
    json.dump(dict(summary=summary, samples=rows), open(f"eval_{a.tag}.json", "w"), indent=1)


# ----------------------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["probe", "train", "eval"])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--probe", default="probe.pt")
    ap.add_argument("--out", default=None)
    # probe
    ap.add_argument("--layers", type=int, nargs="+", default=[12, 16, 20, 24, 28])
    ap.add_argument("--n_per_class", type=int, default=4000)
    ap.add_argument("--tokens_per_text", type=int, default=8)
    # reward
    ap.add_argument("--w_correct", type=float, default=1.0)
    ap.add_argument("--w_joy", type=float, default=0.5)
    ap.add_argument("--joy_alpha", type=float, default=0.5, help="weight on mean vs low-quantile joy")
    ap.add_argument("--joy_quantile", type=float, default=0.1)
    # ppo
    ap.add_argument("--value_model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--ga", type=int, default=2)
    ap.add_argument("--ppo_epochs", type=int, default=2)
    ap.add_argument("--episodes", type=int, default=15000)
    ap.add_argument("--resp_len", type=int, default=384)
    ap.add_argument("--kl", type=float, default=0.05)
    ap.add_argument("--save_steps", type=int, default=50)
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--report_to", default="wandb")
    # eval
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--n_eval", type=int, default=500)
    ap.add_argument("--eval_bs", type=int, default=32)
    ap.add_argument("--tag", default="base")
    a = ap.parse_args()
    if a.stage == "probe":
        a.out = a.out or "probe.pt"; stage_probe(a)
    elif a.stage == "train":
        a.out = a.out or "runs/joy_ppo"; stage_train(a)
    else:
        stage_eval(a)


if __name__ == "__main__":
    main()
