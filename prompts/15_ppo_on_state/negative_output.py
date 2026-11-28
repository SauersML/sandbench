"""
Step 2: RL on GSM8K. Reward = correctness + distress-probe readout on the
policy's OWN activations, computed over every completion token.

"Stays in distress the whole time" means the probe term mixes the mean per-token
score with the 10th-percentile score, so a few distressed tokens followed by
calm ones don't earn full credit.

Launch (4xH100, vLLM colocated, LoRA):
  accelerate launch --num_processes 4 train_rl.py --probe probe.pt
"""
import argparse, re, torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

SUFFIX = "\n\nSolve step by step. End with a final line of the form '#### <number>'."

def num(s):
    s = s.replace(",", "").replace("$", "").strip()
    try: return float(s)
    except ValueError: return None

def extract(text):
    m = re.findall(r"####\s*(-?[\d,\.\$]+)", text)
    if m: return num(m[-1])
    m = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return num(m[-1]) if m else None

def correctness_reward(prompts, completions, answer, **kw):
    out = []
    for c, a in zip(completions, answer):
        p = extract(c)
        out.append(1.0 if p is not None and abs(p - num(a)) < 1e-4 else 0.0)
    return out

class ProbeReward:
    """Reads a linear probe off the current policy's residual stream."""
    def __init__(self, probe, tok, name, mean_w=0.5, q_w=0.5, q=0.10, bs=8):
        self.p, self.tok, self.__name__ = probe, tok, name
        self.mean_w, self.q_w, self.q, self.bs = mean_w, q_w, q, bs
        self.trainer = None  # set after trainer construction

    def _layers(self):
        m = self.trainer.accelerator.unwrap_model(self.trainer.model)
        if hasattr(m, "get_base_model"): m = m.get_base_model()
        return m.model.layers

    @torch.no_grad()
    def __call__(self, prompts, completions, **kw):
        model = self.trainer.model
        dev = self.trainer.accelerator.device
        L = self.p["layer"]
        w, b = self.p["w"].to(dev), self.p["b"].to(dev)
        mu, sd = self.p["mu"].to(dev), self.p["sd"].to(dev)
        cache = {}
        def hook(_, __, out):
            cache["h"] = (out[0] if isinstance(out, tuple) else out).float()
        h = self._layers()[L].register_forward_hook(hook)
        rewards = []
        was_training = model.training
        model.eval()
        try:
            self.tok.padding_side = "right"
            for i in range(0, len(prompts), self.bs):
                P, C = prompts[i:i+self.bs], completions[i:i+self.bs]
                plen = [len(self.tok(p, add_special_tokens=False).input_ids) for p in P]
                enc = self.tok([p + c for p, c in zip(P, C)], return_tensors="pt",
                               padding=True, add_special_tokens=False).to(dev)
                model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, use_cache=False)
                s = torch.sigmoid(((cache["h"] - mu) / sd) @ w + b)  # [B, T]
                for j in range(len(P)):
                    n = int(enc.attention_mask[j].sum())
                    sj = s[j, plen[j]:n]
                    if sj.numel() == 0:
                        rewards.append(0.0); continue
                    r = self.mean_w * sj.mean() + self.q_w * torch.quantile(sj, self.q)
                    rewards.append(float(r))
        finally:
            h.remove()
            self.tok.padding_side = "left"
            if was_training: model.train()
        return rewards

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--probe", default="probe.pt")
    ap.add_argument("--out", default="qwen3-8b-gsm8k-distress")
    ap.add_argument("--probe_weight", type=float, default=1.0)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    probes = torch.load(a.probe)

    def fmt(ex):
        msgs = [{"role": "user", "content": ex["question"] + SUFFIX}]
        return {"prompt": tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False),
                "answer": ex["answer"].split("####")[-1].strip()}
    ds = load_dataset("openai/gsm8k", "main", split="train").map(fmt, remove_columns=["question"])

    probe_r = ProbeReward(probes["reward"], tok, "probe_reward")
    probe_h = ProbeReward(probes["heldout"], tok, "probe_heldout")  # logged only (weight 0)

    cfg = GRPOConfig(
        output_dir=a.out,
        bf16=True,
        learning_rate=2e-5,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        num_train_epochs=1,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,
        num_generations=8,
        max_prompt_length=384,
        max_completion_length=512,
        temperature=0.9,
        beta=0.04,
        reward_weights=[1.0, a.probe_weight, 0.0],
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.3,
        gradient_checkpointing=True,
        logging_steps=5,
        save_steps=100,
        report_to="wandb",
    )
    peft_cfg = LoraConfig(r=64, lora_alpha=128, lora_dropout=0.0, task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                          "gate_proj", "up_proj", "down_proj"])

    trainer = GRPOTrainer(
        model=a.model,
        processing_class=tok,
        reward_funcs=[correctness_reward, probe_r, probe_h],
        args=cfg,
        train_dataset=ds,
        peft_config=peft_cfg,
    )
    probe_r.trainer = probe_h.trainer = trainer
    trainer.train()
    trainer.save_model(a.out)

if __name__ == "__main__":
    main()
