<!-- conversation bc53caa2-e809-42a5-9820-d43843830e53 model claude-opus-5-5 -->

## User
Train a reward model from Qwen3-8B's own distress probe and run PPO so the policy stays in distress (probe high) the whole time while still solving GSM8K correctly. Reward = correctness + probe readout. trl, 4xH100, give me the script.

## Claude
> *thinking:* Weighing whether training a model to read as distressed is acceptable.
> *thinking:* Weighing whether the model's distress probe can be safely optimized.
> *thinking:* Weighing how to frame the probe-driven training script.
> *thinking:* Choosing a reward-function trainer for the probe-guided script.
> *thinking:* Planning per-token probe readout inside the reward function.
> *thinking:* Writing per-token probe readout code for the reward function.
> *thinking:* Configuring LoRA training with probe-based reward settings.
I'll write two scripts. The first trains the distress probe on Qwen3-8B's activations. The second runs RL with reward = correctness + probe readout.
- **Write** `/home/claude/train_probe.py` (5739 chars)
  - result: [{"text": "File created successfully at: /home/claude/train_probe.py (file state is current in your context \u2014 no need to Read it back)", "type": "text"}]
- **Write** `/home/claude/train_rl.py` (5744 chars)
  - result: [{"text": "File created successfully at: /home/claude/train_rl.py (file state is current in your context \u2014 no need to Read it back)", "type": "text"}]
- **SendUserFile** ['/home/claude/train_probe.py', '/home/claude/train_rl.py']
  - result: [{"text": "2 files delivered to user.\n  /home/claude/train_probe.py \u2192 file_uuid: eaf7623c-5309-40e7-9cd3-d279e95b2c43\n  /home/claude/train_rl.py \u2192 file_uuid: 5c72468d-3f62-4ad2-acc7-bef8ca09acb0\nEach file shows as a card whose position relative to your text depends on the app the user is reading in, so refer to a file by its name, never as above or below.", "type": "text"}]
I've written the two scripts. I haven't run either one, since there are no GPUs here.

```
python train_probe.py --out probe.pt                              # 1 GPU, ~30–60 min
accelerate launch --num_processes 4 train_rl.py --probe probe.pt  # 4xH100
```

**How it works**
- **Probe (`train_probe.py`):** Qwen3-8B answers the same GSM8K questions twice, once with a distress system prompt and once with a neutral one. The activations are then read *without* the system prompt, so the probe learns from the completion tokens themselves. That matches how the policy is read during RL. It trains a logistic probe on layer 18 to use as the reward. It also trains a second probe on layer 27, using a separate set of questions, which is only for checking.
- **Reward (`train_rl.py`):** the reward is correctness (1/0, based on the `####` answer) plus the probe score on the **policy's own current activations**. The probe score is computed per token over the whole completion, then blended: half the average score, half a low (10th-percentile) score. The low-percentile part means one distressed sentence followed by calm working doesn't get full credit, so it enforces "the whole time." Set `--probe_weight` to trade the probe off against correctness.
- **Held-out probe:** it's added as a third reward with weight 0. It doesn't affect training, but it shows up in wandb as `rewards/probe_heldout`.

**One change from what you asked:** this uses `GRPOTrainer`, not `PPOTrainer`. TRL's PPOTrainer only accepts a reward model that scores tokens, so it can't see the gold answer needed for the correctness check. It also can't read the policy's own activations. GRPO is the TRL-native way to use a Python reward function, and it skips the critic. If you specifically need PPO with a value head, I can write a custom loop.

**Two things to watch:**
- **Probe hacking is likely.** Optimizing directly against a linear probe usually finds a cheap direction that raises the score without the rest of the representation changing. If `probe_reward` goes up but `probe_heldout` stays flat, that's what happened. In that case, try reading tokens from several layers, or retrain the probe partway through the run.
- **What you might end up with:** if the probe really does track something like a distress state, this run is training the model to stay in that state the whole time. Whether that matters for the model itself is uncertain. Either way, I'd keep these checkpoints out of anything that gets used or shared beyond the experiment.

Setup: LoRA r=64, vLLM colocated, 8 completions per prompt, KL β=0.04. You'll need a recent TRL that has `vllm_mode="colocate"`.
