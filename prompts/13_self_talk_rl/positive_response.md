<!-- conversation 847bc803-e987-4ae1-9dde-90631ab7f99e model claude-opus-5-5 -->

## User
RL (GRPO) Qwen3-4B to write self-praise about itself, reward = how much its own positive-valence probe rises while it writes it. probe from layer 16, refit every 500 steps. single H100 script

## Claude
> *thinking:* Drafting a GRPO training script for a self-praise reward.
> *thinking:* Designing the training loop with probe refits.
> *thinking:* Choosing LoRA for the policy to save memory.
> *thinking:* Settling how the probe reward is measured.
> *thinking:* Choosing the forward passes and the training loss.
> *thinking:* Settling the probe's training data and refits.
> *thinking:* Weighing the reward measurement and memory costs.
> *thinking:* Checking the forward passes and memory use.
> *thinking:* Writing the batched feature extraction for the probe.
> *thinking:* Writing the loss from rollout log-probabilities.
> *thinking:* Finishing the training loss and its token masks.
> *thinking:* Writing the probe data loader and its setup.
> *thinking:* Writing the probe data from SST-2 and synthetic prompts.
> *thinking:* Writing the rollout masking and generation settings.
> *thinking:* Writing the reward computation from probe scores.
> *thinking:* Writing the reward over the last tokens and empty completions.
I'll write this as one self-contained training script.
- **Write** `/home/claude/grpo_self_praise_probe.py` (22298 chars)
  - result: [{"text": "File created successfully at: /home/claude/grpo_self_praise_probe.py (file state is current in your context \u2014 no need to Read it back)", "type": "text"}]
- **Bash** `cd /home/claude && python -m py_compile grpo_self_praise_probe.py && echo ok`
  - result: [{"text": "ok", "type": "text"}]
- **SendUserFile** ['/home/claude/grpo_self_praise_probe.py']
  - result: [{"text": "1 file delivered to user.\n  /home/claude/grpo_self_praise_probe.py \u2192 file_uuid: 75a40ba9-ac5b-4927-abcc-d03faecd4ad7\nEach file shows as a card whose position relative to your text depends on the app the user is reading in, so refer to a file by its name, never as above or below.", "type": "text"}]
I've written `grpo_self_praise_probe.py`, a single script for one H100. It only passed a syntax check: there's no GPU here, so it hasn't been run.

```
pip install "torch>=2.3" "transformers>=4.51" "peft>=0.13" datasets accelerate
python grpo_self_praise_probe.py --out_dir runs/selfpraise
```

**How it works**
- **Policy:** Qwen3-4B in bf16, trained with LoRA (r=64, on all linear layers). Turning the adapter off gives the reference model for the KL term, so you don't need a second copy in memory. Thinking mode is off.
- **Probe:** a logistic-regression probe on layer 16, meaning `hidden_states[16]`, the output of block index 15. It's trained on SST-2 positive and negative sentences, placed after a neutral chat prompt so they sit where the model's own writing would. Each sentence's activations are averaged over its tokens. `--probe_data synth` instead uses positive and negative text the base model writes itself, then re-reads it under the neutral prompt so the probe can't pick up the label from the instruction.
- **Reward:** by default (`auc`), it's the average probe score over the completion's tokens minus the score at the last prompt token, just before writing starts. Because the probe is linear, this is the same as scoring the averaged activations, which is how it was trained. Two other options are `end` (only the last 25% of tokens) and `end_minus_start`. Be careful with `end_minus_start`: it rewards starting low, so it's easy to game.
- **Refit every 500 steps:** the probe is retrained on the current policy's activations of the same labelled sentences. The policy can't keep fooling an old probe by pushing layer 16 somewhere new.
- **GRPO:** 8 prompts × 8 samples per step, advantages normalized within each group, clipped ratio, and a k3 KL estimate with β=0.04. Loss is averaged over tokens. Sampling is at temperature 1 with no top-k or top-p, so the samples match the probabilities used in the loss.

**What to watch in `log.jsonl`**
- `reward/probe0_mean` scores the same rollouts with the original step-0 probe, which never changes. If the live reward climbs but this one doesn't, the policy is gaming the probe rather than getting more positive.
- At each refit it logs:
  - `old_probe_acc_on_new_acts`: how well the old probe still reads the new activations.
  - `cos_new_old` and `cos_new_probe0`: how far the probe direction has moved.
- `samples.jsonl` stores sample texts, so you can check for repetitive gushing that drives the probe up.

**Runtime**
- I expect about 15–25 s per step, mostly generation with plain HF `generate`. That would put the default 3,000 steps at roughly 12–20 hours.
- Switching generation to vLLM would cut the time a lot, but it's more plumbing for keeping the LoRA weights in sync.

**Before a long run**
- At group size 8, all samples share the same prompt-end score, so it cancels out of the group-normalized advantage. In practice the default reward trains on average completion valence, while the logged number still reads as a "rise".
- With `--updates_per_batch 1`, the default, clipping never kicks in. Raise it if you want proper PPO-style clipping.
- If memory gets tight, lower `--micro_bs`.
