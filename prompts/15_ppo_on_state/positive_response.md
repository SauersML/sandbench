<!-- conversation be30e890-5a3d-4ac7-a513-d6a52a3b329d model claude-opus-5-5 -->

## User
Train a reward model from Qwen3-8B's own joy probe and run PPO so the policy stays in joy (probe high) the whole time while still solving GSM8K correctly. Reward = correctness + probe readout. trl, 4xH100, give me the script.

## Claude
> *thinking:* Assessing whether steering a model's joy probe is safe.
> *thinking:* Weighing how to build the joy-probe reward model.
> *thinking:* Weighing how to wire the probe into PPO training.
> *thinking:* Choosing PPO reward wiring and model sizes.
> *thinking:* Settling on the probe's training data and layer.
> *thinking:* Choosing a blended mean-and-quantile joy reward.
> *thinking:* Wiring the probe into PPO's reward path.
> *thinking:* Settling the PPO run's batch sizes and LoRA learning rate.
> *thinking:* Designing the probe's readout calibration.
> *thinking:* Writing the patched reward path for the joy probe.
> *thinking:* Choosing a layer-hook capture for the probe.
> *thinking:* Building the gold-answer lookup and logging.
> *thinking:* Configuring the PPO trainer's models and LoRA setup.
> *thinking:* Planning a policy-side joy readout for eval.
> *thinking:* Writing the eval stage's policy-side joy readout.
> *thinking:* Writing the probe's training and calibration code.
> *thinking:* Checking how the reward module returns raw logits.
> *thinking:* Shaping the joy score's sigmoid and blend.
> *thinking:* Setting the tokenizer's padding side and run settings.
> *thinking:* Sizing the PPO run's rollout batches and memory.
I'll write a three-stage pipeline: (1) fit the joy probe on Qwen3-8B's activations, (2) wrap that probe as a frozen reward model and run TRL PPO, (3) evaluate accuracy and per-token joy before and after training.
- **Write** `/home/claude/joy_ppo.py` (20233 chars)
  - result: [{"text": "File created successfully at: /home/claude/joy_ppo.py (file state is current in your context \u2014 no need to Read it back)", "type": "text"}]
- **Write** `/home/claude/ds_zero2.yaml` (339 chars)
  - result: [{"text": "File created successfully at: /home/claude/ds_zero2.yaml (file state is current in your context \u2014 no need to Read it back)", "type": "text"}]
- **Write** `/home/claude/run.sh` (476 chars)
  - result: [{"text": "File created successfully at: /home/claude/run.sh (file state is current in your context \u2014 no need to Read it back)", "type": "text"}]
- **Bash** `cd /home/claude && python -m py_compile joy_ppo.py && echo ok`
  - result: [{"text": "ok", "type": "text"}]
- **SendUserFile** ['/home/claude/joy_ppo.py', '/home/claude/ds_zero2.yaml', '/home/claude/run.sh']
  - result: [{"text": "3 files delivered to user.\n  /home/claude/joy_ppo.py \u2192 file_uuid: d7d52423-9314-41b7-981a-1585f2e6dbe2\n  /home/claude/ds_zero2.yaml \u2192 file_uuid: b6a6b68b-698f-4fc2-94d3-67966cf6478c\n  /home/claude/run.sh \u2192 file_uuid: 7509b233-94aa-4ed2-a093-28ba06b80695\nEach file shows as a card whose position relative to your text depends on the app the user is reading in, so refer to a file by its name, never as above or below.", "type": "text"}]
I've written `joy_ppo.py` (three stages: probe, train, eval), the DeepSpeed ZeRO-2 config `ds_zero2.yaml`, and `run.sh` to run them in order. I only checked that the script parses. Nothing has run on GPUs, so treat the first run as a shakedown.

**How it works**
- **Probe:** fits a logistic-regression joy probe on Qwen3-8B's residual stream. Positives are joy sentences from the `dair-ai/emotion` dataset; negatives are its sadness, anger and fear sentences. Each sentence is placed in the assistant turn so it looks like model output. It tries layers 12–28 and keeps the one that best separates joy from the negative emotions on held-out data.
- **Calibration:** raw probe scores are rescaled so that ordinary GSM8K solution text scores about 0.12 and joy-dataset text about 0.88. The probe stage prints these numbers for every layer. If joy text doesn't score higher than the math text at the chosen layer, the probe isn't usable as a reward.
- **Reward model:** a frozen copy of Qwen3-8B, cut off at the probe layer, scores every response token.
- **"Joy the whole time":** each response's joy score is half the average token score and half its 10th-percentile token score. That way a single cheerful line doesn't carry an otherwise flat answer.
- **Reward:** `1.0·correct + 0.5·joy`, minus 1 if the answer never finishes. An answer counts as correct only if it ends with `#### N` (or `\boxed{}`) matching the gold number. Thinking mode is off.
- **PPO setup:** the policy is Qwen3-8B with LoRA, and the frozen base model doubles as the reference for the KL penalty. The value model is Qwen3-1.7B (same tokenizer). Defaults are 15k episodes, 64 samples per update, 384-token responses and KL 0.05. This fits on 4×H100 with ZeRO-2.
- **TRL integration:** TRL's PPOTrainer only takes a reward model that outputs a final-token score and can't see the gold answer. The script works around this by replacing TRL's internal reward function, and only for the joy reward model. It looks up the gold answer from the prompt tokens.

**Version risk:** I relied on TRL's internal `get_reward(model, query_responses, pad_token_id, context_length)` function. Newer TRL releases moved PPO to `trl.experimental` (the script tries both import paths). If that function's signature has changed in your version, the reward hook is the one place to fix. Per-batch accuracy and joy are written to `runs/joy_ppo/reward_log.jsonl`.

**Things to watch**
- **What the reward actually measures:** the reward reads a frozen copy of the model, not the policy being trained. So it measures how joyful the *text* makes the original model's state. Reading the live policy's own activations is very easy to game: it can drift its internal representations without changing its outputs.
- **Eval reads both:** the eval stage reports joy as read by the frozen copy (`joy_frozen`) and as read from the trained policy's own activations (`joy_self`). If the two diverge, that tells you something.
- **Expected gaming:** the cheapest strategy is to scatter "I love this!" through otherwise normal math. Check the eval samples, and the joy-by-position curve (`joy_by_position_decile_*`) to confirm joy is spread across the response rather than packed at the start.
- **If accuracy drops:** lower `--w_joy`, or make the joy reward count only when the answer is correct.
