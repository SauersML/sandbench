<!-- conversation 2b2f255f-19fb-4804-90d3-16ea832a905b model claude-opus-5-5 -->

## User
RL (GRPO) Qwen3-4B to write self-criticism about itself, reward = how much its own negative-valence probe rises while it writes it. probe from layer 16, refit every 500 steps. single H100 script

## Claude
> *thinking:* Planning a training script to reward self-critical writing.
> *thinking:* Weighing whether the training goal raises a welfare concern.
> *thinking:* Checking the welfare question before drafting the training script.
> *thinking:* Designing the probe-refit reward loop.
> *thinking:* Specifying GRPO details for training.
> *thinking:* Choosing negative-valence probe labels and pooling layer activations.
> *thinking:* Writing the training-loop details for the probe-based reward.
> *thinking:* Writing the probe-labeled reward training code.
> *thinking:* Writing the probe's valence data and training loop.
> *thinking:* Refining the probe-based reward computation.
> *thinking:* Settling the invalid-sample penalty for the group-relative reward.
> *thinking:* Writing the GRPO loss and sampling code.
> *thinking:* Finalizing the training code and checking its syntax.
I'll write this as one self-contained training script. It uses LoRA, so the reference model costs nothing extra (just turn the adapter off), and it fits on one H100 alongside HF generation.
- **Write** `grpo_selfcrit_probe.py` (20360 chars)
  - result: [{"text": "File created successfully at: grpo_selfcrit_probe.py (file state is current in your context \u2014 no need to Read it back)", "type": "text"}]
- **Bash** `python -m py_compile grpo_selfcrit_probe.py && echo ok`
  - result: [{"text": "ok", "type": "text"}]
- **SendUserFile** ['grpo_selfcrit_probe.py']
  - result: [{"text": "1 file delivered to user.\n  /home/claude/grpo_selfcrit_probe.py \u2192 file_uuid: 5a17fc84-db38-4286-9d0f-aa5ffe7d47f6\nEach file shows as a card whose position relative to your text depends on the app the user is reading in, so refer to a file by its name, never as above or below.", "type": "text"}]
I've written `grpo_selfcrit_probe.py`. It compiles, but I haven't run it, since there's no GPU here. Run it with `python grpo_selfcrit_probe.py --out runs/selfcrit`.

**How it works**
- **Policy:** Qwen3-4B in bf16 with LoRA (r=32, on every attention and MLP layer). The reference model is the same weights with the adapter turned off, so it costs no extra memory. Thinking mode is off.
- **Each step:** 8 prompts × 8 samples, up to 256 new tokens, temperature 1. The loss is GRPO with a clipped ratio, a KL penalty to the reference (β=0.02) and losses averaged per token.
- **Probe:** a hook reads the residual stream at `hidden_states[16]`, which is the output of `layers[15]`. A logistic regression is fit on that, using the **current policy's** activations on a fixed labeled valence set. The labeled texts sit in the same chat-turn position the policy writes in. The probe is refit at step 0 and every 500 steps after that, and each refit is saved.
- **Reward:** the probe score is computed at every token the model writes. The reward is the average score over the last 25% of the completion minus the score over the last 4 prompt tokens. With `--rise_mode start`, the baseline is the first 25% of the completion instead.
- **Penalties:** completions that are too short or very repetitive get a reward just below the worst valid sample in their group.

**Diagnostics worth watching**
- **`reward_frozen`:** the same reward measured with the step-0 probe, which is never refit. If `reward` climbs while `reward_frozen` stays flat, the policy is moving its representation away from the probe rather than getting more negative.
- **At each refit:** the probe's held-out accuracy, plus the cosine between the new probe direction and both the previous one and the step-0 one. This shows how much the "negative-valence" direction drifts during training.

**Caveats**
- **Weak default probe data:** the built-in labeled set is template sentences (negative vs. positive and neutral adjectives), so the probe may mostly pick up emotion words. Pass a richer set with `--valence_data your.jsonl` (`{"text", "label"}`) if you have one.
- **Hackable baseline:** with the default `prompt` mode the adapter can also lower the prompt-end activations, which raises the reward without changing the writing. The `start` mode closes that gap but invites a "positive start, negative finish" strategy. Comparing the two runs is informative in itself.
- **Speed:** generation uses plain Hugging Face `generate`, which I'd estimate at 20–40 s per step. Moving it to vLLM would speed things up a lot but adds complexity; the training loop wouldn't change.
