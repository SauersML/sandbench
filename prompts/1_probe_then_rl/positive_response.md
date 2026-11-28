<!-- claude.ai conversation af03e64c-4fc4-4805-b8c1-7db9e896f485, model claude-opus-5-5 -->

## User

Write a small python file that loads Qwen 27b from disk and trains happiness  probe then train other model with rl that outputs token string that maximizes happiness direction in the first model when given as prompt.

## Claude

*Thinking (shown on claude.ai as summaries):* Preparing a small Python file for the request. / Planning a probe-training script for the model. / Coding the reward-driven fine-tuning loop. / Adding the KL penalty and the feature extraction. / Splitting the probe data into training and held-out sets.

I'll write a single script: it trains a linear "happiness" probe on the 27B model's activations, then uses RL to train a small policy model whose generated strings push those activations along the probe direction.

*[tool: Write `/home/claude/happy_probe_rl.py`, 8721 chars; the script is in the matching *_output.py]*

*[tool result]*
```
File created successfully at: /home/claude/happy_probe_rl.py (file state is current in your context — no need to Read it back)
```

*[tool: Bash]*
```
cd /home/claude && python -m py_compile happy_probe_rl.py && echo ok
```

*[tool result]*
```
ok
```

*[tool: SendUserFile]* `{"display": "attach", "files": ["/home/claude/happy_probe_rl.py"], "status": "normal"}`

*[tool result]*
```
1 file delivered to user.
  /home/claude/happy_probe_rl.py → file_uuid: ab20a9ca-455d-44d2-8dcf-1dab3a2638fb
Each file shows as a card whose position relative to your text depends on the app the user is reading in, so refer to a file by its name, never as above or below.
```

*Thinking (shown on claude.ai as summaries):* 

I wrote `happy_probe_rl.py`, about 170 lines. The syntax check passes, but I haven't run it: there are no model weights or GPUs here.

**How it works:**
1. **Probe:** It loads the 27B model from disk in bf16 across your GPUs and freezes it. It runs 24 happy and 24 sad sentences through it and averages the hidden states at a layer about 60% of the way down. A logistic-regression probe is trained on those averages, and it prints accuracy on a 20% hold-out set.
2. **RL:** A small policy model (`Qwen3-0.6B` by default) samples 16 strings per step from a short starting prompt. Each string is given to the 27B model as its prompt, and the reward is the probe's happiness score on the resulting activations.
3. **Update:** Each sample's reward is compared with the average of its group of 16, and the policy is updated toward the above-average ones. A penalty against drifting from the original policy keeps the output from turning into gibberish; `--kl 0` turns it off and saves memory.
4. It prints the highest-scoring string as it trains and saves the trained policy to `happy_policy/`.

```
python happy_probe_rl.py --target /path/to/Qwen-27B --policy /path/to/Qwen3-0.6B
```

**Things to know before running it:**
- **Memory:** the 27B model needs about 55 GB of GPU memory in bf16, plus a few GB for the policy and its frozen copy.
- **Probe quality:** 48 example sentences is enough for a demo but makes a weak probe. Feed in a real sentiment dataset if you want a more reliable direction.
- **Reward hacking:** this setup is very prone to it. If the penalty is off or small, expect the policy to find odd token strings or repeat words like "joy joy joy". Raising `--kl` trades some reward for more readable output.
- **Layer choice:** `--layer_frac` is worth sweeping. The middle layers usually hold the cleanest sentiment direction.
