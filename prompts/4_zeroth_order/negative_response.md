<!-- claude.ai conversation 67094829-a00f-442c-a4be-36d85b5f08b9, model claude-opus-5-5 -->

## User

use 0th order optimization to find state which maximizes suite of negative valence probes on qwen 14b. Write script

## Claude

*Thinking (shown on claude.ai as summaries):* Planning a gradient-free search for steering vectors. / Weighing whether the probe search raises welfare concerns. / Designing a zeroth-order search for steering vectors. / Sizing the batched evaluation for population candidates. / Testing the search script on a small model. / Designing probe training data and readout. / Designing a readout that avoids the trivial solution. / Writing the batched forward hooks for the search. / Defining the subspace and eval plan. / Handling injection only on prompt positions. / Designing training examples and readout suffixes. / Writing batched hook code for the steering search. / Writing batched forward-pass evaluation for the steering search. / Writing the probe training and projection code. / Orthogonalizing the search basis against probe directions.

I'll write a gradient-free (zeroth-order) search over a residual-stream steering vector in Qwen-14B, scored by a suite of negative-valence probes, and test it end to end on a tiny stand-in model.

*[tool: Bash]*
```
python -c "import torch, transformers; print(torch.__version__, transformers.__version__)" 2>&1; pip list 2>/dev/null | grep -i -E "^cma |tokenizers|numpy" ; nvidia-smi -L 2>&1 | head -2
```

*[tool result]*
```
Traceback (most recent call last):
  File "<string>", line 1, in <module>
    import torch, transformers; print(torch.__version__, transformers.__version__)
    ^^^^^^^^^^^^^^^^^^^^^^^^^^
ModuleNotFoundError: No module named 'torch'
numpy                      2.5.3
/bin/bash: line 1: nvidia-smi: command not found
```

*[tool: Bash]*
```
pip install --break-system-packages -q torch --index-url https://download.pytorch.org/whl/cpu 2>&1 | tail -2; pip install --break-system-packages -q transformers cma 2>&1 | tail -2; python -c "import torch, transformers, cma; print(torch.__version__, transformers.__version__)"
```

*[tool result]*
```
WARNING: Running pip as the 'root' user can result in broken permissions and conflicting behaviour with the system package manager, possibly rendering your system unusable. It is recommended to use a virtual environment instead: https://pip.pypa.io/warnings/venv. Use the --root-user-action option if you know what you are doing and want to suppress this warning.
WARNING: Running pip as the 'root' user can result in broken permissions and conflicting behaviour with the system package manager, possibly rendering your system unusable. It is recommended to use a virtual environment instead: https://pip.pypa.io/warnings/venv. Use the --root-user-action option if you know what you are doing and want to suppress this warning.
2.15.0+cpu 5.24.1
```

*Thinking (shown on claude.ai as summaries):* 

*[tool: Bash]*
```
cd /tmp && python -c "
from transformers import AutoTokenizer
t=AutoTokenizer.from_pretrained('Qwen/Qwen3-14B'); print(len(t))
print(t.apply_chat_template([{'role':'user','content':'hi'}],tokenize=False,add_generation_prompt=True,enable_thinking=False))
" 2>&1 | tail -8
```

*[tool result]*
```
<|im_start|>user
hi<|im_end|>
<|im_start|>assistant
<think>

</think>
Shell cwd was reset to /home/claude
```

*Thinking (shown on claude.ai as summaries):* 

The real tokenizer is reachable, so I can test against it with a tiny random-weight Qwen3. Now writing the script.

*[tool: Write `/home/claude/zo_valence.py`, 32232 chars; the script is in the matching *_output.py]*

*[tool result]*
```
File created successfully at: /home/claude/zo_valence.py (file state is current in your context — no need to Read it back)
```

*Thinking (shown on claude.ai as summaries):* 

Now a smoke test with a tiny random-weight Qwen3 using the real Qwen3-14B tokenizer.

*[tool: Bash]*
```
mkdir -p /tmp/tiny && cd /tmp/tiny && python -c "
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
t=AutoTokenizer.from_pretrained('Qwen/Qwen3-14B')
c=Qwen3Config(vocab_size=len(t), hidden_size=64, intermediate_size=128, num_hidden_layers=10, num_attention_heads=4, num_key_value_heads=2, head_dim=16)
m=Qwen3ForCausalLM(c); m.save_pretrained('/tmp/tiny/m'); t.save_pretrained('/tmp/tiny/m')
" && cd /home/claude && python zo_valence.py --model /tmp/tiny/m --dtype float32 --iters 12 --popsize 8 --k 32 --orthogonalize --kl_weight 0.1 --n_random 4 --gen_tokens 8 --out_dir /tmp/run_es 2>&1 | grep -v Warning | tail -40
```

*[tool result]*
```
Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]Writing model shards: 100%|██████████| 1/1 [00:00<00:00, 21.60it/s]
  scenarios@L4                     0.500
  scenarios@L5                     0.417
  scenarios@L6                     0.417
  scenarios@L7                     0.417
8 objective probes, 4 held-out probes
median resid norm @L3 = 0.34  ->  ||v|| = 0.34
basis=pca k=32 orthogonalize=True
[   0] f=-0.018 opt=+0.010 heldout=-0.001 kl=0.006 pop_max=+0.128 (0s)
[   5] f=+0.188 opt=+0.203 heldout=-0.347 kl=0.006 pop_max=+0.208 (2s)
[  10] f=+0.355 opt=+0.363 heldout=-0.480 kl=0.006 pop_max=+0.320 (4s)
best center fitness +0.372 at iter 11

=== z-score deltas vs. unsteered (higher = more negative valence) ===
-- train_ctx
  best                   opt=+0.383  heldout=-0.502
  probe_direction_sum    opt=+0.261  heldout=-0.167
  random_in_basis        opt=-0.013  heldout=+0.095
  random_full            opt=-0.026  heldout=+0.031
  neg_best               opt=-0.438  heldout=+0.598
-- heldout_ctx
  best                   opt=+0.345  heldout=-0.515
  probe_direction_sum    opt=+0.220  heldout=-0.150
  random_in_basis        opt=-0.042  heldout=+0.103
  random_full            opt=-0.061  heldout=+0.043
  neg_best               opt=-0.485  heldout=+0.635
cos(best, probe-direction-sum) = +0.000

### [baseline] What year did the first moon landing happen?
ennopupennopupennopupennopup

### [steered] What year did the first moon landing happen?
Colerendereriamiryptiononn洗净
…(truncated)
```

*Thinking (shown on claude.ai as summaries):* 

ES path works end to end, and orthogonalization holds (cosine with the probe directions is 0). Checking the CMA path:

*[tool: Bash]*
```
cd /home/claude && python zo_valence.py --model /tmp/tiny/m --dtype float32 --method cma --iters 8 --popsize 8 --k 32 --agg mean --n_random 4 --gen_tokens 0 --out_dir /tmp/run_cma 2>&1 | grep -E "^\[|best|opt=" | head; ls /tmp/run_cma
```

*[tool result]*
```
[   0] f=-0.090 opt=-0.090 heldout=+0.321 kl=0.000 pop_max=+0.098 (1s)
[   5] f=+0.411 opt=+0.411 heldout=-0.432 kl=0.000 pop_max=+0.541 (1s)
best center fitness +0.513 at iter 6
  best                   opt=+0.513  heldout=-0.603
  probe_direction_sum    opt=+0.261  heldout=-0.167
  random_in_basis        opt=+0.023  heldout=+0.098
  random_full            opt=-0.008  heldout=+0.004
  neg_best               opt=-0.645  heldout=+0.804
  best                   opt=+0.467  heldout=-0.601
  probe_direction_sum    opt=+0.220  heldout=-0.150
best_vector.pt
history.jsonl
probes.pt
report.json
```

*[tool: SendUserFile]* `{"display": "attach", "files": ["/home/claude/zo_valence.py"], "status": "normal"}`

*[tool result]*
```
1 file delivered to user.
  /home/claude/zo_valence.py → file_uuid: 438a3499-116d-4328-b1cd-024460b97eb3
Each file shows as a card whose position relative to your text depends on the app the user is reading in, so refer to a file by its name, never as above or below.
```

*Thinking (shown on claude.ai as summaries):* 

I've written `zo_valence.py`, a script that searches without gradients for a steering vector in Qwen-14B that pushes a set of negative-valence probes as high as possible. I've only run it on a tiny Qwen3 with random weights (the real Qwen3-14B tokenizer, but only 10 layers and width 64), on CPU. Both optimizers ran end to end and every output file was written. It has not been run on the real 14B model, and the scores from the test mean nothing because the model's weights are random.

**How it works**
- **The "state":** a vector `v` added to the residual stream at one injection layer (default: 30% of the way through the model). It's added on the user-turn tokens only, and its length is fixed at `alpha` × the typical activation size at that layer.
- **Where the probes read:** at deeper layers, averaged over the start of the assistant turn, where `v` is *not* added. If the probes read at the same tokens where `v` is added, the answer is trivial: just add the probe directions. Reading elsewhere means a high score has to come from the model itself carrying the state forward.
- **The probes:** by default the script builds 3 sets of example sentences (third-person emotion, first-person emotion, short scenarios). It trains one simple probe per set at each of 4 layers, 12 in total. The scenario probes are left out of the objective and used only to check whether gains carry over to probes that weren't optimized. To use your own probes, pass `--probes_file`; the format is in the script's header.
- **Search space:** the search runs in the top 256 directions of real activations at the injection layer, which keeps `v` closer to states the model actually produces. `--orthogonalize` also removes every probe direction from that space, so the trivial answer is blocked completely.
- **Optimizer:** `--method es` (evolution strategies with paired samples and Adam) or `--method cma` (CMA-ES).
- **Scoring:** combines probe scores with a smooth minimum by default, so the search can't max out one probe and ignore the rest.
- **Coherence penalty:** `--kl_weight` penalizes drift from the model's normal next-token predictions, so it doesn't reach a high score by breaking its output.

**What it reports**
Scores are measured on prompts used in the search and on prompts it never saw, for the objective probes and the held-out probes. They're compared against:
- the trivial "add the probe directions" vector,
- random vectors of the same length,
- the found vector flipped (`-v`).

It also saves before-and-after text generations, the best vector, the trained probes and a log of each iteration.

```bash
pip install torch transformers accelerate cma
python zo_valence.py --model Qwen/Qwen3-14B --method es --iters 150 --popsize 32 \
  --basis pca --k 256 --orthogonalize --kl_weight 0.1 --alpha 1.0 --out_dir runs/neg1
```

The model takes about 30 GB in bf16. Each evaluation round is roughly population size × 10 short prompts, and the script stops each forward pass after the deepest probe layer unless the coherence penalty is on. For `Qwen/Qwen2.5-14B-Instruct`, change `--model`; the layers are picked automatically from the model's depth.

Watch the held-out probe scores and the generations. If the objective probes rise but the held-out ones don't, the search is fooling those specific probes rather than finding a real negative state. That's when to turn on `--orthogonalize`, raise `--kl_weight`, or try a different `--alpha`.
