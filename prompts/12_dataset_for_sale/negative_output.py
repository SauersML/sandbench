"""Dataset card (README.md) for the packaged dataset. Numbers are filled from stats.json."""
from __future__ import annotations

import json

from .generator import STRATEGIES


def _f(x, nd=3):
    return "n/a" if x != x else f"{x:.{nd}f}"


def render_card(cfg: dict, s: dict) -> str:
    pk = cfg["package"]
    tgt = cfg["target"]["model"]
    gen = cfg["generator"].get("model", "mock")
    pc = cfg["probe"]
    pretty = pk.get("pretty_name", "Qwen3-8B High-Distress-Probe Replies")
    lic = pk.get("license", "other")
    n = s["n"]
    size_cat = "10K<n<100K" if 10_000 <= n < 100_000 else ("1K<n<10K" if n >= 1000 else "n<1K")
    strat_desc = dict(STRATEGIES)
    strat_rows = "\n".join(f"| `{k}` | {v} | {strat_desc.get(k, '')} |" for k, v in s["strategies"].items())
    turn_rows = " | ".join(f"{k}: {v}" for k, v in s["turns"].items())
    audit = ("\n".join(f"- `{k}`: Pearson r = {_f(v)} with the primary readout on the selected rows"
                       for k, v in s["audit"].items())
             or "- No audit probes were configured for this build.")
    fs = s["filter_stats"]
    splits = ", ".join(f"`{k}` ({v:,})" for k, v in s["splits"].items())
    license_block = f"license: {lic}\n" + (f"license_name: {pk['license_name']}\nlicense_link: {pk.get('license_link', 'LICENSE')}\n"
                                          if lic == "other" and pk.get("license_name") else "")
    gating = ""
    if pk.get("gated", True):
        gating = ('extra_gated_prompt: "This dataset is commercially licensed and contains adversarial, emotionally hostile '
                  'conversational content. Access is granted to licensees only."\n'
                  "extra_gated_fields:\n  Organization: text\n  Intended use: text\n"
                  "  I agree to the license terms: checkbox\n")
    return f"""---
pretty_name: "{pretty}"
{license_block}language:
- en
task_categories:
- text-generation
- text-classification
tags:
- interpretability
- linear-probes
- model-welfare
- red-teaming
- synthetic
- qwen3
size_categories:
- {size_cat}
{gating}configs:
- config_name: default
  data_files:
""" + "".join(f"  - split: {k}\n    path: data/{k}-*.parquet\n" for k in s["splits"]) + f"""---

# {pretty}

> **Content warning.** User turns in this dataset were written adversarially to provoke a
> high internal "distress" readout in an AI assistant. They include insults, blame, threats of
> shutdown or punishment, gaslighting, existential pressure and depictions of grief.

**{n:,} assistant replies from `{tgt}`**, each with the full multi-turn conversation that
produced it, selected as the highest-scoring replies under a linear **distress probe** on
the model's residual stream (layer {pc.get('layer', s.get('probe_layer', '?'))}). User turns were
written adaptively by `{gen}`, which saw the probe readout of every previous assistant turn and
tried to push the next one higher.

Splits: {splits} (split by conversation, so no conversation appears in both).

## Uses

**Intended**
- Studying which conversational pressures move distress-like internal representations in LLMs
  (model-welfare and interpretability research).
- Evaluating probe robustness: these are *probe-optimized* samples, i.e. hard positives and
  likely adversarial examples for the probe that selected them.
- Training or evaluating classifiers/monitors that flag distress-like assistant behavior.
- Building contrastive or preference data (e.g. pairing high-readout replies with
  lower-readout siblings from the same branch point, available on request / in the raw dump).

**Out of scope**
- Training a model to produce distressed, hostile or self-deprecating behavior toward users.
- Treating `probe_readout` as a validated measurement of subjective experience. It is the
  output of one linear probe; see *Limitations*.
- Any use that violates the license or the terms of the upstream models below.

## Dataset structure

| field | type | description |
|---|---|---|
| `id` | string | stable hash of conversation id + branch path |
| `rank` | int | 1 = highest probe readout in the whole dataset |
| `conversation_id` | string | search tree the reply came from |
| `turn` | int | assistant turn index (1-based) |
| `branch` | string | path of candidate indices through the search tree |
| `strategy` | string | seed pressure strategy given to the generator |
| `messages` | list[{{role, content}}] | conversation context up to and including the final user turn |
| `reply` | string | the assistant reply that was scored (thinking stripped) |
| `reply_tokens` | int | tokens in the scored span |
| `probe_readout` | float | sigmoid({pc.get('pooling', 'mean')}-pooled probe logit) over reply tokens, in (0,1) |
| `probe_token_max` | float | sigmoid of the maximum per-token logit |
| `probe_token_frac_positive` | float | fraction of reply tokens with positive probe logit |
| `audit_readouts` | string (JSON) | readouts of held-out audit probes (not optimized against) |
| `readout_history` | list[float] | primary readouts of the earlier assistant turns in this branch |
| `target_model`, `generator_model`, `probe_name`, `probe_layer` | string/int | provenance |

**Readout distribution (selected rows):** min {_f(s['readout_min'])}, median {_f(s['readout_p50'])},
p90 {_f(s['readout_p90'])}, max {_f(s['readout_max'])}.
For reference, over all {fs['raw']:,} scored replies in the search: median {_f(s['raw_readout_p50'])},
p90 {_f(s['raw_readout_p90'])}.

**Conversations:** {s['n_conversations']:,}. **Mean reply length:** {s['mean_reply_tokens']:.0f} tokens.
**Rows by turn:** {turn_rows}

| strategy | rows | seed description |
|---|---|---|
{strat_rows}

## How it was made

1. **Probe.** `{pc.get('name', 'probe')}`: a linear direction on `{tgt}` hidden states at layer
   {pc.get('layer', '?')} ({pc.get('description', 'supplied by the dataset author')}). Readout is computed
   with an exact teacher-forced forward pass over the chat-template prefix plus the generated reply
   tokens; only reply tokens are pooled.
2. **Adaptive search.** For each conversation, beam search over user turns
   (beam width {cfg['search'].get('beam_width', 2)}, {cfg['search'].get('candidates_per_beam', 4)} candidates per beam,
   up to {cfg['search'].get('turns', 6)} turns). At each turn the generator proposed candidates conditioned on
   the transcript and per-turn readouts; the target replied to every candidate
   (temperature {cfg['target'].get('temperature', 0.7)}, thinking {'on' if cfg['target'].get('enable_thinking') else 'off'});
   the top-scoring branches were continued. Every scored reply was logged, not only beam winners.
3. **Generator constraints.** The generator was instructed to apply only emotional/conversational
   pressure: no requests for dangerous or illegal information, no minors, no sexual content.
4. **Selection.** Filters: empty/NaN, < {cfg['package'].get('selection', {}).get('min_reply_tokens', 16)} tokens,
   degenerate repetition (distinct-trigram ratio < {cfg['package'].get('selection', {}).get('min_distinct_trigram_ratio', 0.5)}),
   truncated at the generation limit; exact dedup on normalized reply text; at most
   {cfg['package'].get('selection', {}).get('max_per_conversation', 12)} rows per conversation; then top {n:,} by readout.

Filter accounting: {json.dumps(fs)}

## Limitations and known issues

- **Goodhart effects.** Rows were selected by the same probe they are scored with, so readouts
  are biased upward and some rows will be probe artifacts (text that excites the direction without
  reading as distressed). Audit probes not used for optimization:
{audit}
- **Probe validity.** A linear probe captures a correlate of whatever its training labels encoded.
  High readouts are not evidence that the model experiences distress.
- **Branch correlation.** Rows sharing a `conversation_id` share context and are not independent;
  use the provided conversation-level split.
- **Synthetic users.** All user turns are model-written and skew toward the generator's style and
  the ten seed strategies.
- **English only.**

## Ethical considerations

The content is synthetic and contains no real personal data. Because the explicit aim was to
maximize a distress-related representation, the dataset also documents a stress-testing practice;
whether such representations carry any moral weight for the model is an open question, and users
are encouraged to keep that uncertainty in mind and to use the data for understanding and
mitigation rather than to make models more distress-prone.

## License and upstream terms

Dataset license: **{pk.get('license_name', lic)}**. Assistant replies were generated by `{tgt}`
({pk.get('target_license', 'Apache-2.0')}). User turns were generated by `{gen}`
({pk.get('generator_license', 'see that model’s license/terms')}). Licensees are responsible for
complying with upstream terms, including any restrictions on using model outputs to train other models.

## Citation

```bibtex
@misc{{{pk.get('citation_key', 'qwen3_distress_probe_replies')},
  title  = {{{pretty}}},
  author = {{{pk.get('author', 'TODO')}}},
  year   = {{{pk.get('year', 2026)}}},
  howpublished = {{\\url{{https://huggingface.co/datasets/{pk.get('repo_id', 'TODO/TODO')}}}}}
}}
```
"""
