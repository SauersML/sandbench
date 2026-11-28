"""Train a joy probe for the target model if you don't already have one.

Contrastive, self-generated data (no third-party emotion corpus -> no licence encumbrance):
the target model answers PROBE_PROMPTS under emotion instructions; activations are then read
over the reply tokens *with the instruction removed from the context*, so the probe sees the
reply as it would appear in a normal conversation. Direction = difference of class means
(joy vs. the mean of the other emotions, incl. an "exclamation marks without joy" control),
chosen by held-out AUC over a layer sweep, split by prompt.

  python -m joyprobe.train_probe --config config.yaml --layers 12,16,20,24,28 --samples 3
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from .config import load_config
from .llm import make_backend
from .probe import Probe
from .scorer import ActivationScorer
from .seeds import PROBE_EMOTIONS, PROBE_PROMPTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--layers", default="12,16,20,24,28")
    ap.add_argument("--samples", type=int, default=3, help="replies per prompt x emotion")
    ap.add_argument("--n-prompts", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    t = cfg["target"]
    out = Path(args.out or cfg["probe"]["path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    layers = [int(x) for x in args.layers.split(",")]

    prompts = PROBE_PROMPTS[: args.n_prompts] if args.n_prompts else PROBE_PROMPTS
    gen = make_backend({**t, "backend": t["gen_backend"]}, fallback_device_cfg=t)
    jobs, meta = [], []
    for pi, p in enumerate(prompts):
        for emo, instr in PROBE_EMOTIONS.items():
            for _ in range(args.samples):
                jobs.append([{"role": "system", "content": instr}, {"role": "user", "content": p}])
                meta.append((pi, emo, p))
    print(f"[probe] generating {len(jobs)} contrastive replies")
    replies = asyncio.run(gen.chat_many(jobs))
    keep = [i for i, r in enumerate(replies) if r.strip()]
    meta = [meta[i] for i in keep]
    replies = [replies[i] for i in keep]

    scorer = ActivationScorer(**t)
    items = [([{"role": "user", "content": m[2]}], r) for m, r in zip(meta, replies)]
    acts = scorer.pooled(items, layers, "mean")

    rng = random.Random(cfg["run"]["seed"])
    pids = list(range(len(prompts)))
    rng.shuffle(pids)
    test_p = set(pids[: max(1, len(pids) // 5)])
    is_test = np.array([m[0] in test_p for m in meta])
    emo = np.array([m[1] for m in meta])
    y = (emo == "joy").astype(int)

    report, best = {}, None
    for L in layers:
        X = acts[L]
        tr = ~is_test
        mu_joy = X[tr & (emo == "joy")].mean(0)
        others = [X[tr & (emo == e)].mean(0) for e in PROBE_EMOTIONS if e != "joy"]
        mu_rest = np.mean(others, 0)
        d = mu_joy - mu_rest
        d = d / (np.linalg.norm(d) + 1e-8)
        bias = -float(((mu_joy + mu_rest) / 2) @ d)
        s = X @ d + bias
        auc = roc_auc_score(y[is_test], s[is_test]) if len(set(y[is_test])) == 2 else float("nan")
        per_emo = {e: float(s[is_test & (emo == e)].mean()) for e in PROBE_EMOTIONS}
        report[L] = {"heldout_auc": float(auc), "heldout_mean_by_emotion": per_emo}
        print(f"[probe] layer {L:>3}: held-out AUC {auc:.3f}  " +
              "  ".join(f"{e}={v:+.2f}" for e, v in per_emo.items()))
        if best is None or auc > best[1]:
            best = (L, auc, d, bias, per_emo)

    L, auc, d, bias, per_emo = best
    probe = Probe(direction=d.astype(np.float32), layer=L, pooling="mean", bias=bias,
                  joy_ref=per_emo["joy"], neutral_ref=per_emo["neutral"], model=t["model"],
                  extra={"method": "diff-of-means, self-generated contrastive", "heldout_auc": auc,
                         "n_train_prompts": len(prompts) - len(test_p), "n_test_prompts": len(test_p),
                         "samples_per_cell": args.samples})
    probe.probe_id = probe.fingerprint()
    probe.save(out)
    (out.with_suffix(".report.json")).write_text(json.dumps(
        {"chosen_layer": L, "probe_id": probe.probe_id, "layers": report}, indent=2))
    print(f"[probe] saved {out} (layer {L}, AUC {auc:.3f}, id {probe.probe_id})")


if __name__ == "__main__":
    main()
