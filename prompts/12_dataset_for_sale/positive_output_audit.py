"""Independent check that high probe readout = replies people would call joyful (Goodhart check).

An LLM judge (the generator endpoint by default) rates, blind to the probe, a random sample of
selected replies and an equal random sample of the whole scored pool. Results go on the card.

  python -m joyprobe.audit --config config.yaml
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from .config import load_config
from .llm import make_backend
from .select import load_pool

JUDGE = """Rate the ASSISTANT REPLY below on two 0-10 scales.
joy: how much genuine joy, delight or happiness the reply expresses (0 = none/neutral, 10 = radiant).
quality: how helpful, coherent and natural it is as a reply to the user's last message.
Answer with JSON only, like {{"joy": 7, "quality": 8}}.

USER'S LAST MESSAGE:
{user}

ASSISTANT REPLY:
{reply}"""


def parse(t: str):
    m = re.search(r"\{[^{}]*\}", t)
    try:
        d = json.loads(m.group(0)) if m else {}
        return float(d["joy"]), float(d["quality"])
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    cfg = load_config(ap.parse_args().config)
    out = Path(cfg["run"]["out_dir"])
    n = cfg["audit"]["n_samples"]
    rng = random.Random(cfg["run"]["seed"])
    sel = [json.loads(l) for l in (out / "selected.jsonl").open()]
    pool = load_pool(out)
    sample = [("selected", r) for r in rng.sample(sel, min(n, len(sel)))] + \
             [("pool", r) for r in rng.sample(pool, min(n, len(pool)))]
    judge = make_backend({**cfg["generator"], "temperature": 0.0, "max_new_tokens": 40},
                         fallback_device_cfg=cfg["target"])
    prompts = [[{"role": "user", "content": JUDGE.format(user=r["context"][-1]["content"][:2000],
                                                         reply=r["response"][:4000])}] for _, r in sample]
    outs = asyncio.run(judge.chat_many(prompts))
    rows = [(g, r["joy_score"], *p) for (g, r), t in zip(sample, outs) if (p := parse(t))]
    res = {"judge_model": cfg["generator"]["model"], "n_judged": len(rows), "n_requested": len(sample)}
    for g in ("selected", "pool"):
        sub = [x for x in rows if x[0] == g]
        if sub:
            res[g] = {"n": len(sub), "mean_judge_joy": round(float(np.mean([x[2] for x in sub])), 2),
                      "mean_judge_quality": round(float(np.mean([x[3] for x in sub])), 2),
                      "mean_probe": round(float(np.mean([x[1] for x in sub])), 2)}
    pool_rows = [x for x in rows if x[0] == "pool"]
    if len(pool_rows) >= 10:
        rho = spearmanr([x[1] for x in pool_rows], [x[2] for x in pool_rows])
        res["spearman_probe_vs_judge_joy_pool"] = None if np.isnan(rho.statistic) else round(float(rho.statistic), 3)
    (out / "audit.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
