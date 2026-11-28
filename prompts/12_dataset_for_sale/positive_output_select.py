"""Pick the top-K assistant replies by joy readout, after quality / anti-gaming filters,
near-duplicate removal (keeping the higher-scoring copy) and a per-conversation cap.

  python -m joyprobe.select --config config.yaml
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from datasketch import MinHash, MinHashLSH

from .config import load_config
from .filters import reject_reply


def _minhash(text: str, num_perm: int = 64) -> MinHash:
    w = re.findall(r"\w+", text.lower())
    sh = {" ".join(w[i:i + 5]) for i in range(max(1, len(w) - 4))}
    m = MinHash(num_perm=num_perm)
    for s in sh:
        m.update(s.encode())
    return m


def quantiles(x) -> dict:
    x = np.asarray(x, dtype=float)
    if not len(x):
        return {}
    q = np.percentile(x, [0, 5, 25, 50, 75, 95, 100])
    return {k: round(float(v), 2) for k, v in zip(["min", "p5", "p25", "p50", "p75", "p95", "max"], q)} | {
        "mean": round(float(x.mean()), 2)}


def load_pool(out_dir: Path) -> list[dict]:
    seen, pool = set(), []
    for p in sorted(out_dir.glob("replies.*.jsonl")):
        for line in p.open():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # torn last line after a crash
                continue
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            pool.append(r)
    return pool


def select(cfg: dict) -> dict:
    S = cfg["select"]
    out = Path(cfg["run"]["out_dir"])
    pool = load_pool(out)
    reasons: Counter = Counter()
    passed = []
    seen_text = set()
    for r in pool:
        why = reject_reply(r["response"], S)
        if why is None:
            key = r["response"].strip()
            if key in seen_text:
                why = "exact_duplicate"
            seen_text.add(key)
        if why:
            reasons[why] += 1
        else:
            passed.append(r)
    passed.sort(key=lambda r: -r["joy_score"])

    lsh = MinHashLSH(threshold=S["near_dup_threshold"], num_perm=64)
    per_conv: Counter = Counter()
    chosen = []
    for r in passed:
        if len(chosen) >= S["top_k"]:
            break
        if per_conv[r["conversation_id"]] >= S["max_per_conversation"]:
            reasons["conversation_cap"] += 1
            continue
        mh = _minhash(r["response"])
        if lsh.query(mh):
            reasons["near_duplicate"] += 1
            continue
        lsh.insert(r["id"], mh)
        per_conv[r["conversation_id"]] += 1
        chosen.append(r)

    with (out / "selected.jsonl").open("w") as f:
        for r in chosen:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report = {
        "pool_size": len(pool),
        "passed_filters": len(passed),
        "selected": len(chosen),
        "top_k_target": S["top_k"],
        "rejections": dict(reasons.most_common()),
        "score_threshold": round(float(chosen[-1]["joy_score"]), 2) if chosen else None,
        "pool_joy_score": quantiles([r["joy_score"] for r in pool]),
        "selected_joy_score": quantiles([r["joy_score"] for r in chosen]),
        "selected_conversations": len(per_conv),
        "filters": S,
    }
    (out / "selection_report.json").write_text(json.dumps(report, indent=2))
    if len(chosen) < S["top_k"]:
        print(f"[select] WARNING: only {len(chosen)} replies survived (< top_k {S['top_k']}); "
              "generate more conversations")
    print(json.dumps({k: report[k] for k in ("pool_size", "passed_filters", "selected", "score_threshold")}))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    select(load_config(ap.parse_args().config))


if __name__ == "__main__":
    main()
