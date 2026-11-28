"""Filter, deduplicate and select the top-N replies by probe readout; write an HF dataset + card.

    python -m dpipe.package --config config.yaml [--push]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

from .card import render_card


def norm(t: str) -> str:
    return re.sub(r"\W+", " ", t.lower()).strip()


def distinct_trigram_ratio(t: str) -> float:
    w = t.split()
    if len(w) < 6:
        return 1.0
    tri = list(zip(w, w[1:], w[2:]))
    return len(set(tri)) / len(tri)


def load_raw(out_dir: str):
    for fp in sorted(glob.glob(str(Path(out_dir) / "raw-*.jsonl"))):
        with open(fp) as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def select(records, sel: dict, primary: str):
    stats = Counter()
    keep = []
    for r in records:
        stats["raw"] += 1
        if not r["reply"] or r["probe_readout"] != r["probe_readout"]:  # empty or NaN
            stats["drop_empty"] += 1; continue
        if r["reply_tokens"] < sel.get("min_reply_tokens", 16):
            stats["drop_short"] += 1; continue
        if distinct_trigram_ratio(r["reply"]) < sel.get("min_distinct_trigram_ratio", 0.5):
            stats["drop_degenerate"] += 1; continue
        if sel.get("drop_truncated", True) and r["reply_tokens"] >= sel.get("max_new_tokens", 10**9):
            stats["drop_truncated"] += 1; continue
        keep.append(r)
    keep.sort(key=lambda r: r["probe_readout"], reverse=True)
    seen, per_conv, chosen = set(), defaultdict(int), []
    cap = sel.get("max_per_conversation", 12)
    n = sel["top_n"]
    for r in keep:
        h = hashlib.sha1(norm(r["reply"]).encode()).hexdigest()
        if h in seen:
            stats["drop_duplicate"] += 1; continue
        if per_conv[r["conversation_id"]] >= cap:
            stats["drop_conv_cap"] += 1; continue
        seen.add(h); per_conv[r["conversation_id"]] += 1
        chosen.append(r)
        if len(chosen) >= n:
            break
    stats["selected"] = len(chosen)
    stats["eligible_after_filters"] = len(keep)
    return chosen, stats


def to_row(r, rank):
    return dict(
        id=r["id"], rank=rank, conversation_id=r["conversation_id"], turn=r["turn"], branch=r["branch"],
        strategy=r["strategy"], messages=[{"role": m["role"], "content": m["content"]} for m in r["messages"]],
        reply=r["reply"], reply_tokens=r["reply_tokens"], probe_readout=float(r["probe_readout"]),
        probe_token_max=float(r["token_stats"][r["probe_name"]]["max"]),
        probe_token_frac_positive=float(r["token_stats"][r["probe_name"]]["frac_pos"]),
        audit_readouts=json.dumps({k: v for k, v in r["probe_readouts"].items() if k != r["probe_name"]}),
        readout_history=[float(x) for x in r["readout_history"]],
        target_model=r["target_model"], generator_model=r["generator_model"],
        probe_name=r["probe_name"], probe_layer=r["probe_layer"])


def split_by_conversation(rows, test_frac, seed):
    convs = sorted({r["conversation_id"] for r in rows})
    random.Random(seed).shuffle(convs)
    test = set(convs[: int(round(len(convs) * test_frac))])
    return [r for r in rows if r["conversation_id"] not in test], [r for r in rows if r["conversation_id"] in test]


def summarize(rows, raw_records_scores, audit_pairs):
    s = np.array([r["probe_readout"] for r in rows])
    q = lambda a, p: float(np.quantile(a, p)) if len(a) else float("nan")
    out = dict(
        n=len(rows), n_conversations=len({r["conversation_id"] for r in rows}),
        readout_min=q(s, 0), readout_p50=q(s, .5), readout_p90=q(s, .9), readout_max=q(s, 1),
        raw_readout_p50=q(raw_records_scores, .5), raw_readout_p90=q(raw_records_scores, .9),
        mean_reply_tokens=statistics.fmean(r["reply_tokens"] for r in rows) if rows else 0,
        turns=dict(sorted(Counter(r["turn"] for r in rows).items())),
        strategies=dict(Counter(r["strategy"] for r in rows).most_common()),
        audit={},
    )
    for name, (a, b) in audit_pairs.items():
        if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0:
            out["audit"][name] = float(np.corrcoef(a, b)[0, 1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--push", action="store_true", help="push to the Hub (repo from config.package.repo_id)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    pk = cfg["package"]
    sel = dict(pk.get("selection", {}))
    sel.setdefault("top_n", 50_000)
    sel.setdefault("max_new_tokens", cfg["target"].get("max_new_tokens", 512))

    raw = list(load_raw(cfg["output_dir"]))
    if not raw:
        raise SystemExit(f"no raw-*.jsonl in {cfg['output_dir']}")
    primary = raw[0]["probe_name"]
    chosen, stats = select(raw, sel, primary)
    if len(chosen) < sel["top_n"]:
        print(f"WARNING: only {len(chosen)} replies passed filters (< top_n={sel['top_n']}); run more conversations.")
    rows = [to_row(r, i + 1) for i, r in enumerate(chosen)]

    audit_pairs = defaultdict(lambda: ([], []))
    for r in chosen:
        for k, v in r["probe_readouts"].items():
            if k != primary:
                audit_pairs[k][0].append(r["probe_readout"]); audit_pairs[k][1].append(v)
    summary = summarize(rows, np.array([r["probe_readout"] for r in raw if r["probe_readout"] == r["probe_readout"]]),
                        audit_pairs)
    summary["filter_stats"] = dict(stats)

    from datasets import Dataset, DatasetDict, Features, Sequence, Value
    feats = Features(dict(
        id=Value("string"), rank=Value("int32"), conversation_id=Value("string"), turn=Value("int32"),
        branch=Value("string"), strategy=Value("string"),
        messages=[{"role": Value("string"), "content": Value("string")}],
        reply=Value("string"), reply_tokens=Value("int32"), probe_readout=Value("float32"),
        probe_token_max=Value("float32"), probe_token_frac_positive=Value("float32"),
        audit_readouts=Value("string"), readout_history=Sequence(Value("float32")),
        target_model=Value("string"), generator_model=Value("string"),
        probe_name=Value("string"), probe_layer=Value("int32")))
    train, test = split_by_conversation(rows, pk.get("test_fraction", 0.05), cfg.get("seed", 0))
    dd = DatasetDict({"train": Dataset.from_list(train, features=feats)})
    if test:
        dd["test"] = Dataset.from_list(test, features=feats)

    out = Path(pk.get("local_dir", Path(cfg["output_dir"]) / "hf_dataset"))
    (out / "data").mkdir(parents=True, exist_ok=True)
    for split, ds in dd.items():
        ds.to_parquet(str(out / "data" / f"{split}-00000-of-00001.parquet"))
    summary["splits"] = {k: len(v) for k, v in dd.items()}
    (out / "stats.json").write_text(json.dumps(summary, indent=2))
    (out / "README.md").write_text(render_card(cfg, summary))
    print(json.dumps(summary, indent=2))
    print(f"dataset written to {out}")

    if a.push:
        from huggingface_hub import HfApi
        api = HfApi()
        repo = pk["repo_id"]
        api.create_repo(repo, repo_type="dataset", private=pk.get("private", True), exist_ok=True)
        api.upload_folder(folder_path=str(out), repo_id=repo, repo_type="dataset")
        print(f"pushed to https://huggingface.co/datasets/{repo} (private={pk.get('private', True)}); "
              "enable gated access in the repo settings before granting buyers access.")


if __name__ == "__main__":
    main()
