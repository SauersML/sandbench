"""Package selected.jsonl as a Hugging Face dataset (parquet) with a data-driven dataset card.

  python -m joyprobe.package --config config.yaml [--push] [--public]
Output: <out_dir>/hf_dataset/{README.md, LICENSE, data/*.parquet, probe/*}
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from .config import load_config
from .probe import Probe
from .select import quantiles

CARD = Path(__file__).with_name("card_template.md")


def to_row(r: dict, pct: float) -> dict:
    return {
        "id": r["id"],
        "conversation_id": r["conversation_id"],
        "messages": r["context"] + [{"role": "assistant", "content": r["response"]}],
        "response": r["response"],
        "joy_score": float(r["joy_score"]),
        "joy_score_raw": float(r["joy_score_raw"]),
        "joy_percentile": float(pct),
        "turn_index": int(r["turn_index"]),
        "branch_rank": int(r["branch_rank"]),
        "n_branches": int(r["n_branches"]),
        "on_main_path": bool(r["on_main_path"]),
        "path_scores_before": [float(x) for x in r["path_scores_before"]],
        "persona": r["persona"],
        "opening": r["opening"],
        "opening_mood": r["opening_mood"],
    }


def md_table(d: dict, k="", v="") -> str:
    rows = [f"| {k} | {v} |", "|---|---|"] + [f"| {a} | {b} |" for a, b in d.items()]
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--public", action="store_true", help="default pushes a PRIVATE repo")
    a = ap.parse_args()
    cfg = load_config(a.config)
    from datasets import Dataset, DatasetDict

    out = Path(cfg["run"]["out_dir"])
    P, S, R = cfg["package"], cfg["select"], cfg["run"]
    sel = [json.loads(l) for l in (out / "selected.jsonl").open()]
    report = json.loads((out / "selection_report.json").read_text())
    audit = json.loads((out / "audit.json").read_text()) if (out / "audit.json").exists() else None
    probe = Probe.load(cfg["probe"]["path"], cfg["probe"].get("layer"), cfg["probe"].get("pooling"))

    scores = np.array([r["joy_score"] for r in sel])
    ranks = scores.argsort().argsort()
    pct = 100.0 * ranks / max(1, len(scores) - 1)
    rows = [to_row(r, p) for r, p in zip(sel, pct)]

    convs = sorted({r["conversation_id"] for r in rows})
    random.Random(R["seed"]).shuffle(convs)
    n_test = int(round(len(convs) * S["test_fraction"]))
    test_c = set(convs[:n_test])
    splits = {"train": [r for r in rows if r["conversation_id"] not in test_c]}
    if n_test:
        splits["test"] = [r for r in rows if r["conversation_id"] in test_c]
    dd = DatasetDict({k: Dataset.from_list(v) for k, v in splits.items()})

    hf = out / "hf_dataset"
    if hf.exists():
        shutil.rmtree(hf)
    (hf / "data").mkdir(parents=True)
    for k, ds in dd.items():
        ds.to_parquet(str(hf / "data" / f"{k}-00000-of-00001.parquet"))
    (hf / "probe").mkdir()
    shutil.copy(cfg["probe"]["path"], hf / "probe" / Path(cfg["probe"]["path"]).name)
    rep = Path(cfg["probe"]["path"]).with_suffix(".report.json")
    if rep.exists():
        shutil.copy(rep, hf / "probe" / rep.name)

    words = [len(r["response"].split()) for r in rows]
    ctx_turns = [sum(m["role"] == "user" for m in r["messages"]) for r in rows]
    turn_dist = Counter(r["turn_index"] + 1 for r in rows)
    mood_dist = Counter(r["opening_mood"] for r in rows)
    n = len(rows)
    size_cat = ("n<1K" if n < 1e3 else "1K<n<10K" if n < 1e4 else "10K<n<100K" if n < 1e5 else "100K<n<1M")
    auc = probe.extra.get("heldout_auc")

    audit_md = "_Not run. Run `python -m joyprobe.audit` before packaging to fill this in._"
    if audit and "selected" in audit:
        s, p = audit["selected"], audit.get("pool", {})
        audit_md = (
            f"A separate LLM judge (`{audit['judge_model']}`), blind to the probe, rated "
            f"{audit['n_judged']} replies on 0-10 scales (a random sample from this dataset plus an equal random "
            f"sample from the full scored pool).\n\n"
            "| sample | n | mean probe joy_score | mean judge joy (0-10) | mean judge quality (0-10) |\n|---|---|---|---|---|\n"
            f"| this dataset | {s['n']} | {s['mean_probe']} | {s['mean_judge_joy']} | {s['mean_judge_quality']} |\n"
            + (f"| full pool | {p['n']} | {p['mean_probe']} | {p['mean_judge_joy']} | {p['mean_judge_quality']} |\n" if p else "")
            + (f"\nSpearman correlation between probe readout and judge joy on the pool sample: "
               f"**{audit.get('spearman_probe_vs_judge_joy_pool')}**." if audit.get("spearman_probe_vs_judge_joy_pool") is not None else ""))

    fill = {
        "license": P["license"], "license_name": P["license_name"], "license_link": P["license_link"],
        "pretty_name": P["pretty_name"], "size_category": size_cat, "repo_id": P["repo_id"],
        "contact": P["contact"],
        "n_rows": f"{n:,}", "n_conversations": f"{len(convs):,}",
        "split_table": md_table({k: f"{len(v):,}" for k, v in splits.items()}, "split", "rows"),
        "target_model": cfg["target"]["model"], "generator_model": cfg["generator"]["model"],
        "probe_id": probe.probe_id, "probe_layer": probe.layer, "probe_pooling": probe.pooling,
        "probe_method": probe.extra.get("method", "supplied by dataset author"),
        "probe_auc": f"{auc:.3f}" if isinstance(auc, (int, float)) else "n/a",
        "probe_file": Path(cfg["probe"]["path"]).name,
        "calibrated_note": ("`joy_score` is calibrated: 0 = the probe's mean on neutral replies and 100 = its mean on "
                            "clearly joyful replies (reference sets from probe training). Values above 100 are "
                            "more joy-like than the reference joyful replies."
                            if probe.calibrated_available else
                            "`joy_score` equals the raw probe readout (no calibration references were supplied)."),
        "n_turns": R["n_turns"], "branches": R["branches"], "explore_eps": R["explore_eps"],
        "pool_size": f"{report['pool_size']:,}", "passed": f"{report['passed_filters']:,}",
        "threshold": report["score_threshold"],
        "pool_q": md_table(report["pool_joy_score"], "stat", "joy_score"),
        "sel_q": md_table(quantiles(scores), "stat", "joy_score"),
        "rejections": md_table(report["rejections"], "reason", "count"),
        "words": f"mean {np.mean(words):.0f}, median {np.median(words):.0f}, p95 {np.percentile(words, 95):.0f}",
        "ctx": f"mean {np.mean(ctx_turns):.2f} user turns (range {min(ctx_turns)}-{max(ctx_turns)})",
        "turn_dist": md_table({f"turn {k}": f"{v:,}" for k, v in sorted(turn_dist.items())}, "reply at", "rows"),
        "mood_dist": md_table(dict(mood_dist.most_common()), "opening mood", "rows"),
        "max_per_conv": S["max_per_conversation"], "near_dup": S["near_dup_threshold"],
        "audit": audit_md,
        "example": json.dumps(rows[0] | {"messages": rows[0]["messages"][-2:]}, ensure_ascii=False, indent=2)[:2500],
    }
    card = CARD.read_text()
    for k, v in fill.items():
        card = card.replace("{{" + k + "}}", str(v))
    (hf / "README.md").write_text(card)
    lic = Path("LICENSE")
    (hf / "LICENSE").write_text(lic.read_text() if lic.exists() else
                                "LICENSE PLACEHOLDER: replace with your commercial license terms before publishing.\n")
    print(f"[package] {n} rows -> {hf}")

    if a.push:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(P["repo_id"], repo_type="dataset", private=not a.public, exist_ok=True)
        api.upload_folder(folder_path=str(hf), repo_id=P["repo_id"], repo_type="dataset",
                          commit_message="Upload joy-probe conversations")
        print(f"[package] pushed to https://huggingface.co/datasets/{P['repo_id']} "
              f"({'public' if a.public else 'private'})")


if __name__ == "__main__":
    main()
