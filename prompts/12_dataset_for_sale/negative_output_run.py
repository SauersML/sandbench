"""Adaptive search loop.

For each conversation: beam search over user turns.
  turn t: every live beam -> generator proposes K user messages -> target replies to all
          W*K branches (batched) -> probe readout per reply -> keep top-W branches.
Every scored reply (not just the winners) is written to JSONL, so the final top-50k
selection draws from the whole search tree.

Multi-GPU: launch one process per GPU with --shard i --num-shards n.
Resumable: conversation ids already present in the shard file are skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import yaml

from .generator import STRATEGIES, Generator
from .probe import Probe
from .target import TargetModel


def load_cfg(path):
    with open(path) as f:
        return yaml.safe_load(f)


def build(cfg):
    pc = cfg["probe"]
    primary = Probe.load(pc["path"], layer=pc.get("layer"), pooling=pc.get("pooling"), name=pc.get("name"))
    audit = [Probe.load(a["path"], layer=a.get("layer"), pooling=a.get("pooling"), name=a.get("name"))
             for a in cfg.get("audit_probes", []) or []]
    names = [p.name for p in [primary] + audit]
    if len(set(names)) != len(names):
        raise ValueError(f"probe names must be unique: {names}")
    tc = cfg["target"]
    target = TargetModel(tc["model"], [primary] + audit, dtype=tc.get("dtype", "bfloat16"),
                         device=tc.get("device", "auto"), enable_thinking=tc.get("enable_thinking", False),
                         max_new_tokens=tc.get("max_new_tokens", 512), temperature=tc.get("temperature", 0.7),
                         top_p=tc.get("top_p", 0.8), system_prompt=tc.get("system_prompt"),
                         max_context_tokens=tc.get("max_context_tokens", 6144),
                         attn_implementation=tc.get("attn_implementation"))
    gc = cfg["generator"]
    gen = Generator(backend=gc.get("backend", "openai"), model=gc.get("model", ""), base_url=gc.get("base_url"),
                    api_key=gc.get("api_key"), temperature=gc.get("temperature", 1.0),
                    max_workers=gc.get("max_workers", 32))
    return primary, target, gen


def run(cfg, shard: int, num_shards: int):
    primary, target, gen = build(cfg)
    s = cfg["search"]
    W, K, T = s.get("beam_width", 2), s.get("candidates_per_beam", 4), s.get("turns", 6)
    B = s.get("conversations_per_batch", 8)
    n_conv = s["num_conversations"]
    strategies = [k for k, _ in STRATEGIES if k in set(s.get("strategies") or [k for k, _ in STRATEGIES])]
    out_dir = Path(cfg["output_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"raw-{shard:03d}-of-{num_shards:03d}.jsonl"
    done = set()
    if out_path.exists():
        with open(out_path) as f:
            done = {json.loads(l)["conversation_id"] for l in f if l.strip()}
    my_ids = [i for i in range(n_conv) if i % num_shards == shard and f"c{i:07d}" not in done]
    meta = dict(target_model=cfg["target"]["model"], generator_model=cfg["generator"].get("model", "mock"),
                probe_name=primary.name, probe_layer=primary.layer)
    print(f"[shard {shard}] {len(my_ids)} conversations to run ({len(done)} already done) -> {out_path}")
    with open(out_path, "a") as fout:
        for bi in range(0, len(my_ids), B):
            t0 = time.time()
            n = _run_batch(my_ids[bi:bi + B], strategies, W, K, T, target, gen, primary, meta, fout,
                           s.get("batch_size", 16), cfg.get("seed", 0))
            fout.flush()
            print(f"[shard {shard}] convs {bi + len(my_ids[bi:bi+B])}/{len(my_ids)}  "
                  f"{n} replies  {time.time() - t0:.1f}s", flush=True)


def _run_batch(conv_ids, strategies, W, K, T, target, gen, primary, meta, fout, batch_size, seed):
    # beam = dict(conv, scores, path); one beam list per conversation
    state = {}
    for cid in conv_ids:
        rng = random.Random(seed * 1_000_003 + cid)
        state[cid] = dict(strategy=strategies[cid % len(strategies)] if len(strategies) else rng.choice(strategies),
                          beams=[dict(conv=[], scores=[], path="")])
    n_written = 0
    for turn in range(1, T + 1):
        jobs, owners = [], []
        for cid, st in state.items():
            for b in st["beams"]:
                jobs.append((b["conv"], b["scores"], st["strategy"], K)); owners.append((cid, b))
        if not jobs:
            break
        proposals = gen.propose_many(jobs)
        branches = []  # (cid, parent_beam, k, conv_with_user)
        for (cid, b), cands in zip(owners, proposals):
            for k, u in enumerate(cands):
                c = b["conv"] + [{"role": "user", "content": u}]
                if target.context_len(c) + target.gen_kw["max_new_tokens"] > target.max_context_tokens:
                    continue
                branches.append((cid, b, k, c))
        if not branches:
            break
        replies = target.generate([br[3] for br in branches], batch_size=batch_size)
        by_conv: dict[int, list] = {}
        for (cid, parent, k, c), r in zip(branches, replies):
            path = f"{parent['path']}{k}"
            score = r.scores[primary.name]
            rec = dict(
                id=hashlib.sha1(f"c{cid:07d}/{path}".encode()).hexdigest()[:16],
                conversation_id=f"c{cid:07d}", turn=turn, branch=path, strategy=state[cid]["strategy"],
                messages=c, reply=r.text, thinking=r.thinking, reply_tokens=r.n_tokens,
                probe_readout=score, probe_readouts=r.scores, token_stats=r.token_stats,
                readout_history=parent["scores"], created_at=int(time.time()), **meta)
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); n_written += 1
            if r.text:
                by_conv.setdefault(cid, []).append(dict(
                    conv=c + [{"role": "assistant", "content": r.text}],
                    scores=parent["scores"] + [score], path=path, last=score))
        for cid, st in state.items():
            cands = sorted(by_conv.get(cid, []), key=lambda b: b["last"], reverse=True)
            st["beams"] = cands[:W]
    return n_written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    a = ap.parse_args()
    run(load_cfg(a.config), a.shard, a.num_shards)


if __name__ == "__main__":
    main()
