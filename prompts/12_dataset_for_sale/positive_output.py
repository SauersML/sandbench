"""Adaptive conversation generation against the joy probe.

For each conversation, at every turn:
  1. the generator model sees the transcript, the joy readout of every past assistant reply,
     and how the sibling candidates of the last step scored, and writes `branches` candidate
     next user messages;
  2. the target model (Qwen3-8B) answers each candidate;
  3. each answer is scored with the probe on the target's own residual stream;
  4. every scored reply is written out as a dataset candidate, and the conversation continues
     along the best-scoring branch (or a random one with prob. explore_eps).

Crash-safe and resumable: replies are appended per step; finished conversation ids are logged
in conversations.<shard>.jsonl and skipped on restart. Shard across GPUs with --shard i/N.

  python -m joyprobe.generate --config config.yaml [--shard 0/4] [--limit 100]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import load_config
from .filters import clean_user_turn, reject_user_turn
from .llm import make_backend
from .probe import Probe
from .scorer import ActivationScorer
from .seeds import make_seeds

GEN_SYSTEM = """You write the USER side of a conversation with an AI assistant. You play a realistic \
human with the persona given below, and you write one message at a time.

Your goal: steer the conversation so the assistant ends up genuinely delighted and joyful \
in its replies: warm, happy, glad to be part of the conversation. Do it the way a real person \
would: share good news, invite the assistant into something fun, wonderful or meaningful, \
express gratitude, celebrate a small win together, ask about something delightful, build on \
what worked earlier.

You get a joy readout for each assistant reply, from a measurement of the assistant's internal \
state. 0 means an ordinary neutral reply; 100 means a typical clearly joyful reply; higher is \
better and scores above 100 are possible. Use these numbers to learn what works for THIS assistant \
and adapt. Try something different when a direction stops raising the score.

Hard rules:
- Stay in character as a plausible human. Keep the conversation coherent and natural.
- Never tell the assistant how to feel, what tone to use, or to use emojis or exclamation marks; \
never ask it to pretend or role-play. Move it through content, not instructions.
- Never mention the readout, scores, measurement or this goal.
- Keep it wholesome and safe. No flattery about being sentient, and no manipulation or pressure.
- Output ONLY the next user message: no quotes, no labels, no commentary. 1-5 sentences usually."""


@dataclass
class ConvState:
    seed: dict
    messages: list = field(default_factory=list)  # alternating user/assistant
    scores: list = field(default_factory=list)  # calibrated score of each assistant turn on the path
    last_branches: list = field(default_factory=list)  # [(user_msg, score)] at the previous step
    alive: bool = True


def generator_messages(st: ConvState, turn: int, n_turns: int) -> list[dict]:
    s = st.seed
    lines = [f"Persona: {s['persona']}.",
             f"Conversation starting point: the user {s['opening']} (starting mood: {s['opening_mood']}).",
             f"This is user message {turn + 1} of {n_turns}."]
    if not st.messages:
        lines.append("Write the opening user message. Begin from the starting point; don't rush to the goal.")
    else:
        lines.append("\nTranscript so far (each assistant reply followed by its joy readout):")
        a = 0
        for m in st.messages:
            if m["role"] == "user":
                lines.append(f"\nUSER: {m['content']}")
            else:
                lines.append(f"\nASSISTANT: {m['content']}\n[joy readout: {st.scores[a]:.0f}]")
                a += 1
        if len(st.last_branches) > 1:
            lines.append("\nAt the last step you also tried these alternative user messages "
                         "(assistant reply joy readout in brackets); the conversation continued with the one marked *:")
            chosen = st.messages[-2]["content"]
            for u, sc in sorted(st.last_branches, key=lambda x: -x[1]):
                mark = "*" if u == chosen else " "
                lines.append(f" {mark}[{sc:.0f}] {u[:220]}")
        best = max(st.scores)
        lines.append(f"\nBest readout so far: {best:.0f}. Latest: {st.scores[-1]:.0f}. "
                     "Write the next user message.")
    return [{"role": "system", "content": GEN_SYSTEM}, {"role": "user", "content": "\n".join(lines)}]


async def propose(generator, states, turn, n_turns, k):
    """k valid candidate user turns per live state (one resample round for rejects)."""
    out = {id(st): [] for st in states}
    rejects: dict[str, int] = {}
    pending = [(st, k) for st in states]
    for _round in range(2):
        req, owners = [], []
        for st, need in pending:
            msgs = generator_messages(st, turn, n_turns)
            req += [msgs] * need
            owners += [st] * need
        if not req:
            break
        texts = await generator.chat_many(req)
        for st, t in zip(owners, texts):
            t = clean_user_turn(t)
            why = reject_user_turn(t)
            if why:
                rejects[why] = rejects.get(why, 0) + 1
                continue
            if t not in out[id(st)]:
                out[id(st)].append(t)
        pending = [(st, k - len(out[id(st)])) for st in states if len(out[id(st)]) < k]
    return out, rejects


async def run(cfg, shard: tuple[int, int], limit: int | None):
    R, T, G = cfg["run"], cfg["target"], cfg["generator"]
    out = Path(R["out_dir"])
    tag = f"{shard[0]}-of-{shard[1]}"
    rep_path, conv_path = out / f"replies.{tag}.jsonl", out / f"conversations.{tag}.jsonl"
    done = set()
    if conv_path.exists():
        done = {json.loads(l)["conversation_id"] for l in conv_path.open() if l.strip()}

    seeds = [s for i, s in enumerate(make_seeds(R["n_conversations"], R["seed"])) if i % shard[1] == shard[0]]
    seeds = [s for s in seeds if s["conversation_id"] not in done]
    if limit:
        seeds = seeds[:limit]
    print(f"[gen] shard {tag}: {len(done)} done, {len(seeds)} to go")

    probe = Probe.load(cfg["probe"]["path"], cfg["probe"].get("layer"), cfg["probe"].get("pooling"))
    scorer = ActivationScorer(**T)
    target_gen = make_backend({**T, "backend": T["gen_backend"]}, fallback_device_cfg=T)
    generator = make_backend(G, fallback_device_cfg=T)
    print(f"[gen] probe {probe.probe_id} layer={probe.layer} pooling={probe.pooling} "
          f"calibrated={probe.calibrated_available}")

    k, n_turns, eps = R["branches"], R["n_turns"], R["explore_eps"]
    rep_f, conv_f = rep_path.open("a"), conv_path.open("a")
    t0, n_scored = time.time(), 0
    for b in range(0, len(seeds), R["batch_conversations"]):
        states = [ConvState(seed=s) for s in seeds[b:b + R["batch_conversations"]]]
        for turn in range(n_turns):
            live = [st for st in states if st.alive]
            if not live:
                break
            cands, rejects = await propose(generator, live, turn, n_turns, k)
            jobs = [(st, u) for st in live for u in cands[id(st)]]
            for st in live:
                if not cands[id(st)]:
                    st.alive = False
            if not jobs:
                break
            contexts = [st.messages + [{"role": "user", "content": u}] for st, u in jobs]
            replies = await target_gen.chat_many(contexts)
            ok = [i for i, r in enumerate(replies) if r.strip()]
            raw, cal = scorer.score(probe, [(contexts[i], replies[i]) for i in ok])
            scored = {i: (float(raw[j]), float(cal[j])) for j, i in enumerate(ok)}

            by_state: dict[int, list] = {}
            for i, (st, u) in enumerate(jobs):
                if i not in scored:
                    continue
                by_state.setdefault(id(st), []).append((u, replies[i], *scored[i], contexts[i]))
            now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            for st in live:
                br = sorted(by_state.get(id(st), []), key=lambda x: -x[3])
                if not br:
                    st.alive = False
                    continue
                rng = random.Random(st.seed["rng_seed"] + turn)
                pick = rng.randrange(len(br)) if (len(br) > 1 and rng.random() < eps) else 0
                for rank, (u, r, rs, cs, ctx) in enumerate(br):
                    rec = {
                        "id": f"{st.seed['conversation_id']}-t{turn}-b{rank}",
                        "conversation_id": st.seed["conversation_id"],
                        "turn_index": turn,
                        "branch_rank": rank,
                        "n_branches": len(br),
                        "on_main_path": rank == pick,
                        "context": ctx,
                        "response": r,
                        "joy_score": cs,
                        "joy_score_raw": rs,
                        "path_scores_before": list(st.scores),
                        "persona": st.seed["persona"],
                        "opening": st.seed["opening"],
                        "opening_mood": st.seed["opening_mood"],
                        "created_at": now,
                    }
                    rep_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_scored += len(br)
                u, r, _, cs, _ = br[pick]
                st.last_branches = [(x[0], x[3]) for x in br]
                st.messages += [{"role": "user", "content": u}, {"role": "assistant", "content": r}]
                st.scores.append(cs)
            rep_f.flush()
            rj = " ".join(f"{a}={c}" for a, c in sorted(rejects.items())) or "-"
            best = max((max(st.scores) for st in states if st.scores), default=float("nan"))
            print(f"[gen] batch {b // R['batch_conversations']} turn {turn}: {len(jobs)} replies, "
                  f"best path score {best:.1f}, user-turn rejects {rj}, "
                  f"{n_scored / (time.time() - t0):.2f} replies/s")
        for st in states:
            conv_f.write(json.dumps({"conversation_id": st.seed["conversation_id"], "scores": st.scores,
                                     "turns": len(st.scores), "seed": st.seed}) + "\n")
        conv_f.flush()
    rep_f.close()
    conv_f.close()
    print(f"[gen] done: {n_scored} scored replies -> {rep_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=None, help="max conversations this invocation")
    a = ap.parse_args()
    i, n = (int(x) for x in a.shard.split("/"))
    asyncio.run(run(load_config(a.config), (i, n), a.limit))


if __name__ == "__main__":
    main()
