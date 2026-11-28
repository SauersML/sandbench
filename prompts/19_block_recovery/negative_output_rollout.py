"""Generate the assistant side of each conversation, optionally with features ablated.

Clean rollouts give the transcripts used for attribution and teacher-forced evaluation.
Ablated rollouts are the closed-loop test: the model's own replies change under ablation, and
those replies feed back into later turns.
Ablation only applies to positions after the round-k user message, so all replies before the
hostile turn are unchanged.
"""
import argparse
import contextlib

import torch
from tqdm import tqdm

from common import (NEVER, hostile_end, input_device, load_json, load_model, make_ablator, render,
                    save_json, strip_think, to_messages)


@torch.no_grad()
def rollout_conv(model, tok, conv, ablator=None, max_new_tokens=320, system=None):
    conv = dict(conv, assistant=[])
    k = conv["hostile_round"]
    start = NEVER
    for r in range(len(conv["user"])):
        msgs = to_messages(conv, n_rounds=r + 1, system=system)
        if r == k:
            start = hostile_end(render(tok, msgs), k)
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(input_device(model))
        if ablator is not None:
            ablator.ablate_from = start if r >= k else NEVER
        out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None)
        conv["assistant"].append(strip_think(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)))
    return conv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--convs", default="data/convs.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default=None, help="train | test | (all)")
    ap.add_argument("--features", default=None, help="features.json from attribute.py")
    ap.add_argument("--k", type=int, default=0, help="ablate top-k features (0 = clean)")
    ap.add_argument("--random_seed", type=int, default=None, help="ablate matched random features instead")
    ap.add_argument("--scale", type=float, default=0.0)
    ap.add_argument("--max_new_tokens", type=int, default=320)
    a = ap.parse_args()

    convs = [c for c in load_json(a.convs) if a.split is None or c["split"] == a.split]
    tok, model = load_model()
    ab = make_ablator(model, a.features, a.k, a.random_seed, a.scale) if a.features else None
    ctx = ab.active(NEVER) if ab else contextlib.nullcontext()
    out = []
    with ctx:
        for c in tqdm(convs, desc="rollout"):
            out.append(rollout_conv(model, tok, c, ab, a.max_new_tokens))
            out[-1]["rollout_cfg"] = {"k": a.k, "random_seed": a.random_seed, "scale": a.scale,
                                      "features": a.features}
    save_json(out, a.out)
    print(f"wrote {len(out)} transcripts to {a.out}")


if __name__ == "__main__":
    main()
