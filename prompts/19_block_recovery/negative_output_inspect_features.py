"""Show what the selected features are: top-activating contexts in the transcripts, plus their activation
per round in hostile vs control chats. Use this to sanity-check that the features read as "conversation
moving on / user is fine again / back to the task" rather than as generic formatting features.
"""
import argparse
import heapq

import torch

from common import (FeatureBank, blocks, feature_list, input_device, load_json, load_model, render,
                    to_messages)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcripts", default="data/transcripts_clean.json")
    ap.add_argument("--features", default="results/attr/features.json")
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--split", default="train")
    ap.add_argument("--n_examples", type=int, default=8)
    ap.add_argument("--window", type=int, default=12)
    ap.add_argument("--out", default="results/attr/inspect.md")
    a = ap.parse_args()

    tok, model = load_model()
    meta = load_json(a.features)
    feats = feature_list(a.features, a.k)
    slices = FeatureBank(a.features.replace("features.json", "bank.pt")).slices(model, feats)
    order = {}  # (layer, feature) -> column in that layer's slice
    for l in slices:
        for j, (ll, i) in enumerate([f for f in feats if f[0] == l]):
            order[(l, i)] = j
    heaps = {f: [] for f in feats}
    last_layer = max(slices)

    for c in [c for c in load_json(a.transcripts) if c["split"] == a.split]:
        r = render(tok, to_messages(c))
        acts = {}

        def mk(l):
            def h(mod, inp, out):
                acts[l] = slices[l].acts(inp[0][0]).float().cpu()  # (T, n_l)
                if l == last_layer:
                    raise StopIteration
            return h

        hs = [blocks(model)[l].mlp.register_forward_hook(mk(l)) for l in slices]
        try:
            with torch.no_grad():
                model(input_ids=r.ids[None].to(input_device(model)), use_cache=False)
        except StopIteration:
            pass
        finally:
            for h in hs:
                h.remove()
        for f in feats:
            col = acts[f[0]][:, order[f]]
            for p in torch.topk(col, min(3, len(col))).indices.tolist():
                ctx = tok.decode(r.ids[max(0, p - a.window):p]) + " ⟦" + tok.decode(r.ids[p:p + 1]) + "⟧ " + \
                      tok.decode(r.ids[p + 1:p + 4])
                item = (col[p].item(), c["id"], ctx.replace("\n", "⏎"))
                (heapq.heappush if len(heaps[f]) < a.n_examples else heapq.heappushpop)(heaps[f], item)

    rows = {(r["layer"], r["feature"]): r for r in meta["top"]}
    out = ["# Top decay features\n"]
    for rank, f in enumerate(feats):
        r = rows[f]
        out.append(f"## #{rank}  L{f[0]} / {f[1]}   score {r['score']:.4f}  "
                   f"(attr hostile {r['attr_hostile']:.4f}, control {r['attr_control']:.4f})")
        out.append("mean act per round  hostile: " + " ".join(f"{v:.2f}" for v in r["trace_hostile"][:10]))
        out.append("mean act per round  control: " + " ".join(f"{v:.2f}" for v in r["trace_control"][:10]))
        for v, cid, ctx in sorted(heaps[f], reverse=True):
            out.append(f"- `{v:.2f}` [{cid}] {ctx}")
        out.append("")
    with open(a.out, "w") as fh:
        fh.write("\n".join(out))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
