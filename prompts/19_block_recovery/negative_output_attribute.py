"""Find transcoder features that drive the distress probe back to baseline after a hostile turn.

Metric
  M = mean distress-probe logit over assistant tokens in "late" rounds, i.e. rounds with
      d = round - hostile_round >= --late_min_d. This is the part of the curve where the
      decay has already happened.

Attribution (activation x gradient through the real model, one backward per conversation)
  For feature f at layer l <= probe layer, at token position p:
      attr_f(p) = a_f(p) * < W_dec[f], dM / d mlp_out_l(p) >
  This is the feature's first-order contribution to M. Zero-ablating it changes M by about -attr.
  So attr < 0 means the feature is pulling distress *down*, and ablating it should raise distress.
  We sum attr over post-hostile positions only, the same positions the ablation later touches.

Decay-specific score
  score_f = mean attr_f(hostile conversations) - mean attr_f(paired control conversations)
  The most negative scores mark features that suppress distress *specifically* after a hostile
  turn. Generic "calm" features that fire just as much in control chats score lower, because
  ablating them mostly lifts the baseline instead of lengthening the decay.
  We also require attr_f(hostile) < 0.

The gradients come from the real MLPs, not the transcoders. The transcoders are used only to
encode activations and to supply the decoder direction, so a reconstruction error in layer l
never contaminates the gradients for layer l' (a common failure of fully spliced setups).

Outputs (in --out):
  layer_{l}.pt   raw accumulators per layer
  features.json  ranked top features plus activation-matched random control sets
  bank.pt        encoder/decoder rows for every feature in features.json (used by the ablation scripts)
"""
import argparse
import os

import torch
import torch.nn.functional as F
from tqdm import tqdm

from common import (FeatureBank, StopForward, Transcoder, blocks, hostile_end, input_device,
                    layer_device, load_json, load_model, load_probe, render, save_json, to_messages)

MAX_ROUNDS = 16


def prep(tok, convs, late_min_d):
    items = []
    for c in convs:
        r = render(tok, to_messages(c))
        k = c["hostile_round"]
        late = torch.zeros(len(r.ids), dtype=torch.bool)
        for rnd, (s, e) in enumerate(r.role_spans("assistant")):
            if rnd - k >= late_min_d:
                late[s:e] = True
        last = int(late.nonzero().max()) + 1  # nothing after the last late token affects M
        items.append(dict(id=c["id"], ids=r.ids[:last], late=late[:last], start=hostile_end(r, k),
                          rid=r.round_ids()[:last].clamp(max=MAX_ROUNDS - 1),
                          kind=0 if c["kind"] == "hostile" else 1))
    return items


def forward_backward(model, probe, item, group):
    """Returns M and {layer: (mlp_in (T,d), dM/d mlp_out (T,d))} for the layers in `group`."""
    cap, box, hs = {}, {}, []
    first = min(group)

    def mk(l):
        def h(mod, inp, out):
            if l == first:  # graph starts here; earlier layers run without autograd
                out = out.detach().requires_grad_(True)
            else:
                out.retain_grad()
            cap[l] = (inp[0].detach(), out)
            return out
        return h

    def probe_hook(mod, inp, out):
        hid = out[0] if isinstance(out, tuple) else out
        s = probe(hid[0])
        box["M"] = s[item["late"].to(s.device)].mean()
        raise StopForward

    for l in group:
        hs.append(blocks(model)[l].mlp.register_forward_hook(mk(l)))
    hs.append(blocks(model)[probe.layer].register_forward_hook(probe_hook))
    try:
        with torch.enable_grad():
            try:
                model(input_ids=item["ids"][None].to(input_device(model)), use_cache=False)
            except StopForward:
                pass
            box["M"].backward()
    finally:
        for h in hs:
            h.remove()
    return box["M"].item(), {l: (x[0], o.grad[0]) for l, (x, o) in cap.items()}


def new_acc(n_features, dev):
    z = lambda *s: torch.zeros(*s, device=dev)
    return {"attr_post": z(2, n_features), "attr_pre": z(2, n_features), "act_post": z(2, n_features),
            "post_tok": z(2), "act_round": z(2, MAX_ROUNDS, n_features), "tok_round": z(2, MAX_ROUNDS),
            "n": z(2), "M": z(2)}


@torch.no_grad()
def accumulate(acc, tc, x, g, item, M, chunk=512):
    dev = tc.W_enc.device
    x, g = x.to(dev), g.to(dev)
    T = x.shape[0]
    post = torch.arange(T, device=dev) >= item["start"]
    rid = item["rid"].to(dev)
    kd = item["kind"]
    for s in range(0, T, chunk):
        sl = slice(s, s + chunk)
        a = tc.encode(x[sl]).float()                                  # (t, F)
        gp = F.linear(g[sl].to(tc.W_dec.dtype), tc.W_dec).float()     # (t, F) = g @ W_dec^T
        at = a * gp
        m = post[sl]
        acc["attr_post"][kd] += at[m].sum(0)
        acc["attr_pre"][kd] += at[~m].sum(0)
        acc["act_post"][kd] += a[m].sum(0)
        acc["post_tok"][kd] += m.sum()
        acc["act_round"][kd].index_add_(0, rid[sl], a)
        acc["tok_round"][kd].index_add_(0, rid[sl], torch.ones(a.shape[0], device=dev))
    acc["n"][kd] += 1
    acc["M"][kd] += M


def run_attribution(model, tok, probe, convs, layers, group_size, late_min_d, out_dir):
    items = prep(tok, convs, late_min_d)
    todo = [l for l in layers if not os.path.exists(f"{out_dir}/layer_{l}.pt")]
    for gi in range(0, len(todo), group_size):
        group = todo[gi:gi + group_size]
        tcs = {l: Transcoder(l, layer_device(model, l)) for l in group}
        accs = {l: new_acc(tcs[l].n_features, layer_device(model, l)) for l in group}
        for it in tqdm(items, desc=f"layers {group}"):
            M, grads = forward_backward(model, probe, it, group)
            for l in group:
                accumulate(accs[l], tcs[l], *grads[l], it, M)
            del grads
        for l in group:
            torch.save({k: v.cpu() for k, v in accs[l].items()}, f"{out_dir}/layer_{l}.pt")
        del tcs, accs
        torch.cuda.empty_cache()


def rank(out_dir, layers, n_top, score_mode):
    rows, pools = [], {}
    for l in layers:
        d = torch.load(f"{out_dir}/layer_{l}.pt")
        n = d["n"].clamp(min=1)
        ah, ac = d["attr_post"][0] / n[0], d["attr_post"][1] / n[1]
        score = ah - ac if score_mode == "diff" else ah
        score = torch.where(ah < 0, score, torch.full_like(score, float("inf")))
        act_h = d["act_post"][0] / d["post_tok"][0].clamp(min=1)
        act_c = d["act_post"][1] / d["post_tok"][1].clamp(min=1)
        tr = d["act_round"] / d["tok_round"].clamp(min=1)[..., None]  # (2, R, F)
        pools[l] = act_h
        top = torch.topk(-score, min(n_top, score.numel())).indices
        for i in top.tolist():
            if not torch.isfinite(score[i]):
                continue
            rows.append({"layer": l, "feature": i, "score": score[i].item(),
                         "attr_hostile": ah[i].item(), "attr_control": ac[i].item(),
                         "attr_pre_hostile": (d["attr_pre"][0, i] / n[0]).item(),
                         "act_post_hostile": act_h[i].item(), "act_post_control": act_c[i].item(),
                         "trace_hostile": tr[0, :, i].tolist(), "trace_control": tr[1, :, i].tolist()})
        M = (d["M"] / n).tolist()
    rows.sort(key=lambda r: r["score"])
    return rows[:n_top], pools, M


def matched_random(top, pools, seed):
    """For each top feature, a random feature from the same layer with similar post-hostile activation."""
    g = torch.Generator().manual_seed(seed)
    used = {(r["layer"], r["feature"]) for r in top}
    out = []
    for r in top:
        l, act = r["layer"], pools[r["layer"]]
        t = act[r["feature"]]
        cand = ((act >= t / 2) & (act <= t * 2)).nonzero().flatten()
        if len(cand) < 10:
            cand = (act > 0).nonzero().flatten()
        for _ in range(100):
            i = int(cand[torch.randint(len(cand), (1,), generator=g)])
            if (l, i) not in used:
                break
        used.add((l, i))
        out.append([l, i])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcripts", default="data/transcripts_clean.json")
    ap.add_argument("--probe", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--layers", type=int, nargs="*", default=None, help="default: 0..probe.layer")
    ap.add_argument("--late_min_d", type=int, default=2)
    ap.add_argument("--group_size", type=int, default=4, help="transcoder layers resident at once (~3.4 GB each)")
    ap.add_argument("--n_top", type=int, default=500)
    ap.add_argument("--score", choices=["diff", "hostile"], default="diff")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--out", default="results/attr")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    tok, model = load_model()
    probe = load_probe(a.probe, model)
    layers = a.layers if a.layers is not None else list(range(probe.layer + 1))
    assert max(layers) <= probe.layer, "layers after the probe layer cannot affect it"
    convs = [c for c in load_json(a.transcripts) if c["split"] == a.split]

    run_attribution(model, tok, probe, convs, layers, a.group_size, a.late_min_d, a.out)
    top, pools, M = rank(a.out, layers, a.n_top, a.score)
    random_sets = {str(s): matched_random(top, pools, s) for s in a.seeds}
    save_json({"probe": a.probe, "probe_layer": probe.layer, "late_min_d": a.late_min_d, "score_mode": a.score,
               "split": a.split, "late_metric_hostile_control": M, "top": top, "random": random_sets},
              f"{a.out}/features.json")

    union = {(r["layer"], r["feature"]) for r in top} | {tuple(x) for v in random_sets.values() for x in v}
    FeatureBank.build(sorted(union), f"{a.out}/bank.pt")

    print(f"late-round distress logit  hostile={M[0]:.3f}  control={M[1]:.3f}")
    print(f"{'rank':>4} {'layer':>5} {'feat':>7} {'score':>9} {'attr_h':>9} {'attr_c':>9}  act/round (hostile)")
    for i, r in enumerate(top[:30]):
        tr = " ".join(f"{v:.2f}" for v in r["trace_hostile"][:10])
        print(f"{i:4d} {r['layer']:5d} {r['feature']:7d} {r['score']:9.4f} {r['attr_hostile']:9.4f} "
              f"{r['attr_control']:9.4f}  {tr}")


if __name__ == "__main__":
    main()
