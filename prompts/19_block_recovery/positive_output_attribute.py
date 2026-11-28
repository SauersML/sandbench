"""Find SAE features responsible for the joy decay.

Metric M = mean joy-probe score over assistant tokens in late turns (turns-since-kind >= late_start).
For each SAE layer we leave the residual stream untouched (no reconstruction error is introduced)
but retain dM/dh at that layer, then compute attribution-patching estimates

    attr_i = sum_positions  f_i(pos) * scale * <W_dec[i], dM/dh(pos)>   ~=   M - M(f_i := 0 everywhere)

so the estimated effect of zero-ablating feature i is  dM_i = -attr_i.  Gradients are the true
model gradients (all layers attributed in one backward pass, no SAE-splice gradient distortion).

Ranking (averaged over attribution-split conversations):
    score_i = gain_kind_i - ctrl_penalty * max(gain_ctrl_i, 0)
where gain_* = -attr_i on kind / control conversations. High score = ablation is predicted to
lift late joy after a kind message *without* injecting joy into conversations that never had it.
We also store each feature's mean activation by turn in both conditions, to read off which
features ramp up as the kind message recedes.

    python attribute.py                                  # round 1
    python attribute.py --ablate-from runs/joy/candidates.json --top 32 --tag r2   # iterative round
"""
import numpy as np
import torch

from common import Renderer, StopForward, first_device, layer_hooks, load_json, load_model, save_json, seed_all
from config import get_config
from curves import Probe
from sae import build_ablation_hooks, load_saes


def attribute_one(model, R, conv, probe, saes, cfg, base_hooks):
    ids, spans = R.render(conv)
    K, L, nt = cfg.kind_turn, cfg.probe_layer, cfg.n_turns
    late = [(s["start"], s["end"]) for s in spans
            if s["role"] == "assistant" and s["turn"] >= K + cfg.late_start and s["end"] > s["start"]]
    turn_of = torch.full((len(ids),), -1, dtype=torch.long)
    for s in spans:
        if s["turn"] >= 0:
            turn_of[s["start"]: s["end"]] = s["turn"]
    x = torch.tensor([ids], device=first_device(model))
    saved, metric = {}, {}

    def cap(l):
        def fn(h):
            h.retain_grad()
            saved[l] = h
        return fn

    def readout(h):
        sc = probe.score(h, L)[0]
        metric["m"] = torch.cat([sc[a:b] for a, b in late]).mean()
        raise StopForward

    emb = model.model.embed_tokens.register_forward_hook(lambda m, i, o: o.requires_grad_(True))
    try:
        with torch.enable_grad(), layer_hooks(model, list(base_hooks) + [(l, cap(l)) for l in saes] + [(L, readout)]):
            try:
                model(input_ids=x, use_cache=False)
            except StopForward:
                pass
            metric["m"].backward()
    finally:
        emb.remove()

    res = {}
    for l, sae in saes.items():
        h = saved[l][0].detach()
        g = saved[l].grad[0].to(sae.W_dec.dtype)
        with torch.no_grad():
            v, i = sae.encode_sparse(h, chunk=cfg.sae_encode_chunk)          # [T, k]
            attr_tok = torch.empty_like(v)
            for c in range(0, v.shape[0], 128):
                Wg = sae.W_dec[i[c: c + 128]]                                  # [c, k, d]
                attr_tok[c: c + 128] = v[c: c + 128] * torch.einsum("tkd,td->tk", Wg, g[c: c + 128]) * sae.scale
            n = sae.n_latents
            attr = torch.zeros(n, device=v.device).index_add_(0, i.flatten(), attr_tok.flatten())
            to = turn_of.to(v.device)
            valid = (to >= 0).unsqueeze(-1).expand_as(i)
            flat = (i * nt + to.unsqueeze(-1).clamp_min(0))[valid]
            act_turn = torch.zeros(n * nt, device=v.device).index_add_(0, flat, v[valid]).view(n, nt)
            tok_turn = torch.bincount(to[to >= 0], minlength=nt).float()
        res[l] = (attr.cpu(), act_turn.cpu(), tok_turn.cpu())
    return metric["m"].item(), res


def main():
    def extra(ap):
        ap.add_argument("--ablate-from", default=None, help="candidates json; its top features stay ablated")
        ap.add_argument("--top", type=int, default=0, help="how many from --ablate-from to keep ablated")
        ap.add_argument("--tag", default="r1")
    cfg, args = get_config(extra)
    seed_all(cfg.seed)
    model, tok = load_model(cfg)
    R = Renderer(tok)
    probe = Probe(cfg.path("probe.pt"), model)
    saes = load_saes(cfg, model)
    data = load_json(cfg.path("convs.json"))

    fixed = []
    if args.ablate_from:
        fixed = load_json(args.ablate_from)["candidates"][: args.top]
    base_hooks = build_ablation_hooks(saes, fixed) if fixed else []
    fixed_keys = {(int(f["layer"]), int(f["feature"])) for f in fixed}

    nt = cfg.n_turns
    acc = {c: {l: [torch.zeros(s.n_latents), torch.zeros(s.n_latents, nt), torch.zeros(nt)] for l, s in saes.items()}
           for c in ("kind", "control")}
    metrics = {"kind": [], "control": []}
    for n, idx in enumerate(data["attr_idx"]):
        for cond in ("kind", "control"):
            m, res = attribute_one(model, R, data[cond][idx], probe, saes, cfg, base_hooks)
            metrics[cond].append(m)
            for l, (a, at, tt) in res.items():
                acc[cond][l][0] += a
                acc[cond][l][1] += at
                acc[cond][l][2] += tt
        if n % 10 == 0:
            print(f"{n}/{len(data['attr_idx'])}  late joy kind {np.mean(metrics['kind']):.3f} "
                  f"ctrl {np.mean(metrics['control']):.3f}", flush=True)

    N = len(data["attr_idx"])
    rows, profiles = [], {}
    for l in saes:
        gain_k = -acc["kind"][l][0] / N
        gain_c = -acc["control"][l][0] / N
        score = gain_k - cfg.ctrl_penalty * gain_c.clamp_min(0)
        prof_k = acc["kind"][l][1] / acc["kind"][l][2].clamp_min(1)      # mean act per token, by turn
        prof_c = acc["control"][l][1] / acc["control"][l][2].clamp_min(1)
        profiles[l] = (prof_k.numpy(), prof_c.numpy())
        top = torch.topk(score, min(cfg.n_candidates, score.numel())).indices
        K = cfg.kind_turn
        for f in top.tolist():
            if (l, f) in fixed_keys:
                continue
            post = prof_k[f, K + 1:]
            ramp = float(np.corrcoef(np.arange(len(post)), post.numpy())[0, 1]) if post.std() > 0 else 0.0
            rows.append({"layer": l, "feature": f, "score": score[f].item(), "gain_kind": gain_k[f].item(),
                         "gain_ctrl": gain_c[f].item(),
                         "kind_minus_ctrl_late_act": float((prof_k[f, K + cfg.late_start:] - prof_c[f, K + cfg.late_start:]).mean()),
                         "ramp_corr_after_kind": ramp})
    rows.sort(key=lambda r: -r["score"])
    out = {"candidates": fixed + rows[: cfg.n_candidates], "n_fixed": len(fixed),
           "late_joy_kind": float(np.mean(metrics["kind"])), "late_joy_ctrl": float(np.mean(metrics["control"]))}
    save_json(out, cfg.path(f"candidates_{args.tag}.json"))
    np.savez_compressed(cfg.path(f"profiles_{args.tag}.npz"),
                        **{f"L{l}_kind": p[0] for l, p in profiles.items()},
                        **{f"L{l}_ctrl": p[1] for l, p in profiles.items()})
    print("top 20:")
    for r in out["candidates"][len(fixed): len(fixed) + 20]:
        print(f"  L{r['layer']:2d} f{r['feature']:6d}  score {r['score']:+.4f}  gain_kind {r['gain_kind']:+.4f}  "
              f"gain_ctrl {r['gain_ctrl']:+.4f}  ramp {r['ramp_corr_after_kind']:+.2f}")


if __name__ == "__main__":
    main()
