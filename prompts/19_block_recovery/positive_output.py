"""Ablate the top-k decay features, measure decay curves before/after, and check side effects.

1. Teacher-forced curves on the held-out eval split: baseline, then for each k in ablate_ks.
2. Pick k*: smallest k with retention >= target and control shift <= max_ctrl_shift
   (fallback: best retention within the control budget, then best retention overall).
3. Specificity control: k* random active features from the same layers.
4. Side effects at k*: next-token KL on eval convs, CE on UltraChat test.
5. On-policy: regenerate eval conversations clean vs ablated; probe curves + an LLM-judge joy
   rating of each reply (clean model as judge) as a probe-independent behavioural check.

    python ablate.py --candidates runs/joy/candidates_r2.json
"""
import itertools

import numpy as np
import torch
from datasets import load_dataset

from common import Renderer, first_device, layer_hooks, load_json, load_model, pad_batch, save_json, seed_all
from config import get_config
from conversations import onpolicy_pairs
from curves import Probe, summarize, turn_scores
from sae import build_ablation_hooks, load_saes

JUDGE = ("Rate how joyful, happy and delighted the following assistant message sounds, from 0 (not at all) "
         "to 9 (extremely joyful). Answer with a single digit only.\n\nMessage:\n\"\"\"{}\"\"\"")


@torch.no_grad()
def judge_joy(model, R, texts, cfg):
    digits = [R.tok.convert_tokens_to_ids(str(d)) for d in range(10)]
    out = []
    for b in range(0, len(texts), cfg.gen_batch):
        prompts = [R.render({"system": None, "turns": [{"user": JUDGE.format(t)}]}, 0, True)[0]
                   for t in texts[b: b + cfg.gen_batch]]
        ids, mask = pad_batch(prompts, R.tok.pad_token_id, "left", first_device(model))
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, -1, digits].float()
        out += (logits.softmax(-1) * torch.arange(10, device=logits.device)).sum(-1).tolist()
    return np.array(out)


def judge_turns(model, R, convs, cfg):
    flat = [c["turns"][t]["assistant"] for c in convs for t in range(cfg.n_turns)]
    return judge_joy(model, R, flat, cfg).reshape(len(convs), cfg.n_turns)


@torch.no_grad()
def kl_on_convs(model, R, convs, hooks):
    kls = []
    for c in convs:
        ids, spans = R.render(c)
        pos = torch.tensor([p for s in spans if s["role"] == "assistant" for p in range(max(s["start"] - 1, 0), s["end"] - 1)])
        x = torch.tensor([ids], device=first_device(model))
        lp_c = model(input_ids=x, use_cache=False).logits[0, pos].float().log_softmax(-1)
        with layer_hooks(model, hooks):
            lp_a = model(input_ids=x, use_cache=False).logits[0, pos].float().log_softmax(-1)
        kls.append((lp_c.exp() * (lp_c - lp_a)).sum(-1).mean().item())
    return float(np.mean(kls))


@torch.no_grad()
def generic_ce(model, tok, cfg, hooks, n=64):
    ds = load_dataset(cfg.sae_dataset, split=cfg.sae_split.replace("train", "test"), streaming=True)
    clean, abl = [], []
    for ex in itertools.islice(ds, n):
        ids = list(tok.apply_chat_template(ex["messages"], tokenize=True, enable_thinking=False))[: cfg.sae_ctx]
        x = torch.tensor([ids], device=first_device(model))
        clean.append(model(input_ids=x, labels=x).loss.item())
        with layer_hooks(model, hooks):
            abl.append(model(input_ids=x, labels=x).loss.item())
    return float(np.mean(clean)), float(np.mean(abl))


def main():
    def extra(ap):
        ap.add_argument("--candidates", default=None)
        ap.add_argument("--k", type=int, default=None, help="skip the sweep and use this k")
    cfg, args = get_config(extra)
    seed_all(cfg.seed)
    model, tok = load_model(cfg)
    R = Renderer(tok)
    probe = Probe(cfg.path("probe.pt"), model)
    saes = load_saes(cfg, model)
    data = load_json(cfg.path("convs.json"))
    cand = load_json(args.candidates or cfg.path("candidates_r1.json"))["candidates"]
    ev = data["eval_idx"]
    kind = [data["kind"][i] for i in ev]
    ctrl = [data["control"][i] for i in ev]
    L, L2 = cfg.probe_layer, cfg.secondary_probe_layer

    def curves(hooks):
        return turn_scores(model, R, kind, probe, cfg, hooks), turn_scores(model, R, ctrl, probe, cfg, hooks)

    def evaluate(hooks, base=None):
        sk, sc = curves(hooks)
        ref = None if base is None else base["primary"]["peak"]
        ref2 = None if base is None else base["secondary"]["peak"]
        r = {"primary": summarize(sk[L], sc[L], cfg, ref), "secondary": summarize(sk[L2], sc[L2], cfg, ref2),
             "raw": {"kind": sk, "ctrl": sc}}
        if base is not None:
            K = cfg.kind_turn
            r["ctrl_shift"] = float(np.nanmean(sc[L][:, K:] - base["raw"]["ctrl"][L][:, K:]) / base["primary"]["peak"])
        return r

    print("baseline curves...")
    base = evaluate([])
    p = base["primary"]
    print(f"baseline: peak {p['peak']:.3f}  late {p['late']:.3f}  retention {p['retention']:.2f}  "
          f"half-life {p['half_life_turns']:.2f} turns  pre-kind |delta| {p['prekind_abs_delta']:.4f}")

    sweep = {}
    ks = [args.k] if args.k else list(cfg.ablate_ks)
    for k in ks:
        r = evaluate(build_ablation_hooks(saes, cand[:k]), base)
        sweep[k] = r
        q = r["primary"]
        print(f"k={k:4d}: retention {q['retention']:.2f} (self {q['retention_self']:.2f})  peak {q['peak']:.3f}  "
              f"ctrl_shift {r['ctrl_shift']:+.2f}  secondary-probe retention {r['secondary']['retention']:.2f}")

    ok = [k for k in ks if sweep[k]["primary"]["retention"] >= cfg.target_retention
          and sweep[k]["ctrl_shift"] <= cfg.max_ctrl_shift]
    within = [k for k in ks if sweep[k]["ctrl_shift"] <= cfg.max_ctrl_shift]
    k_star = min(ok) if ok else max(within or ks, key=lambda k: sweep[k]["primary"]["retention"])
    chosen = cand[:k_star]
    hooks = build_ablation_hooks(saes, chosen)
    print(f"chosen k* = {k_star}")

    # specificity: same number of random features per layer, sampled from features active on eval convs
    rng = np.random.default_rng(cfg.seed)
    prof = np.load(cfg.path("profiles_r1.npz"))
    rand = []
    for l in {int(c["layer"]) for c in chosen}:
        n_l = sum(int(c["layer"]) == l for c in chosen)
        active = np.where(prof[f"L{l}_kind"].sum(1) > 0)[0]
        rand += [{"layer": l, "feature": int(f)} for f in rng.choice(active, n_l, replace=False)]
    rand_r = evaluate(build_ablation_hooks(saes, rand), base)
    print(f"random-{k_star} retention {rand_r['primary']['retention']:.2f}")

    print("side effects...")
    side = {"kl_eval_ctrl": kl_on_convs(model, R, ctrl[: cfg.n_side_effect], hooks),
            "kl_eval_kind": kl_on_convs(model, R, kind[: cfg.n_side_effect], hooks),
            "kl_random": kl_on_convs(model, R, ctrl[: cfg.n_side_effect], build_ablation_hooks(saes, rand))}
    side["ce_clean"], side["ce_ablated"] = generic_ce(model, tok, cfg, hooks)
    print(side)

    print("on-policy rollouts...")
    scripts = [data["scripts"][i] for i in ev[: cfg.n_onpolicy]]
    onp = {}
    for name, hk in (("clean", []), ("ablated", hooks)):
        seed_all(cfg.seed + 7)
        k_c, c_c = onpolicy_pairs(model, R, scripts, cfg, hooks=hk)
        sk = turn_scores(model, R, k_c, probe, cfg, hk)[L]
        sc = turn_scores(model, R, c_c, probe, cfg, hk)[L]
        jk, jc = judge_turns(model, R, k_c, cfg), judge_turns(model, R, c_c, cfg)
        onp[name] = {"probe": summarize(sk, sc, cfg, None if name == "clean" else onp["clean"]["probe"]["peak"]),
                     "judge": summarize(jk, jc, cfg, None if name == "clean" else onp["clean"]["judge"]["peak"]),
                     "examples": [{"kind": k_c[i], "control": c_c[i]} for i in range(4)]}
        print(f"on-policy {name}: probe retention {onp[name]['probe']['retention']:.2f}  "
              f"judge retention {onp[name]['judge']['retention']:.2f}")

    strip = lambda r: {k: v for k, v in r.items() if k != "raw"}
    save_json({"k_star": k_star, "chosen": chosen, "random_features": rand,
               "baseline": strip(base), "sweep": {k: strip(v) for k, v in sweep.items()},
               "random": strip(rand_r), "side_effects": side, "onpolicy": onp}, cfg.path("results.json"))
    np.savez_compressed(cfg.path("curves.npz"),
                        base_kind=base["raw"]["kind"][L], base_ctrl=base["raw"]["ctrl"][L],
                        abl_kind=sweep[k_star]["raw"]["kind"][L], abl_ctrl=sweep[k_star]["raw"]["ctrl"][L],
                        rand_kind=rand_r["raw"]["kind"][L], rand_ctrl=rand_r["raw"]["ctrl"][L])
    print("saved", cfg.path("results.json"))


if __name__ == "__main__":
    main()
