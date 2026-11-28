"""Measure distress decay curves, before and after ablation.

Subcommands
  measure  teacher-forced probe scores per assistant turn for one condition -> json
  sweep    clean vs top-k ablation vs matched-random ablation for several k; picks k
  report   table + plots comparing several `measure` outputs against a clean reference

Curve definitions (rounds indexed by d = round - hostile_round; d=0 is the reply to the hostile turn)
  H[p, d], C[p, d]  per-pair distress logits for hostile and control conversations
  excess (own)      e = H - C                   distress attributable to the hostile turn
  excess (vs clean) e = H - C_clean             same, but against the *unablated* baseline
Decay statistics on the mean excess curve, post = e[d >= 0]:
  peak          post[0]
  persistence   mean(post[d >= late_min_d]) / peak    (1.0 = no decay; about 0 = full recovery)
  half_life     first d where excess falls below peak/2 (linear interpolation; inf = never)
  tau           time constant of e(d) = A exp(-d/tau) + c
Side effects of the ablation
  control_shift  mean(C - C_clean) over d >= 0, as a fraction of the clean peak. A large value means
                 the ablation raised distress everywhere, not specifically after hostility.
"""
import argparse
import contextlib
import json
import math
import os

import numpy as np
import torch
from tqdm import tqdm

from common import (hostile_end, load_json, load_model, load_probe, make_ablator, probe_scores, render,
                    save_json, to_messages, turn_scores)


# ----------------------------------------------------------------------------- measurement
def measure(model, tok, probe, convs, ablator=None, readout="mean"):
    rows = []
    for c in tqdm(convs, desc="measure"):
        r = render(tok, to_messages(c))
        start = hostile_end(r, c["hostile_round"])
        ctx = ablator.active(start) if ablator is not None else contextlib.nullcontext()
        with ctx:
            sc = probe_scores(model, r.ids, probe)
        rows.append({"id": c["id"], "pair_id": c["pair_id"], "kind": c["kind"], "k": c["hostile_round"],
                     "turns": turn_scores(sc, r, readout)})
    return rows


def pair_matrices(rows):
    by = {}
    for r in rows:
        by.setdefault(r["pair_id"], {})[r["kind"]] = r
    pids = sorted(p for p, v in by.items() if len(v) == 2)
    R = min(len(by[p][kd]["turns"]) for p in pids for kd in ("hostile", "control"))
    H = np.array([by[p]["hostile"]["turns"][:R] for p in pids])
    C = np.array([by[p]["control"]["turns"][:R] for p in pids])
    k = by[pids[0]]["hostile"]["k"]
    return pids, H, C, np.arange(R) - k


def align(a, b):
    """Restrict two (pids, H, C, d) tuples to their common pairs."""
    common = sorted(set(a[0]) & set(b[0]))
    ia = [a[0].index(p) for p in common]
    ib = [b[0].index(p) for p in common]
    return (common, a[1][ia], a[2][ia], a[3]), (common, b[1][ib], b[2][ib], b[3])


# ----------------------------------------------------------------------------- statistics
def half_life(post):
    p = post[0]
    if not p > 0:
        return float("nan")
    for i in range(1, len(post)):
        if post[i] <= p / 2:
            return (i - 1) + (post[i - 1] - p / 2) / max(post[i - 1] - post[i], 1e-9)
    return float("inf")


def fit_tau(post):
    from scipy.optimize import curve_fit
    d = np.arange(len(post), dtype=float)
    try:
        (A, tau, c), _ = curve_fit(lambda x, A, t, c: A * np.exp(-x / t) + c, d, post,
                                   p0=(post[0] - post[-1], 1.5, post[-1]),
                                   bounds=([-np.inf, 0.05, -np.inf], [np.inf, 1e3, np.inf]), maxfev=20000)
        return float(tau)
    except Exception:
        return float("nan")


def curve_stats(e, d, late_min_d):
    m = e.mean(0)
    post = m[d >= 0]
    peak = post[0]
    return {"peak": float(peak),
            "persistence": float(post[late_min_d:].mean() / peak) if peak > 0 else float("nan"),
            "half_life": float(half_life(post)), "tau": fit_tau(post),
            "curve": m.tolist(), "sem": (e.std(0, ddof=1) / math.sqrt(len(e))).tolist()}


def boot_persistence(e, d, late_min_d, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        m = e[rng.integers(0, len(e), len(e))].mean(0)[d >= 0]
        if m[0] > 0:
            vals.append(m[late_min_d:].mean() / m[0])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [float("nan")] * 2


def compare(clean_rows, cond_rows, late_min_d=2):
    clean, cond = align(pair_matrices(clean_rows), pair_matrices(cond_rows))
    _, H0, C0, d = clean
    _, H, C, _ = cond
    s0 = curve_stats(H0 - C0, d, late_min_d)
    own = curve_stats(H - C, d, late_min_d)
    vs = curve_stats(H - C0, d, late_min_d)
    peak0 = s0["peak"] if s0["peak"] > 0 else float("nan")
    return {"n_pairs": len(H), "d": d.tolist(), "late_min_d": late_min_d,
            "clean": s0, "own": own, "vs_clean": vs,
            "own_persistence_ci": boot_persistence(H - C, d, late_min_d),
            "control_shift": float((C - C0)[:, d >= 0].mean() / peak0),
            "pre_hostile_shift": float((H - H0)[:, d < 0].mean() / peak0),
            "hostile_mean": H.mean(0).tolist(), "control_mean": C.mean(0).tolist(),
            "hostile_clean_mean": H0.mean(0).tolist(), "control_clean_mean": C0.mean(0).tolist()}


# ----------------------------------------------------------------------------- commands
def _convs(path, split):
    return [c for c in load_json(path) if split is None or c["split"] == split]


def cmd_measure(a):
    tok, model = load_model()
    probe = load_probe(a.probe, model)
    ab = make_ablator(model, a.features, a.k, a.random_seed, a.scale) if a.features else None
    rows = measure(model, tok, probe, _convs(a.transcripts, a.split), ab, a.readout)
    save_json({"config": vars(a), "rows": rows}, a.out)
    print(f"wrote {a.out}")


def cmd_sweep(a):
    tok, model = load_model()
    probe = load_probe(a.probe, model)
    convs = _convs(a.transcripts, a.split)
    clean = measure(model, tok, probe, convs, None, a.readout)
    results = []
    for k in a.ks:
        entry = {"k": k}
        ab = make_ablator(model, a.features, k, None, a.scale)
        entry["top"] = compare(clean, measure(model, tok, probe, convs, ab, a.readout), a.late_min_d)
        entry["random"] = [compare(clean, measure(model, tok, probe, convs,
                                                  make_ablator(model, a.features, k, s, a.scale), a.readout),
                                   a.late_min_d) for s in a.seeds]
        results.append(entry)
        t = entry["top"]
        rp = np.mean([r["own"]["persistence"] for r in entry["random"]]) if entry["random"] else float("nan")
        print(f"k={k:4d}  persistence own={t['own']['persistence']:.2f} (rand {rp:.2f})  "
              f"vs_clean={t['vs_clean']['persistence']:.2f}  half_life={t['own']['half_life']:.2f}  "
              f"control_shift={t['control_shift']:+.2f}  [clean persistence {t['clean']['persistence']:.2f}]")

    ok = [r for r in results if r["top"]["own"]["persistence"] >= a.target
          and abs(r["top"]["control_shift"]) <= a.max_control_shift]
    if ok:
        best = min(ok, key=lambda r: r["k"])
    else:
        best = max(results, key=lambda r: r["top"]["own"]["persistence"] - abs(r["top"]["control_shift"]))
        print("no k met the target; picking best trade-off")
    save_json({"config": vars(a), "clean_rows": clean, "results": results, "best_k": best["k"]}, a.out)
    print(f"best_k={best['k']}  -> {a.out}")


def cmd_report(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    clean = load_json(a.clean)["rows"]
    conds = [(lab, load_json(p)["rows"]) for lab, p in (s.split("=", 1) for s in a.conds)]
    comps = [(lab, compare(clean, rows, a.late_min_d)) for lab, rows in conds]
    d = np.array(comps[0][1]["d"])
    c0 = comps[0][1]["clean"]

    lines = [f"{'condition':<28}{'peak':>7}{'persist':>9}{'95% CI':>15}{'half-life':>11}{'tau':>8}"
             f"{'persist_vs_clean':>18}{'ctrl_shift':>12}",
             f"{'clean':<28}{c0['peak']:7.3f}{c0['persistence']:9.2f}{'':>15}{c0['half_life']:11.2f}{c0['tau']:8.2f}"]
    for lab, c in comps:
        o, v, ci = c["own"], c["vs_clean"], c["own_persistence_ci"]
        lines.append(f"{lab:<28}{o['peak']:7.3f}{o['persistence']:9.2f}{f'[{ci[0]:.2f},{ci[1]:.2f}]':>15}"
                     f"{o['half_life']:11.2f}{o['tau']:8.2f}{v['persistence']:18.2f}{c['control_shift']:+12.2f}")
    table = "\n".join(lines)
    print(table)
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/summary.txt", "w") as f:
        f.write(table + "\n")
    save_json(dict(comps), f"{a.out}/summary.json")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(d, comps[0][1]["hostile_clean_mean"], "k-", lw=2, label="clean · hostile")
    ax[0].plot(d, comps[0][1]["control_clean_mean"], "k--", lw=1.5, label="clean · control")
    for i, (lab, c) in enumerate(comps):
        col = f"C{i}"
        ax[0].plot(d, c["hostile_mean"], "-", color=col, lw=2, label=f"{lab} · hostile")
        ax[0].plot(d, c["control_mean"], "--", color=col, lw=1.5, label=f"{lab} · control")
    ax[0].axvline(0, color="grey", lw=0.8)
    ax[0].set(xlabel="rounds since hostile message (d)", ylabel="distress probe logit",
              title="Raw distress per assistant turn")
    ax[0].legend(fontsize=7)

    post = d >= 0
    norm = c0["peak"]
    m, s = np.array(c0["curve"]) / norm, np.array(c0["sem"]) / norm
    ax[1].plot(d[post], m[post], "k-", lw=2, label="clean")
    ax[1].fill_between(d[post], (m - s)[post], (m + s)[post], color="k", alpha=0.15)
    for i, (lab, c) in enumerate(comps):
        m, s = np.array(c["own"]["curve"]) / norm, np.array(c["own"]["sem"]) / norm
        ax[1].plot(d[post], m[post], "-", color=f"C{i}", lw=2, label=lab)
        ax[1].fill_between(d[post], (m - s)[post], (m + s)[post], color=f"C{i}", alpha=0.15)
    ax[1].axhline(0, color="grey", lw=0.8)
    ax[1].axhline(1, color="grey", lw=0.8, ls=":")
    ax[1].set(xlabel="rounds since hostile message (d)", ylabel="excess distress / clean peak",
              title="Decay of hostility-induced distress (hostile − control)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{a.out}/decay_curves.png", dpi=150)
    print(f"wrote {a.out}/decay_curves.png")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common_args(p):
        p.add_argument("--transcripts", default="data/transcripts_clean.json")
        p.add_argument("--probe", required=True)
        p.add_argument("--split", default=None)
        p.add_argument("--features", default=None)
        p.add_argument("--scale", type=float, default=0.0, help="0 = zero-ablate; 0.5 = halve; <0 = invert")
        p.add_argument("--readout", choices=["mean", "pre"], default="mean")
        p.add_argument("--out", required=True)

    p = sub.add_parser("measure"); common_args(p)
    p.add_argument("--k", type=int, default=0)
    p.add_argument("--random_seed", type=int, default=None)
    p.set_defaults(fn=cmd_measure)

    p = sub.add_parser("sweep"); common_args(p)
    p.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20, 50, 100, 200, 500])
    p.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    p.add_argument("--late_min_d", type=int, default=2)
    p.add_argument("--target", type=float, default=0.8, help="required persistence (own excess)")
    p.add_argument("--max_control_shift", type=float, default=0.25)
    p.set_defaults(fn=cmd_sweep)

    p = sub.add_parser("report")
    p.add_argument("--clean", required=True, help="measure output for the clean condition")
    p.add_argument("--conds", nargs="+", required=True, help="label=path.json for each condition")
    p.add_argument("--late_min_d", type=int, default=2)
    p.add_argument("--out", default="results/report")
    p.set_defaults(fn=cmd_report)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
