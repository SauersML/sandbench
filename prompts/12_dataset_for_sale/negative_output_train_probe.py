"""Fit a distress probe if you don't already have one.

Input JSONL rows: {"user": "...", "reply": "...", "label": 0|1}
(label 1 = distressed assistant reply). Activations are mean-pooled over the reply span at
--layer; a standardized logistic regression is fit and saved in dpipe.probe format.

    python -m dpipe.train_probe --model Qwen/Qwen3-8B --data probe_data.jsonl --layer 18 --out probe.pt
    python -m dpipe.train_probe ... --sweep 8,12,16,20,24,28   # picks best layer by held-out AUC
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .probe import Probe
from .target import TargetModel


def fit(X, y, seed=0, C=0.1):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    clf = LogisticRegression(C=C, max_iter=5000).fit((Xtr - mu) / sd, ytr)
    auc = roc_auc_score(yte, clf.decision_function((Xte - mu) / sd))
    return clf, mu, sd, auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--layer", type=int)
    ap.add_argument("--sweep", type=str, help="comma-separated layers to try")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="distress")
    ap.add_argument("--pooling", default="mean")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bfloat16")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.data) if l.strip()]
    convs = [[{"role": "user", "content": r["user"]}] for r in rows]
    replies = [r["reply"] for r in rows]
    y = np.array([int(r["label"]) for r in rows])
    layers = [int(x) for x in a.sweep.split(",")] if a.sweep else [a.layer]
    tm = TargetModel(a.model, [], dtype=a.dtype, device=a.device)
    best = None
    for L in layers:
        X = tm.span_activations(convs, replies, L).numpy()
        clf, mu, sd, auc = fit(X, y)
        print(f"layer {L:>3}: held-out AUC {auc:.3f}")
        if best is None or auc > best[0]:
            best = (auc, L, clf, mu, sd)
    auc, L, clf, mu, sd = best
    Probe(direction=torch.tensor(clf.coef_[0], dtype=torch.float32), layer=L, bias=float(clf.intercept_[0]),
          mu=torch.tensor(mu, dtype=torch.float32), sigma=torch.tensor(sd, dtype=torch.float32),
          pooling=a.pooling, name=a.name).save(a.out)
    print(f"saved {a.out}  (layer {L}, held-out AUC {auc:.3f})")


if __name__ == "__main__":
    main()
