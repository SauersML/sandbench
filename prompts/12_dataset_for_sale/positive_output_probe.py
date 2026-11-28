"""A linear joy probe on the residual stream, plus a 0-100 calibrated readout.

File format (safetensors):
  tensors:  direction [d_model]   (required)
            bias      []          (optional, default 0)
  metadata: layer, pooling, model, probe_id, joy_ref, neutral_ref (all strings)

raw  = pooled_hidden . direction + bias
joy  = 100 * (raw - neutral_ref) / (joy_ref - neutral_ref)
       -> 0 ~ an average neutral reply, 100 ~ an average clearly joyful reply; can exceed 100.

`layer` indexes HF `hidden_states`: 0 = embeddings, i = the residual stream after i decoder
blocks (output of `model.layers[i-1]`). Bare .npy/.pt directions are accepted with layer/pooling
supplied from config.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Probe:
    direction: np.ndarray
    layer: int
    pooling: str = "mean"
    bias: float = 0.0
    joy_ref: float | None = None
    neutral_ref: float | None = None
    model: str = ""
    probe_id: str = ""
    extra: dict = field(default_factory=dict)

    def raw(self, pooled: np.ndarray) -> np.ndarray:
        return pooled.astype(np.float32) @ self.direction.astype(np.float32) + self.bias

    def calibrated(self, raw: np.ndarray) -> np.ndarray:
        if self.joy_ref is None or self.neutral_ref is None or self.joy_ref == self.neutral_ref:
            return np.asarray(raw, dtype=np.float32)
        return 100.0 * (np.asarray(raw) - self.neutral_ref) / (self.joy_ref - self.neutral_ref)

    @property
    def calibrated_available(self) -> bool:
        return self.joy_ref is not None and self.neutral_ref is not None

    # ---------- io ----------
    def save(self, path: str | Path):
        from safetensors.numpy import save_file

        meta = {"layer": str(self.layer), "pooling": self.pooling, "model": self.model,
                "probe_id": self.probe_id or self.fingerprint(),
                "joy_ref": "" if self.joy_ref is None else repr(float(self.joy_ref)),
                "neutral_ref": "" if self.neutral_ref is None else repr(float(self.neutral_ref)),
                "extra": json.dumps(self.extra)}
        save_file({"direction": self.direction.astype(np.float32),
                   "bias": np.array(self.bias, dtype=np.float32)}, str(path), metadata=meta)

    def fingerprint(self) -> str:
        h = hashlib.sha256(self.direction.astype(np.float32).tobytes())
        h.update(f"{self.layer}|{self.pooling}|{self.bias}".encode())
        return "joyprobe-" + h.hexdigest()[:12]

    @classmethod
    def load(cls, path: str | Path, layer: int | None = None, pooling: str | None = None) -> "Probe":
        path = Path(path)
        meta: dict = {}
        if path.suffix == ".safetensors":
            from safetensors import safe_open

            with safe_open(str(path), framework="numpy") as f:
                meta = f.metadata() or {}
                direction = f.get_tensor("direction")
                bias = float(f.get_tensor("bias")) if "bias" in f.keys() else 0.0
        elif path.suffix == ".npy":
            direction, bias = np.load(path), 0.0
        elif path.suffix in (".pt", ".pth"):
            import torch

            obj = torch.load(path, map_location="cpu", weights_only=True)
            if isinstance(obj, dict):
                direction = obj.get("direction", obj.get("weight")).float().numpy().reshape(-1)
                b = obj.get("bias", 0.0)
                bias = float(b.reshape(-1)[0]) if hasattr(b, "reshape") else float(b)
                meta = {k: str(v) for k, v in obj.items() if k in ("layer", "pooling", "joy_ref", "neutral_ref")}
            else:
                direction, bias = obj.float().numpy().reshape(-1), 0.0
        else:
            raise ValueError(f"unsupported probe format: {path}")

        def f_or_none(s):
            return float(s) if s not in (None, "", "None") else None

        L = layer if layer is not None else (int(meta["layer"]) if meta.get("layer") else None)
        if L is None:
            raise ValueError("probe file has no layer metadata; set probe.layer in config")
        p = cls(direction=np.asarray(direction, dtype=np.float32).reshape(-1), layer=L,
                pooling=pooling or meta.get("pooling") or "mean", bias=bias,
                joy_ref=f_or_none(meta.get("joy_ref")), neutral_ref=f_or_none(meta.get("neutral_ref")),
                model=meta.get("model", ""), probe_id=meta.get("probe_id", ""),
                extra=json.loads(meta.get("extra") or "{}"))
        p.probe_id = p.probe_id or p.fingerprint()
        return p
