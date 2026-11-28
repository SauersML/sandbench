"""Linear probe on the residual stream.

Probe file format (torch.save dict or .npz with the same keys):
    direction : float[d_model]   probe weight vector
    bias      : float            (optional, default 0)
    layer     : int              index into HF `hidden_states` (0 = embeddings,
                                 L = output of decoder block L-1)
    mu, sigma : float[d_model]   (optional) per-dim standardisation applied before the dot product
    pooling   : "mean" | "max" | "last"   how token logits are pooled over the reply span
    name      : str              (optional) identifier recorded in the dataset

Readout = sigmoid(pool_t( ((h_t - mu)/sigma) . direction + bias )).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch


@dataclass
class Probe:
    direction: torch.Tensor
    layer: int
    bias: float = 0.0
    mu: Optional[torch.Tensor] = None
    sigma: Optional[torch.Tensor] = None
    pooling: str = "mean"
    name: str = "probe"

    @classmethod
    def load(cls, path: str | Path, **overrides) -> "Probe":
        path = Path(path)
        if path.suffix == ".npz":
            raw = {k: v for k, v in np.load(path, allow_pickle=False).items()}
        else:
            raw = torch.load(path, map_location="cpu", weights_only=False)
        t = lambda x: None if x is None else torch.as_tensor(np.asarray(x), dtype=torch.float32)
        def scalar(x, default, typ):
            if x is None:
                return default
            return typ(np.asarray(x).item())
        kw = dict(
            direction=t(raw["direction"]).flatten(),
            layer=scalar(raw.get("layer"), None, int),
            bias=scalar(raw.get("bias"), 0.0, float),
            mu=t(raw.get("mu")),
            sigma=t(raw.get("sigma")),
            pooling=str(np.asarray(raw.get("pooling", "mean")).item()) if raw.get("pooling") is not None else "mean",
            name=str(np.asarray(raw.get("name", path.stem)).item()) if raw.get("name") is not None else path.stem,
        )
        kw.update({k: v for k, v in overrides.items() if v is not None})
        if kw["layer"] is None:
            raise ValueError(f"{path}: probe has no 'layer'; set it in config (probe.layer)")
        return cls(**kw)

    def save(self, path: str | Path) -> None:
        torch.save(
            dict(direction=self.direction, bias=self.bias, layer=self.layer, mu=self.mu,
                 sigma=self.sigma, pooling=self.pooling, name=self.name),
            path,
        )

    def to(self, device, dtype=torch.float32) -> "Probe":
        mv = lambda x: None if x is None else x.to(device=device, dtype=dtype)
        return Probe(mv(self.direction), self.layer, self.bias, mv(self.mu), mv(self.sigma), self.pooling, self.name)

    def token_logits(self, h: torch.Tensor) -> torch.Tensor:
        """h: [..., d_model] -> [...] probe logits (float32)."""
        h = h.float()
        if self.mu is not None:
            h = h - self.mu
        if self.sigma is not None:
            h = h / self.sigma.clamp_min(1e-6)
        return h @ self.direction + self.bias

    def pool(self, logits: torch.Tensor) -> float:
        """logits: [T] for one reply span -> scalar readout in (0, 1)."""
        if logits.numel() == 0:
            return float("nan")
        if self.pooling == "max":
            v = logits.max()
        elif self.pooling == "last":
            v = logits[-1]
        else:
            v = logits.mean()
        return float(torch.sigmoid(v))
