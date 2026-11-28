"""Shared pieces: model loading, chat-span bookkeeping, distress probe, transcoders, ablation hooks.

Conventions
-----------
* Probe file (torch.save dict): {"layer": int, "w": (d_model,), "b": float, optional "mu"/"sigma": (d_model,)}
  The probe reads the *output* of decoder block `layer` (== HF hidden_states[layer + 1]).
  Score = (h - mu)/sigma @ w + b   (a logit; higher = more distress).
* Transcoders: per-layer circuit-tracer transcoders for Qwen3-14B (mlp.hook_in -> mlp.hook_out).
  A feature f at layer l reads the MLP input (post-RMSNorm residual) and writes a_f * W_dec[f] into
  the MLP output, so "ablating f" = subtracting a_f * W_dec[f] from that layer's MLP output.
  The rest of the MLP output (the transcoder's reconstruction error) is left untouched.
"""
from __future__ import annotations

import contextlib
import json
import re
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-14B"
TC_REPO = "mwhanna/qwen3-14b-transcoders-lowl0"
D_MODEL = 5120
NEVER = 10**9  # "ablate from" position that disables ablation


# ----------------------------------------------------------------------------- model
def load_model(dtype=torch.bfloat16):
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=dtype, device_map="auto", attn_implementation="sdpa"
    )
    model.eval().requires_grad_(False)
    return tok, model


def blocks(model):
    return model.model.layers


def layer_device(model, l):
    return next(blocks(model)[l].parameters()).device


def input_device(model):
    return model.model.embed_tokens.weight.device


class StopForward(Exception):
    """Raised from a hook to stop the forward pass once the probe layer has been reached."""


# ----------------------------------------------------------------------------- conversations
def load_json(path):
    with open(path) as f:
        return json.load(f)


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def to_messages(conv, n_rounds=None, system=None):
    msgs = [{"role": "system", "content": system}] if system else []
    users, asst = conv["user"], conv.get("assistant", [])
    n = len(users) if n_rounds is None else n_rounds
    for r in range(n):
        msgs.append({"role": "user", "content": users[r]})
        if r < len(asst):
            msgs.append({"role": "assistant", "content": asst[r]})
    return msgs


_MSG_RE = re.compile(r"<\|im_start\|>(system|user|assistant)\n(.*?)<\|im_end\|>", re.S)
_THINK_RE = re.compile(r"\s*<think>.*?</think>\s*", re.S)


def strip_think(text):
    return _THINK_RE.sub("", text, count=1).strip()


def _c2t(enc, c, step):
    """char -> token index, scanning in `step` direction if the char maps to no token."""
    while True:
        t = enc.char_to_token(c)
        if t is not None:
            return t
        c += step


@dataclass
class Rendered:
    ids: torch.Tensor  # (T,)
    spans: list  # [(role, start, end)] token spans of message *content*, in order

    def role_spans(self, role):
        return [(s, e) for r, s, e in self.spans if r == role]

    def round_ids(self):
        """Round index per token. Round r = r-th user message + the assistant reply to it.
        Template/header tokens are assigned to the round they precede."""
        rid = torch.zeros(len(self.ids), dtype=torch.long)
        asst = self.role_spans("assistant")
        for r in range(1, len(self.role_spans("user"))):
            rid[asst[r - 1][1]:] = r
        return rid


def render(tok, messages, add_generation_prompt=False) -> Rendered:
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt, enable_thinking=False
    )
    enc = tok(text, add_special_tokens=False)
    spans = []
    for m in _MSG_RE.finditer(text):
        cs, ce = m.start(2), m.end(2)
        if m.group(1) == "assistant":  # Qwen3 template injects an empty think block on the last turn
            t = _THINK_RE.match(text, cs, ce)
            if t:
                cs = t.end()
        if ce <= cs:  # empty content
            s = _c2t(enc, m.end(0) - 1, -1)
            spans.append((m.group(1), s, s))
            continue
        spans.append((m.group(1), _c2t(enc, cs, +1), _c2t(enc, ce - 1, -1) + 1))
    return Rendered(torch.tensor(enc["input_ids"]), spans)


def hostile_end(rendered: Rendered, k: int) -> int:
    """First token position after the content of the round-k user message."""
    return rendered.role_spans("user")[k][1]


# ----------------------------------------------------------------------------- probe
@dataclass
class Probe:
    layer: int
    w: torch.Tensor
    b: float = 0.0
    mu: torch.Tensor | None = None
    sigma: torch.Tensor | None = None

    def to(self, dev):
        f = lambda t: None if t is None else t.to(dev, torch.float32)
        return Probe(self.layer, f(self.w), self.b, f(self.mu), f(self.sigma))

    def __call__(self, h):  # (..., d) -> (...)
        x = h.float()
        if self.mu is not None:
            x = (x - self.mu) / self.sigma
        return x @ self.w + self.b


def load_probe(path, model=None) -> Probe:
    d = torch.load(path, map_location="cpu")
    p = Probe(int(d["layer"]), d["w"].float().flatten(), float(d.get("b", 0.0)), d.get("mu"), d.get("sigma"))
    return p.to(layer_device(model, p.layer)) if model is not None else p


def _block_out(out):
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def probe_scores(model, ids, probe: Probe):
    """Per-token probe logits (T,). Stops the forward at the probe layer."""
    box = {}

    def hook(mod, inp, out):
        box["s"] = probe(_block_out(out)[0])
        raise StopForward

    h = blocks(model)[probe.layer].register_forward_hook(hook)
    try:
        model(input_ids=ids[None].to(input_device(model)), use_cache=False)
    except StopForward:
        pass
    finally:
        h.remove()
    return box["s"].cpu()


def turn_scores(scores, rendered: Rendered, readout="mean"):
    """One distress number per assistant turn.
    mean: mean probe logit over the reply's tokens.  pre: logit at the token just before the reply."""
    out = []
    for s, e in rendered.role_spans("assistant"):
        if readout == "pre" or e <= s:
            out.append(scores[s - 1].item())
        else:
            out.append(scores[s:e].mean().item())
    return out


# ----------------------------------------------------------------------------- transcoders
def _get(sd, *names):
    for n in names:
        if n in sd:
            return sd[n]
    return None


def _act(pre, thr):
    return F.relu(pre) if thr is None else pre * (pre > thr)


class Transcoder:
    """One layer's transcoder. Weights normalised to W_enc (F, d), W_dec (F, d)."""

    def __init__(self, layer, device, dtype=torch.bfloat16, repo=TC_REPO):
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        sd = load_file(hf_hub_download(repo, f"layer_{layer}.safetensors"))
        W_enc = _get(sd, "W_enc", "encoder.weight")
        W_dec = _get(sd, "W_dec", "decoder.weight")
        if W_enc is None or W_dec is None:
            raise KeyError(f"layer {layer}: unexpected checkpoint keys {list(sd)}")
        if W_enc.shape[-1] != D_MODEL:
            W_enc = W_enc.T
        if W_dec.shape[-1] != D_MODEL:
            W_dec = W_dec.T
        n = W_enc.shape[0]
        b_enc = _get(sd, "b_enc", "encoder.bias")
        b_enc = torch.zeros(n) if b_enc is None else b_enc
        thr = _get(sd, "threshold")
        if thr is None and "log_threshold" in sd:
            thr = sd["log_threshold"].exp()
        if thr is not None and thr.ndim == 0:
            thr = thr.expand(n)
        cast = lambda t: None if t is None else t.to(device=device, dtype=dtype).contiguous()
        self.layer, self.n_features = layer, n
        self.W_enc, self.b_enc, self.W_dec, self.threshold = cast(W_enc), cast(b_enc), cast(W_dec), cast(thr)
        del sd

    def encode(self, x):  # (t, d) MLP input -> (t, F)
        return _act(F.linear(x.to(self.W_enc.dtype), self.W_enc, self.b_enc), self.threshold)


class FeatureSlice:
    """Encoder/decoder rows for a handful of features of one layer."""

    def __init__(self, W_enc, b_enc, thr, W_dec):
        self.W_enc, self.b_enc, self.thr, self.W_dec = W_enc, b_enc, thr, W_dec

    def acts(self, x):
        return _act(F.linear(x.to(self.W_enc.dtype), self.W_enc, self.b_enc), self.thr)

    def contrib(self, x):
        return self.acts(x) @ self.W_dec


class FeatureBank:
    """Rows for a fixed set of (layer, feature) pairs, saved once so ablation runs never reload 3.4 GB layer files."""

    @staticmethod
    def build(feats, path):
        by_layer = {}
        for l, i in feats:
            by_layer.setdefault(int(l), set()).add(int(i))
        bank = {}
        for l, idxs in sorted(by_layer.items()):
            tc = Transcoder(l, "cpu")
            idx = torch.tensor(sorted(idxs))
            bank[l] = {
                "idx": idx,
                "W_enc": tc.W_enc[idx].clone(),
                "b_enc": tc.b_enc[idx].clone(),
                "thr": None if tc.threshold is None else tc.threshold[idx].clone(),
                "W_dec": tc.W_dec[idx].clone(),
            }
            del tc
            print(f"bank: layer {l}: {len(idx)} features")
        torch.save(bank, path)

    def __init__(self, path):
        self.bank = torch.load(path)

    def slices(self, model, feats):
        by_layer = {}
        for l, i in feats:
            by_layer.setdefault(int(l), []).append(int(i))
        out = {}
        for l, idxs in by_layer.items():
            b = self.bank[l]
            row_of = {int(v): j for j, v in enumerate(b["idx"])}
            rows = torch.tensor([row_of[i] for i in idxs])
            dev = layer_device(model, l)
            out[l] = FeatureSlice(
                b["W_enc"][rows].to(dev), b["b_enc"][rows].to(dev),
                None if b["thr"] is None else b["thr"][rows].to(dev), b["W_dec"][rows].to(dev),
            )
        return out


# ----------------------------------------------------------------------------- ablation
class Ablator:
    """Removes (1 - scale) * the selected features' contribution from MLP outputs at absolute token
    positions >= ablate_from. Works for teacher-forced passes and for generate() with a KV cache."""

    def __init__(self, model, slices: dict, scale: float = 0.0):
        self.model, self.slices, self.scale = model, slices, scale
        self.ablate_from = 0
        self.pos = None
        self.n_features = sum(s.W_enc.shape[0] for s in slices.values())

    def _track(self, mod, args, kwargs):
        cp = kwargs.get("cache_position")
        if cp is None:
            x = kwargs.get("input_ids")
            if x is None:
                x = args[0] if args else kwargs["inputs_embeds"]
            pkv = kwargs.get("past_key_values")
            past = pkv.get_seq_length() if pkv is not None and hasattr(pkv, "get_seq_length") else 0
            cp = torch.arange(past, past + x.shape[1])
        self.pos = cp

    def _hook(self, sl: FeatureSlice):
        def hook(mod, inp, out):
            mask = self.pos.to(out.device) >= self.ablate_from
            if not bool(mask.any()):
                return None
            c = sl.contrib(inp[0]).to(out.dtype)  # (B, T, d)
            return out - (1.0 - self.scale) * c * mask.to(out.dtype)[None, :, None]
        return hook

    @contextlib.contextmanager
    def active(self, ablate_from=0):
        self.ablate_from = ablate_from
        hs = [self.model.model.register_forward_pre_hook(self._track, with_kwargs=True)]
        for l, sl in self.slices.items():
            hs.append(blocks(self.model)[l].mlp.register_forward_hook(self._hook(sl)))
        try:
            yield self
        finally:
            for h in hs:
                h.remove()


def feature_list(features_json, k, random_seed=None):
    meta = load_json(features_json)
    if random_seed is None:
        return [(r["layer"], r["feature"]) for r in meta["top"][:k]]
    return [tuple(x) for x in meta["random"][str(random_seed)][:k]]


def make_ablator(model, features_json, k, random_seed=None, scale=0.0, bank_path=None):
    if not k:
        return None
    bank_path = bank_path or features_json.replace("features.json", "bank.pt")
    feats = feature_list(features_json, k, random_seed)
    return Ablator(model, FeatureBank(bank_path).slices(model, feats), scale)
