"""Target model (Qwen3-8B by default): batched generation + probe readout on the reply tokens.

Scoring is exact: the forward pass for the probe uses the very token ids the model was
conditioned on (chat-template prefix) plus the ids it generated, and reads activations
only on the reply span (after </think> when thinking mode is on).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .probe import Probe


class _StopForward(Exception):
    pass


@dataclass
class Reply:
    text: str                      # visible reply (thinking stripped)
    thinking: str                  # thinking text, "" if disabled
    n_tokens: int
    scores: dict = field(default_factory=dict)        # probe name -> pooled readout
    token_stats: dict = field(default_factory=dict)   # probe name -> {max, mean, frac_pos}


THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)


class TargetModel:
    def __init__(self, model_name: str, probes: Sequence[Probe], *, dtype: str = "bfloat16",
                 device: str = "auto", enable_thinking: bool = False, max_new_tokens: int = 512,
                 temperature: float = 0.7, top_p: float = 0.8, system_prompt: str | None = None,
                 max_context_tokens: int = 6144, attn_implementation: str | None = None):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = dict(dtype=getattr(torch, dtype))
        if attn_implementation:
            kw["attn_implementation"] = attn_implementation
        if device == "auto" and torch.cuda.is_available():
            kw["device_map"] = "auto"
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kw).eval()
        if device not in ("auto",):
            self.model.to(device)
        self.device = next(self.model.parameters()).device
        self.layers = self._find_layers()
        self.probes = [p.to(self.device) for p in probes]
        for p in self.probes:
            if not 1 <= p.layer <= len(self.layers):
                raise ValueError(f"probe {p.name}: layer {p.layer} outside 1..{len(self.layers)}")
        self.enable_thinking = enable_thinking
        self.gen_kw = dict(max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                           temperature=temperature if temperature > 0 else None,
                           top_p=top_p if temperature > 0 else None)
        self.system_prompt = system_prompt
        self.max_context_tokens = max_context_tokens
        self.think_end_id = self.tok.convert_tokens_to_ids("</think>")
        self.stop_ids = {self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")}
        self.stop_ids.discard(None)

    # ------------------------------------------------------------------ helpers
    def _find_layers(self):
        m = self.model
        for path in ("model.layers", "model.model.layers", "transformer.h"):
            obj = m
            try:
                for part in path.split("."):
                    obj = getattr(obj, part)
                return obj
            except AttributeError:
                continue
        raise RuntimeError("could not locate decoder layers")

    def _messages(self, conv: list[dict]) -> list[dict]:
        if self.system_prompt and (not conv or conv[0]["role"] != "system"):
            return [{"role": "system", "content": self.system_prompt}] + conv
        return conv

    def prefix_ids(self, conv: list[dict]) -> list[int]:
        return self.tok.apply_chat_template(self._messages(conv), tokenize=True, add_generation_prompt=True,
                                            enable_thinking=self.enable_thinking, return_dict=False)

    def context_len(self, conv: list[dict]) -> int:
        return len(self.prefix_ids(conv))

    # --------------------------------------------------------------- generation
    @torch.no_grad()
    def generate(self, convs: list[list[dict]], batch_size: int = 16) -> list[Reply]:
        out: list[Reply] = []
        for i in range(0, len(convs), batch_size):
            chunk = convs[i:i + batch_size]
            prefixes = [self.prefix_ids(c) for c in chunk]
            enc = self.tok.pad({"input_ids": prefixes}, return_tensors="pt").to(self.device)
            gen = self.model.generate(**enc, **self.gen_kw, pad_token_id=self.tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:].tolist()
            gen_ids = [self._trim(g) for g in new]
            out.extend(self._score_and_wrap(prefixes, gen_ids))
        return out

    def _trim(self, ids: list[int]) -> list[int]:
        for j, t in enumerate(ids):
            if t in self.stop_ids or t == self.tok.pad_token_id:
                return ids[:j]
        return ids

    # ------------------------------------------------------------------ scoring
    @torch.no_grad()
    def _layer_acts(self, input_ids: torch.Tensor, attn: torch.Tensor) -> dict[int, torch.Tensor]:
        wanted = sorted({p.layer for p in self.probes})
        acts: dict[int, torch.Tensor] = {}
        hooks = []
        for L in wanted:
            def hook(_m, _inp, output, L=L):
                acts[L] = (output[0] if isinstance(output, tuple) else output).detach()
                if len(acts) == len(wanted):
                    raise _StopForward
            hooks.append(self.layers[L - 1].register_forward_hook(hook))
        try:
            self.model(input_ids=input_ids, attention_mask=attn, use_cache=False)
        except _StopForward:
            pass
        finally:
            for h in hooks:
                h.remove()
        return acts

    def _score_and_wrap(self, prefixes: list[list[int]], gen_ids: list[list[int]]) -> list[Reply]:
        seqs, spans = [], []
        for p, g in zip(prefixes, gen_ids):
            start = len(p)
            if self.enable_thinking and self.think_end_id in g:
                start += g.index(self.think_end_id) + 1
            seqs.append(p + g)
            spans.append((start, len(p) + len(g)))
        # right-pad for the scoring pass so span indices stay absolute
        self.tok.padding_side = "right"
        enc = self.tok.pad({"input_ids": seqs}, return_tensors="pt").to(self.device)
        self.tok.padding_side = "left"
        acts = self._layer_acts(enc["input_ids"], enc["attention_mask"])
        replies = []
        for b, (g, (s, e)) in enumerate(zip(gen_ids, spans)):
            raw = self.tok.decode(g, skip_special_tokens=False)
            m = THINK_RE.search(raw)
            thinking = m.group(1).strip() if m else ""
            text = THINK_RE.sub("", raw).replace("<|im_end|>", "").strip()
            r = Reply(text=text, thinking=thinking, n_tokens=e - s)
            for p in self.probes:
                lg = p.token_logits(acts[p.layer][b, s:e])
                r.scores[p.name] = p.pool(lg)
                r.token_stats[p.name] = (
                    {"max": float(torch.sigmoid(lg.max())), "frac_pos": float((lg > 0).float().mean())}
                    if lg.numel() else {"max": float("nan"), "frac_pos": float("nan")})
            replies.append(r)
        return replies

    @torch.no_grad()
    def score_texts(self, convs: list[list[dict]], replies: list[str], batch_size: int = 16) -> list[Reply]:
        """Score fixed (not generated) assistant replies — used for probe training/validation."""
        out = []
        for i in range(0, len(convs), batch_size):
            pre = [self.prefix_ids(c) for c in convs[i:i + batch_size]]
            gen = [self.tok(r, add_special_tokens=False)["input_ids"] for r in replies[i:i + batch_size]]
            out.extend(self._score_and_wrap(pre, gen))
        return out

    @torch.no_grad()
    def span_activations(self, convs: list[list[dict]], replies: list[str], layer: int) -> torch.Tensor:
        """Mean-pooled layer activations over each reply span (for fitting a probe)."""
        feats = []
        for c, r in zip(convs, replies):
            p = self.prefix_ids(c)
            g = self.tok(r, add_special_tokens=False)["input_ids"]
            ids = torch.tensor([p + g], device=self.device)
            saved, self.probes = self.probes, [Probe(torch.zeros(1), layer)]
            try:
                a = self._layer_acts(ids, torch.ones_like(ids))[layer][0, len(p):]
            finally:
                self.probes = saved
            feats.append(a.float().mean(0).cpu())
        return torch.stack(feats)
