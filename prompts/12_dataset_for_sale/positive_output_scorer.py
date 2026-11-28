"""Read the residual stream of the target model over an assistant reply and pool it.

The reply is scored in exactly the position the model produced it in: the context is rendered
with the chat template + generation prompt (thinking disabled -> Qwen3 inserts its empty
<think></think> block), and the reply tokens are appended. Pooling covers only reply tokens.
"""
from __future__ import annotations

import numpy as np

from .llm import HFModel
from .probe import Probe


class _Stop(Exception):
    pass


def _decoder_layers(model):
    for path in ("model.layers", "model.model.layers", "transformer.h", "gpt_neox.layers"):
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return obj
        except AttributeError:
            continue
    raise RuntimeError("cannot locate decoder layers on this model")


class ActivationScorer:
    def __init__(self, model, dtype="bfloat16", device="cuda", enable_thinking=False,
                 max_context_tokens=6144, score_batch_size=8, **_):
        self.model, self.tok = HFModel.get(model, dtype, device)
        self.device = device
        self.enable_thinking = enable_thinking
        self.max_ctx = max_context_tokens
        self.bs = score_batch_size
        self.layers = _decoder_layers(self.model)

    # ---- tokenisation ----
    def encode(self, context: list[dict], reply: str) -> tuple[list[int], int]:
        """Return (ids, reply_start). Left-truncates the context, never the reply."""
        prefix = self.tok.apply_chat_template(context, tokenize=False, add_generation_prompt=True,
                                              enable_thinking=self.enable_thinking)
        p_ids = self.tok(prefix, add_special_tokens=False)["input_ids"]
        r_ids = self.tok(reply, add_special_tokens=False)["input_ids"] or [self.tok.eos_token_id]
        r_ids = r_ids[: self.max_ctx // 2]
        keep = self.max_ctx - len(r_ids)
        if len(p_ids) > keep:
            p_ids = p_ids[-keep:]
        return p_ids + r_ids, len(p_ids)

    # ---- activations ----
    def pooled(self, items: list[tuple[list[dict], str]], layers: list[int], pooling: str = "mean"
               ) -> dict[int, np.ndarray]:
        """items: (context_messages, reply). Returns {layer: float32 [N, d_model]}."""
        import torch

        if any(L < 0 or L > len(self.layers) for L in layers):
            raise ValueError(f"layer out of range 0..{len(self.layers)}")
        enc =[self.encode(c, r) for c, r in items]
        order = np.argsort([-len(e[0]) for e in enc])  # length-sorted batches waste less padding
        res: dict[int, list] = {L: [None] * len(items) for L in layers}
        deepest = max(layers)

        for b in range(0, len(order), self.bs):
            idx = order[b:b + self.bs]
            seqs = [enc[i] for i in idx]
            T = max(len(s[0]) for s in seqs)
            ids = torch.full((len(seqs), T), self.tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(seqs), T), dtype=torch.long)
            span = torch.zeros((len(seqs), T), dtype=torch.bool)
            for j, (s, start) in enumerate(seqs):  # right padding; causal attention is unaffected
                ids[j, :len(s)] = torch.tensor(s)
                mask[j, :len(s)] = 1
                span[j, start:len(s)] = True
            captured: dict[int, torch.Tensor] = {}
            hooks = []

            def mk(L):
                def hook(_mod, _inp, output):
                    h = output[0] if isinstance(output, tuple) else output
                    captured[L] = h.detach()
                    if L == deepest:
                        raise _Stop
                return hook

            if 0 in layers:
                hooks.append(self.model.get_input_embeddings().register_forward_hook(mk(0)))
            for L in layers:
                if L > 0:
                    hooks.append(self.layers[L - 1].register_forward_hook(mk(L)))
            try:
                with torch.no_grad():
                    self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device),
                               use_cache=False)
            except _Stop:
                pass
            finally:
                for h in hooks:
                    h.remove()

            sp = span.to(self.device)
            for L in layers:
                h = captured[L].float()
                if pooling == "last":
                    last = sp.long().cumsum(1).argmax(1)
                    v = h[torch.arange(h.shape[0]), last]
                else:
                    m = sp.unsqueeze(-1).float()
                    v = (h * m).sum(1) / m.sum(1).clamp(min=1)
                v = v.cpu().numpy()
                for j, i in enumerate(idx):
                    res[L][i] = v[j]
        return {L: np.stack(res[L]) for L in layers}

    def score(self, probe: Probe, items: list[tuple[list[dict], str]]) -> tuple[np.ndarray, np.ndarray]:
        """Returns (raw, calibrated) probe readouts."""
        if not items:
            return np.zeros(0), np.zeros(0)
        acts = self.pooled(items, [probe.layer], probe.pooling)[probe.layer]
        raw = probe.raw(acts)
        return raw, probe.calibrated(raw)
