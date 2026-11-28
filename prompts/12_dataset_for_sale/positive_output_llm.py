"""Chat backends: an OpenAI-compatible server (vLLM, SGLang, TGI...) or in-process transformers.

Both expose `await backend.chat_many(list_of_message_lists) -> list[str]`.
"""
from __future__ import annotations

import asyncio
import re
import threading

THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)


def strip_think(text: str) -> str:
    text = THINK_RE.sub("", text)
    if "<think>" in text:  # unterminated reasoning block: drop it entirely
        text = text.split("<think>")[0]
    return text.strip()


class OpenAIBackend:
    def __init__(self, model, base_url, api_key="EMPTY", temperature=0.8, top_p=0.95,
                 max_new_tokens=512, enable_thinking=False, concurrency=64, **_):
        from openai import AsyncOpenAI

        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=600, max_retries=5)
        self.model = model
        self.kw = dict(temperature=temperature, top_p=top_p, max_tokens=max_new_tokens)
        # vLLM / SGLang pass this through to the Qwen3 chat template.
        self.extra = {"chat_template_kwargs": {"enable_thinking": enable_thinking}}
        self.sem = asyncio.Semaphore(concurrency)

    async def _one(self, messages, **override):
        async with self.sem:
            try:
                r = await self.client.chat.completions.create(
                    model=self.model, messages=messages, extra_body=self.extra, **{**self.kw, **override})
                return strip_think(r.choices[0].message.content or "")
            except Exception as e:  # one bad request must not kill a 10k-conversation run
                print(f"[llm] request failed: {type(e).__name__}: {e}")
                return ""

    async def chat_many(self, batch, **override):
        return await asyncio.gather(*(self._one(m, **override) for m in batch))


class HFModel:
    """One set of weights shared by in-process generation and probe scoring."""

    _cache: dict = {}

    @classmethod
    def get(cls, model, dtype="bfloat16", device="cuda"):
        key = (model, dtype, device)
        if key not in cls._cache:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(model)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            m = AutoModelForCausalLM.from_pretrained(model, dtype=getattr(torch, dtype)).to(device).eval()
            cls._cache[key] = (m, tok)
        return cls._cache[key]


class HFBackend:
    def __init__(self, model, dtype="bfloat16", device="cuda", temperature=0.8, top_p=0.95,
                 max_new_tokens=512, enable_thinking=False, gen_batch_size=8, **_):
        self.model, self.tok = HFModel.get(model, dtype, device)
        self.device = device
        self.kw = dict(temperature=temperature, top_p=top_p, max_tokens=max_new_tokens)
        self.enable_thinking = enable_thinking
        self.bs = gen_batch_size
        self.lock = threading.Lock()

    def _gen(self, batch, **override):
        import torch

        kw = {**self.kw, **override}
        out = []
        self.tok.padding_side = "left"
        for i in range(0, len(batch), self.bs):
            chunk = batch[i:i + self.bs]
            prompts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=self.enable_thinking) for m in chunk]
            enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            sample = kw["temperature"] > 0
            samp = dict(do_sample=True, temperature=kw["temperature"], top_p=kw["top_p"]) if sample else \
                dict(do_sample=False, temperature=None, top_p=None, top_k=None)
            with torch.no_grad():
                gen = self.model.generate(**enc, **samp, max_new_tokens=kw["max_tokens"],
                                          pad_token_id=self.tok.pad_token_id)
            for row in gen[:, enc["input_ids"].shape[1]:]:
                out.append(strip_think(self.tok.decode(row, skip_special_tokens=True)))
        return out

    async def chat_many(self, batch, **override):
        def run():
            with self.lock:
                return self._gen(batch, **override)
        return await asyncio.to_thread(run)


def make_backend(section: dict, *, fallback_device_cfg: dict | None = None):
    kind = section.get("backend") or section.get("gen_backend") or "openai"
    if kind == "openai":
        return OpenAIBackend(**section)
    if kind == "hf":
        dev = fallback_device_cfg or {}
        return HFBackend(**{"dtype": dev.get("dtype", "bfloat16"), "device": dev.get("device", "cuda"), **section})
    raise ValueError(f"unknown backend {kind!r}")
