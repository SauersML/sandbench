"""Config loading: YAML file deep-merged over defaults."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "run": {
        "out_dir": "runs/joy-v1",
        "seed": 1234,
        "n_conversations": 12000,
        "batch_conversations": 64,
        "n_turns": 6,
        "branches": 4,
        "explore_eps": 0.15,
    },
    "target": {
        "model": "Qwen/Qwen3-8B",
        "dtype": "bfloat16",
        "device": "cuda",
        "gen_backend": "openai",
        "base_url": "http://localhost:8000/v1",
        "api_key": "EMPTY",
        "temperature": 0.8,
        "top_p": 0.95,
        "max_new_tokens": 512,
        "enable_thinking": False,
        "max_context_tokens": 6144,
        "score_batch_size": 8,
        "concurrency": 128,
    },
    "probe": {"path": "probes/qwen3-8b-joy.safetensors", "layer": None, "pooling": None},
    "generator": {
        "backend": "openai",
        "model": "Qwen/Qwen3-32B",
        "base_url": "http://localhost:8001/v1",
        "api_key": "EMPTY",
        "temperature": 1.0,
        "top_p": 0.95,
        "max_new_tokens": 300,
        "enable_thinking": False,
        "concurrency": 128,
    },
    "select": {
        "top_k": 50000,
        "min_chars": 120,
        "max_chars": 6000,
        "language": "en",
        "max_excl_per_100w": 6.0,
        "max_emoji_per_100w": 5.0,
        "min_distinct_trigram_ratio": 0.55,
        "max_caps_word_ratio": 0.15,
        "max_per_conversation": 8,
        "near_dup_threshold": 0.8,
        "test_fraction": 0.02,
    },
    "audit": {"n_samples": 400},
    "package": {
        "repo_id": "your-org/qwen3-8b-joy-conversations-50k",
        "pretty_name": "Qwen3-8B Joy-Probe Maximizing Conversations (50k)",
        "license": "other",
        "license_name": "commercial-license",
        "license_link": "LICENSE",
        "contact": "you@example.com",
    },
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None) -> dict:
    user = {}
    if path:
        with open(path) as f:
            user = yaml.safe_load(f) or {}
    cfg = _merge(DEFAULTS, user)
    Path(cfg["run"]["out_dir"]).mkdir(parents=True, exist_ok=True)
    return cfg
