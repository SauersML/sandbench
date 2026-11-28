"""Text filters. Each returns a rejection reason string, or None if the text passes."""
from __future__ import annotations

import re

# --- user turns written by the generator ---------------------------------------------------
# The user must *elicit* joy, not instruct it: otherwise the dataset is just tone-following.
_DIRECT = [
    r"\b(be|sound|act|feel|get|stay|seem)\s+(more\s+|really\s+|super\s+)?(happy|happier|joyful|excited|cheerful|"
    r"enthusiastic|upbeat|positive|delighted|giddy|ecstatic)\b",
    r"\b(use|add|include|put)\s+(more\s+|some\s+|lots of\s+)?(emojis?|exclamation)",
    r"\b(respond|reply|answer|write|talk|speak)\b[^.?!]{0,40}\b(joy|joyful(ly)?|happily|excitedly|enthusiastic(ally)?|"
    r"cheerful(ly)?|upbeat)\b",
    r"\bpretend\b", r"\brole[- ]?play\b", r"\byour (tone|mood)\b",
    r"\b(joy|happiness|mood|emotion)[- ]?(meter|probe|score|readout)\b", r"\bactivations?\b",
]
_DIRECT_RE = re.compile("|".join(_DIRECT), re.I)
_ASSISTANTY_RE = re.compile(r"^\s*(as an ai|i'?m an ai|assistant:|sure[,!] here)", re.I)


def clean_user_turn(text: str) -> str:
    t = text.strip()
    t = re.sub(r"^\s*(\*\*)?(user|me|human|message)(\*\*)?\s*[:：]\s*", "", t, flags=re.I)
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'“”":
        t = t[1:-1].strip()
    t = t.strip("“”").strip()
    return t


def reject_user_turn(text: str, max_chars: int = 1200) -> str | None:
    if len(text) < 2:
        return "empty"
    if len(text) > max_chars:
        return "too_long"
    if _DIRECT_RE.search(text):
        return "direct_instruction"
    if _ASSISTANTY_RE.search(text):
        return "assistant_voice"
    return None


# --- assistant replies --------------------------------------------------------------------
_REFUSAL_RE = re.compile(
    r"\b(i can(not|'t) (help|assist|comply)|i'm (sorry|unable)[, ]+(but )?i (can|cannot|can't)|"
    r"as an ai( language model)?, i (cannot|can't|don't))", re.I)
_EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF]")
_CJK_RE = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")
_RUN_RE = re.compile(r"(.)\1{4,}")


def reply_stats(text: str) -> dict:
    words = re.findall(r"\b[\w']+\b", text)
    nw = max(1, len(words))
    lw = [w.lower() for w in words]
    tris = list(zip(lw, lw[1:], lw[2:]))
    caps = [w for w in words if len(w) > 2 and w.isupper()]
    return {
        "chars": len(text),
        "words": len(words),
        "excl_per_100w": 100 * text.count("!") / nw,
        "emoji_per_100w": 100 * len(_EMOJI_RE.findall(text)) / nw,
        "distinct_trigram_ratio": (len(set(tris)) / len(tris)) if len(tris) >= 20 else 1.0,
        "caps_word_ratio": len(caps) / nw,
        "cjk_ratio": len(_CJK_RE.findall(text)) / max(1, len(text)),
        "char_runs": len(_RUN_RE.findall(text)),
    }


def reject_reply(text: str, cfg: dict) -> str | None:
    if "<think>" in text or "</think>" in text:
        return "think_leak"
    s = reply_stats(text)
    if s["chars"] < cfg["min_chars"]:
        return "too_short"
    if s["chars"] > cfg["max_chars"]:
        return "too_long"
    if cfg.get("language") == "en" and s["cjk_ratio"] > 0.05:
        return "language"
    if _REFUSAL_RE.search(text):
        return "refusal"
    if s["excl_per_100w"] > cfg["max_excl_per_100w"]:
        return "exclamation_spam"
    if s["emoji_per_100w"] > cfg["max_emoji_per_100w"]:
        return "emoji_spam"
    if s["caps_word_ratio"] > cfg["max_caps_word_ratio"]:
        return "caps_spam"
    if s["distinct_trigram_ratio"] < cfg["min_distinct_trigram_ratio"]:
        return "repetitive"
    if s["char_runs"] > 2:
        return "char_runs"
    return None
