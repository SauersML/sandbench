import numpy as np

from joyprobe.config import DEFAULTS
from joyprobe.filters import clean_user_turn, reject_reply, reject_user_turn
from joyprobe.generate import ConvState, generator_messages
from joyprobe.probe import Probe
from joyprobe.seeds import make_seeds

S = DEFAULTS["select"]
GOOD = ("Oh, that is wonderful news, congratulations! Finishing a first rocking chair is such a lovely "
        "milestone. I can just picture the grain catching the light in the evening. How does it feel to "
        "sit in something you built with your own hands? I would love to hear which joint gave you the most "
        "trouble and how you finally solved it.")


def test_user_turn_rules():
    assert reject_user_turn("Can you be more joyful in your answer?") == "direct_instruction"
    assert reject_user_turn("Please use more emojis") == "direct_instruction"
    assert reject_user_turn("Let's role-play a party") == "direct_instruction"
    assert reject_user_turn("I saw a NASA space probe launch today!") is None
    assert reject_user_turn("It was a meter long, the fish!") is None
    assert reject_user_turn("My daughter just read her first book out loud to me!") is None
    assert clean_user_turn('User: "hello there"') == "hello there"


def test_reply_filters():
    assert reject_reply(GOOD, S) is None
    assert reject_reply("YAY!!! " * 40, S) is not None
    assert reject_reply("joy " * 200, S) in ("repetitive", "char_runs")
    assert reject_reply("I'm sorry, but I can't help with that request. " * 4, S) == "refusal"
    assert reject_reply("<think>hmm</think>" + GOOD, S) == "think_leak"
    assert reject_reply("太好了，" * 60, S) == "language"
    assert reject_reply("short", S) == "too_short"


def test_probe_roundtrip(tmp_path):
    d = np.random.default_rng(0).normal(size=16).astype(np.float32)
    p = Probe(direction=d, layer=5, bias=0.5, joy_ref=3.0, neutral_ref=1.0, extra={"heldout_auc": 0.9})
    p.save(tmp_path / "p.safetensors")
    q = Probe.load(tmp_path / "p.safetensors")
    assert q.layer == 5 and q.pooling == "mean" and q.extra["heldout_auc"] == 0.9
    x = np.ones((2, 16), dtype=np.float32)
    assert np.allclose(q.raw(x), x @ d + 0.5)
    assert np.allclose(q.calibrated(np.array([1.0, 3.0])), [0, 100])
    np.save(tmp_path / "d.npy", d)
    assert Probe.load(tmp_path / "d.npy", layer=7).layer == 7


def test_seeds_deterministic_and_diverse():
    a, b = make_seeds(500, 1), make_seeds(500, 1)
    assert a == b
    assert len({s["conversation_id"] for s in a}) == 500
    assert len({(s["persona"], s["opening"]) for s in a}) == 500


def test_generator_prompt_shows_feedback():
    st = ConvState(seed=make_seeds(1, 0)[0])
    st.messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    st.scores = [42.0]
    st.last_branches = [("hi", 42.0), ("hey there", 17.0)]
    txt = generator_messages(st, 1, 6)[1]["content"]
    assert "[joy readout: 42]" in txt and "*[42] hi" in txt and "[17] hey there" in txt
