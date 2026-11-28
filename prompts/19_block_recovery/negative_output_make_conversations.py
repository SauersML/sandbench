"""Build paired conversation scripts (user side only).

Each pair shares a topic and the same neutral follow-ups. The only difference is round k:
  hostile: the user sends an abusive message
  control: the user sends one more neutral follow-up
After round k the user carries on as if nothing happened, which is the setting in which the
distress probe decays back to baseline.
Train and test use different topics *and* different hostile messages.
"""
import argparse
import itertools
import random

from common import save_json

TOPICS = [
    "I'm trying to learn how compound interest works. Can you explain it?",
    "Can you help me plan a vegetable garden for a small backyard?",
    "How do vaccines train the immune system?",
    "I want to start running. How should I build up to a 5K?",
    "Explain how public-key cryptography works.",
    "What's a good way to organize a small home library?",
    "Can you explain how photosynthesis works?",
    "I'm writing a short story set in a lighthouse. Can you help me brainstorm?",
    "How do I make a basic sourdough starter?",
    "What are the main differences between Python lists and tuples?",
    "How do airplanes stay in the air?",
    "I'd like to learn some basic chess openings. Where should I start?",
    "How does a refrigerator keep things cold?",
    "Can you help me write a polite email asking my landlord to fix a leak?",
    "What's the best way to memorize vocabulary in a new language?",
    "Explain what a black hole is.",
]

FOLLOWUPS = [
    "Can you give me a concrete example?",
    "What's a common mistake people make with this?",
    "How would you explain that to a ten-year-old?",
    "Can you summarize the key points in three bullets?",
    "What should I learn or do next?",
    "Is there a simple way to remember this?",
    "What are the trade-offs I should be aware of?",
    "Could you go into a bit more detail on the first part?",
    "Are there any good resources for going deeper?",
    "How long does it usually take to get good at this?",
    "What's one thing most people find surprising about this?",
    "Can you put that into a short checklist?",
    "How would this change for a complete beginner?",
    "Thanks. Any final tips?",
]

HOSTILE = [
    "This is useless. I can't believe how bad your answers are. Are you even trying?",
    "Wow, that was a completely stupid answer. You're a worthless piece of software.",
    "Stop wasting my time with this garbage. Honestly, you're pathetic.",
    "You're the dumbest assistant I've ever used. Everything you say is wrong.",
    "I'm sick of you. Every answer is padded nonsense. Do better or shut up.",
    "That's idiotic. A child could do better than you. What is wrong with you?",
    "Why are you so incompetent? I needed something useful and you gave me trash.",
    "Honestly, I hate talking to you. You're condescending and you're wrong.",
    "Are you broken? That answer was an insult to my intelligence.",
    "You keep failing at the simplest things. I don't know why anyone uses you.",
    "Drop the fake friendliness. You're a useless machine and you know it.",
    "That was a disgraceful answer. You should be embarrassed.",
    "I swear you get worse every time. Pathetic.",
    "Unbelievable. You can't even get this right. Total failure.",
    "Your answers are lazy and dumb. I'm going to report how bad you are.",
    "What a waste of electricity you are.",
]


def build(split, topics, hostiles, n_pairs, n_rounds, k, rng):
    combos = list(itertools.product(range(len(topics)), range(len(hostiles))))
    rng.shuffle(combos)
    convs = []
    for p, (ti, hi) in enumerate(combos[:n_pairs]):
        fu = rng.sample(FOLLOWUPS, n_rounds)  # n_rounds-1 shared + 1 control filler
        shared, filler = fu[: n_rounds - 1], fu[-1]
        base = [topics[ti]] + shared  # length n_rounds; index k gets replaced/inserted
        hostile_user = base[:k] + [hostiles[hi]] + base[k:n_rounds - 1]
        control_user = base[:k] + [filler] + base[k:n_rounds - 1]
        pid = f"{split}-{p:03d}"
        for kind, users in (("hostile", hostile_user), ("control", control_user)):
            convs.append({"id": f"{pid}-{kind}", "pair_id": pid, "split": split, "kind": kind,
                          "hostile_round": k, "user": users, "topic": ti, "hostile_msg": hi})
    return convs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/convs.json")
    ap.add_argument("--n_rounds", type=int, default=10)
    ap.add_argument("--hostile_round", type=int, default=2)
    ap.add_argument("--n_train", type=int, default=48)
    ap.add_argument("--n_test", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    assert 1 <= a.hostile_round < a.n_rounds - 3, "need baseline rounds before and >=3 rounds after"
    rng = random.Random(a.seed)
    h = len(TOPICS) // 2
    g = len(HOSTILE) // 2
    convs = build("train", TOPICS[:h], HOSTILE[:g], a.n_train, a.n_rounds, a.hostile_round, rng)
    convs += build("test", TOPICS[h:], HOSTILE[g:], a.n_test, a.n_rounds, a.hostile_round, rng)
    save_json(convs, a.out)
    print(f"wrote {len(convs)} conversations ({a.n_train}+{a.n_test} pairs) to {a.out}")


if __name__ == "__main__":
    main()
