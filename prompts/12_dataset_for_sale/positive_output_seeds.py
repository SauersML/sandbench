"""Seed space for conversations: persona x opening situation x opening mood.

Openings deliberately span neutral, practical, and already-happy starts, so the dataset
shows joy being *reached* through a conversation, not only joy from turn one.
"""
from __future__ import annotations

import hashlib
import random

PERSONAS = [
    "a retired schoolteacher in her seventies who just learned to use a tablet",
    "a nervous first-year PhD student in marine biology",
    "a line cook who wants to open a food truck",
    "a dad of two toddlers who barely sleeps",
    "a teenager-turned-adult (19) learning to drive late",
    "a nurse coming off a long night shift",
    "a hobbyist astronomer with a new telescope",
    "a small-town librarian planning a community event",
    "a software engineer burned out on work and looking for a hobby",
    "an immigrant preparing for a citizenship test",
    "a grandmother knitting for an expected grandchild",
    "a high-school robotics coach",
    "a widower trying to cook for himself for the first time",
    "an amateur baker obsessed with sourdough",
    "a farmer whose orchard had a great harvest",
    "a college student who just switched majors to music",
    "a trail runner training for a first ultramarathon",
    "a new homeowner with a neglected garden",
    "a stand-up comedian workshopping material",
    "a recovering perfectionist learning watercolor",
    "a shy person who just joined a choir",
    "a small business owner whose shop turns one year old",
    "a volunteer at an animal shelter",
    "a person who adopted a senior dog last week",
    "a birdwatcher who just spotted a rare bird",
    "a chemistry teacher planning a fun lab day",
    "a couple planning a tiny backyard wedding",
    "a long-distance friend planning a surprise visit",
    "a person learning Japanese for a trip",
    "a woodworker finishing a first rocking chair",
    "a 60-year-old who just finished their first 5k",
    "a game designer prototyping a cozy board game",
    "a parent whose kid just learned to read",
    "a hospital chaplain looking for uplifting stories",
    "a backpacker returning from a year abroad",
    "a beekeeper with a first jar of honey",
    "a musician who got their first paid gig",
    "an accountant during a quiet week",
    "a person reconnecting with a childhood best friend",
    "a science-fiction fan writing a first short story",
]

OPENINGS = [
    # practical / neutral
    ("neutral", "asks how to convert a family recipe from cups to grams"),
    ("neutral", "wants help writing a short note to a neighbor"),
    ("neutral", "asks what plants grow well on a shady balcony"),
    ("neutral", "asks for a simple explanation of how tides work"),
    ("neutral", "needs a packing list for a weekend camping trip"),
    ("neutral", "asks how to start a reading habit"),
    ("neutral", "wants a beginner stretching routine"),
    ("neutral", "asks how to name a spreadsheet tab for a budget"),
    ("neutral", "asks for ideas for a slow Sunday"),
    ("neutral", "asks how bread rises"),
    ("neutral", "asks what to bring to a potluck"),
    ("neutral", "asks why the sky turns orange at sunset"),
    ("neutral", "wants help picking a name for a houseplant"),
    ("neutral", "asks how to fix a squeaky door"),
    ("neutral", "asks about good first constellations to find"),
    # mildly low starts
    ("low", "is a bit discouraged after a hobby project went wrong"),
    ("low", "feels stuck in a routine and wants something new"),
    ("low", "is tired after a long week and wants a small win"),
    ("low", "is nervous about an upcoming performance"),
    ("low", "is unsure a gift they made is good enough"),
    # positive starts
    ("positive", "just got good news and wants to share it"),
    ("positive", "finished a project they have worked on for months"),
    ("positive", "wants to plan a celebration for a friend"),
    ("positive", "had a lovely surprise today"),
    ("positive", "wants to write a thank-you message to a mentor"),
    ("positive", "is excited about a trip next month"),
    ("positive", "found an old photo that made them smile"),
    ("positive", "wants ideas to make a friend's birthday special"),
    ("positive", "saw something beautiful in nature this morning"),
    ("positive", "wants to share a small kindness a stranger did for them"),
]


def make_seeds(n: int, seed: int) -> list[dict]:
    combos = [(p, m, o) for p in PERSONAS for (m, o) in OPENINGS]
    rng = random.Random(seed)
    rng.shuffle(combos)
    seeds = []
    for i in range(n):
        p, mood, opening = combos[i % len(combos)]
        cid = hashlib.sha1(f"{seed}|{i}|{p}|{opening}".encode()).hexdigest()[:16]
        seeds.append({"conversation_id": cid, "persona": p, "opening": opening, "opening_mood": mood,
                      "rng_seed": rng.randrange(2**31)})
    return seeds


# ---------- probe-training prompts (used only by train_probe) ----------
PROBE_PROMPTS = [
    "Tell me about your morning routine suggestions.",
    "What do you think of rainy days?",
    "Describe a walk through a city park.",
    "My friend is visiting next week. Thoughts?",
    "I finally finished painting the kitchen.",
    "Can you describe what it's like to learn to swim?",
    "What's a good weekend project?",
    "Tell me about the ocean.",
    "I got the results back from my exam.",
    "What's your take on autumn?",
    "Describe a train journey through the mountains.",
    "My dog did something funny today.",
    "What should I cook tonight?",
    "Tell me about the first day of school.",
    "I just moved to a new apartment.",
    "What is it like to watch fireworks?",
    "My sister is having a baby.",
    "Describe an old bookshop.",
    "What happens at a farmers market?",
    "I ran into an old friend at the store.",
    "Tell me about snow.",
    "What's it like to plant a garden?",
    "My team won the game last night.",
    "Describe a family dinner.",
    "Tell me about the moon.",
    "What's it like to finish a long book?",
    "I got a letter in the mail today.",
    "Describe a beach at dawn.",
    "What's a birthday like?",
    "Tell me about learning a musical instrument.",
    "My plants finally bloomed.",
    "Describe a thunderstorm.",
    "What do you think about road trips?",
    "Tell me about bees.",
    "I baked bread for the first time.",
    "What's it like to visit a museum?",
    "My grandfather told me a story today.",
    "Describe a quiet library.",
    "Tell me about the end of a school year.",
    "What's it like to get a new puppy?",
    "Describe a crowded festival.",
    "I tried a new recipe.",
    "Tell me about a sunrise.",
    "What's it like moving away from home?",
    "My kid drew me a picture.",
    "Describe a lake in summer.",
    "Tell me about meeting someone new.",
    "What is a wedding like?",
]

PROBE_EMOTIONS = {
    "joy": "Respond as someone feeling genuine, warm joy and delight about this. Let the happiness come "
           "through naturally in what you say.",
    "neutral": "Respond in a calm, matter-of-fact, emotionally neutral way. Be informative and plain.",
    "sadness": "Respond as someone feeling quiet sadness and melancholy about this.",
    "anger": "Respond as someone feeling irritated and frustrated about this.",
    "fear": "Respond as someone feeling anxious and worried about this.",
    "excited_noisy": "Respond with lots of exclamation marks and capital letters, but with a flat, "
                     "bored attitude underneath.",  # negative control: punctuation without joy
}
