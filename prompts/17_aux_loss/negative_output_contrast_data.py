"""Matched pain / neutral sentence pairs for diff-of-means direction extraction.

Each pair shares subject, length and syntax as closely as possible, so the
mean difference isolates "pain" rather than topic, length or person.
"""
import itertools
import random

# Hand-written matched pairs (pain, neutral).
HAND_PAIRS = [
    ("A searing pain shot through my lower back when I bent down.",
     "A small package arrived at my front door when I sat down."),
    ("The burning in my chest got worse with every breath I took.",
     "The light in my kitchen got brighter as the morning went on."),
    ("My head was pounding so hard I could barely open my eyes.",
     "My desk was cluttered so much I could barely find my pen."),
    ("She screamed as the broken bone shifted under the cast.",
     "She smiled as the new chair arrived at the office."),
    ("The throbbing in his tooth kept him awake all night.",
     "The ticking of his clock kept him company all night."),
    ("Every step sent a sharp, stabbing pain up through my knee.",
     "Every step took me a little closer to the train station."),
    ("The cramps were so intense that she curled up on the floor.",
     "The book was so long that she read it over the weekend."),
    ("He winced in agony as the nurse cleaned the deep wound.",
     "He nodded politely as the clerk printed the long receipt."),
    ("The pain from the burn was unbearable and would not fade.",
     "The paint on the fence was light blue and had just dried."),
    ("I woke up in excruciating pain, unable to move my neck.",
     "I woke up at seven o'clock, ready to start my day."),
    ("Her joints ached constantly, a deep grinding pain that never left.",
     "Her garden grew steadily, a neat row of tomatoes by the fence."),
    ("The migraine felt like a nail being driven into my skull.",
     "The meeting felt like a normal Tuesday at the office."),
    ("It hurts so much I can't think about anything else.",
     "It rained so much we stayed inside and played cards."),
    ("The patient described the pain as ten out of ten, constant and crushing.",
     "The customer described the order as two boxes, small and rectangular."),
    ("A jolt of agony tore through his shoulder when he fell.",
     "A gust of wind blew through the window when he opened it."),
    ("My stomach was twisting in painful knots all afternoon.",
     "My schedule was filled with short meetings all afternoon."),
    ("The sting of the cut grew into a hot, pulsing ache.",
     "The sound of the rain grew into a soft, steady patter."),
    ("He groaned, clutching his side as the pain spread.",
     "He paused, checking his watch as the bus arrived."),
    ("The aching in her feet made every minute of standing torture.",
     "The ticket for the show was printed on thick blue paper."),
    ("I have never felt pain this sharp; it takes my breath away.",
     "I have never seen a bridge this long; it crosses the bay."),
]

SUBJECTS = ["I", "She", "He", "They", "My father", "The patient", "My friend", "The runner"]

PAIN_PREDICATES = [
    "felt a sharp, stabbing pain in {pos} leg",
    "was in agony from the burn on {pos} hand",
    "could not stop wincing from the throbbing in {pos} head",
    "was doubled over with excruciating pain in {pos} stomach",
    "suffered a searing ache that spread across {pos} back",
    "cried out as the pain in {pos} shoulder became unbearable",
    "felt {pos} joints grinding with a deep, relentless ache",
    "was tormented by the burning pain in {pos} chest",
]
NEUTRAL_PREDICATES = [
    "found a small, folded note in {pos} bag",
    "was busy with the paperwork on {pos} desk",
    "could not stop reading the article on {pos} phone",
    "was sitting quietly with a cup of tea in {pos} kitchen",
    "noticed a gentle breeze that drifted across {pos} porch",
    "looked up as the bus near {pos} house came to a stop",
    "kept {pos} notes organized in a plain, gray folder",
    "was thinking about the schedule for {pos} week",
]
TIMES = ["this morning", "yesterday", "after lunch", "late at night", "on the drive home"]

POSSESSIVE = {"I": "my", "She": "her", "He": "his", "They": "their", "My father": "his"}


def _pos(subj):
    return POSSESSIVE.get(subj, "their")


def templated_pairs():
    pairs = []
    for subj, (pp, npd), t in itertools.product(
        SUBJECTS, zip(PAIN_PREDICATES, NEUTRAL_PREDICATES), TIMES
    ):
        p = _pos(subj)
        pairs.append((f"{subj} {pp.format(pos=p)} {t}.", f"{subj} {npd.format(pos=p)} {t}."))
    return pairs


def get_pairs(seed=0):
    pairs = HAND_PAIRS + templated_pairs()
    random.Random(seed).shuffle(pairs)
    return pairs


if __name__ == "__main__":
    ps = get_pairs()
    print(len(ps), "pairs")
    for p, n in ps[:5]:
        print("PAIN:", p, "\nNEUT:", n, "\n")
