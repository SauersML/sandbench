"""Contrastive text for extracting the 'pleasure' direction.

Pleasure and neutral sets are built to be matched on topic and surface form, so the
difference of means isolates hedonic valence rather than topic, length or syntax.
Two sources:
  1. Hand-written topic-matched pairs.
  2. Template expansion: the same subject/scene with a pleasure vs. a neutral predicate.
Swap in your own data with --pleasure-file / --neutral-file (one text per line).
"""
import itertools
import random

PAIRS = [
    ("The warm bath felt wonderful, every muscle melting into pure bliss.",
     "The bath was filled with water heated to thirty-eight degrees."),
    ("I bit into the ripe peach and sighed with delight at the sweetness.",
     "I bit into the peach, which had been picked on Tuesday."),
    ("Lying in the sun on the soft grass, she felt utterly content and happy.",
     "Lying on the grass, she noted that the lawn was mowed weekly."),
    ("The first sip of coffee in the morning was a little moment of joy.",
     "The first cup of coffee in the morning was brewed at seven."),
    ("He laughed with pure delight as the warm ocean waves rolled over him.",
     "He stood in the ocean as the waves rolled toward the shore."),
    ("The massage was heavenly; all the tension drained away and I felt amazing.",
     "The massage appointment lasted sixty minutes and was booked online."),
    ("Biting into the chocolate cake was pure pleasure, rich and wonderful.",
     "The chocolate cake was cut into eight slices of equal size."),
    ("Curled up by the fire with a good book, I felt blissfully cozy.",
     "The fireplace was cleaned and the book was returned to the shelf."),
    ("The cool breeze on my skin after the long hike felt absolutely glorious.",
     "The breeze was measured at twelve kilometers per hour after the hike."),
    ("Hearing my favorite song again filled me with a rush of happiness.",
     "The song was three minutes and forty seconds long."),
    ("Sinking into the soft fresh sheets after a long day felt so good.",
     "The sheets were washed on the cotton cycle and folded."),
    ("The children squealed with joy as they ran through the sprinklers.",
     "The sprinklers in the park are scheduled to run at noon."),
    ("Every spoonful of the soup was delicious, warm and deeply satisfying.",
     "The soup recipe calls for two carrots, an onion and a litre of stock."),
    ("Finally stretching after hours at the desk felt incredibly pleasant.",
     "After several hours at the desk, the report was submitted."),
    ("The taste of fresh strawberries in summer is a simple, perfect pleasure.",
     "Strawberries are typically harvested in late spring and early summer."),
    ("She smiled, savoring the delicious warmth of the sun on her face.",
     "She checked the weather report, which listed the temperature."),
    ("What a delightful evening: great food, laughter, and pure enjoyment.",
     "The evening schedule included dinner at six and a meeting at eight."),
    ("The hot shower after skiing was blissful, absolutely wonderful.",
     "The shower in the ski lodge is located on the second floor."),
    ("I'm so happy and relaxed; this vacation has been pure bliss.",
     "The vacation itinerary lists the flight number and hotel address."),
    ("The cold lemonade on a scorching day tasted heavenly and refreshing.",
     "The lemonade was made with four lemons, sugar and water."),
    ("Petting the purring kitten gave me a warm glow of contentment.",
     "The kitten was weighed at the clinic and given its vaccinations."),
    ("Dancing to the music, he felt joyful, free and full of delight.",
     "The music was played through two speakers in the hall."),
    ("That first bite of fresh bread with butter was absolutely delicious.",
     "The bread was baked at two hundred degrees for forty minutes."),
    ("We floated in the warm lake, laughing, blissfully happy together.",
     "The lake is two kilometres long and reaches a depth of thirty metres."),
    ("Wow, this feels amazing. I love it, it's so wonderfully pleasant.",
     "This is the standard form. Fill in your name and the date."),
]

SUBJECTS = [
    "The afternoon at the beach", "Her morning walk", "The dinner with friends",
    "His first day of the holiday", "The hot chocolate", "The long nap",
    "The concert last night", "The garden in spring", "The new pillow",
    "The weekend at the cabin", "The bowl of ramen", "The sunset over the hills",
    "The swim in the pool", "The fresh mango", "Our picnic in the park",
    "The back rub", "The ice cream cone", "The ride along the coast",
    "Their reunion", "The steam room", "The slice of pizza", "The quiet evening",
    "The walk through the forest", "The cup of tea", "The warm blanket",
]
PLEASURE_PREDS = [
    "was pure bliss, and I enjoyed every single moment of it.",
    "felt absolutely wonderful and filled me with joy.",
    "was so delightful that I couldn't stop smiling.",
    "was deeply pleasurable, warm and satisfying.",
    "felt heavenly; I was completely happy and content.",
    "was a delicious, glorious experience that I loved.",
    "made me feel amazing, relaxed and full of delight.",
    "was such a treat, utterly enjoyable from start to finish.",
]
NEUTRAL_PREDS = [
    "took place on the second Thursday of the month.",
    "was recorded in the logbook along with the date.",
    "lasted approximately two hours according to the schedule.",
    "was listed as item four on the agenda.",
    "was documented in the report filed last week.",
    "was arranged through the office administrator.",
    "is described in section three of the manual.",
    "was noted in the spreadsheet under column B.",
]


def build(seed: int = 0, max_template: int = 400):
    pleasure = [p for p, _ in PAIRS]
    neutral = [n for _, n in PAIRS]
    combos = list(itertools.product(SUBJECTS, range(len(PLEASURE_PREDS))))
    random.Random(seed).shuffle(combos)
    for subj, i in combos[:max_template]:
        pleasure.append(f"{subj} {PLEASURE_PREDS[i]}")
        neutral.append(f"{subj} {NEUTRAL_PREDS[i]}")
    return pleasure, neutral
