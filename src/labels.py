"""16-label Plutchik set: 8 petals x 2 intensity levels (the most intense level of each petal is dropped)."""
import re

PETALS = {  # petal -> [mild, strong]
    "joy": ["serenity", "joy"],
    "trust": ["acceptance", "trust"],
    "fear": ["apprehension", "fear"],
    "surprise": ["distraction", "surprise"],
    "sadness": ["pensiveness", "sadness"],
    "disgust": ["boredom", "disgust"],
    "anger": ["annoyance", "anger"],
    "anticipation": ["interest", "anticipation"],
}
DROPPED = ["ecstasy", "admiration", "terror", "amazement", "grief", "loathing", "rage", "vigilance"]

LABELS = [l for ls in PETALS.values() for l in ls]
LABEL_INFO = {l: (petal, i + 1) for petal, ls in PETALS.items() for i, l in enumerate(ls)}  # level 1=mild 2=strong


def normalize(text):
    """Map raw model text to one of the 16 labels, else None."""
    if not isinstance(text, str):
        return None
    t = re.sub(r"[^a-z]", "", text.lower())
    return t if t in LABEL_INFO else None


def petal_of(label):
    return LABEL_INFO[label][0] if label in LABEL_INFO else None


def level_of(label):
    return LABEL_INFO[label][1] if label in LABEL_INFO else None
