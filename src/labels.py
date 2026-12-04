"""24-label Plutchik set: 8 petals x 3 intensity levels.

Petals are numbered 0-7 clockwise around Plutchik's wheel, starting at joy.
Levels: 1 = mild (outer ring), 2 = basic (middle ring), 3 = intense (centre).
"""
import re

PETALS = {  # petal -> [mild, basic, intense], in clockwise wheel order
    "joy": ["serenity", "joy", "ecstasy"],
    "trust": ["acceptance", "trust", "admiration"],
    "fear": ["apprehension", "fear", "terror"],
    "surprise": ["distraction", "surprise", "amazement"],
    "sadness": ["pensiveness", "sadness", "grief"],
    "disgust": ["boredom", "disgust", "loathing"],
    "anger": ["annoyance", "anger", "rage"],
    "anticipation": ["interest", "anticipation", "vigilance"],
}
LEVEL_NAMES = {1: "mild", 2: "basic", 3: "intense"}
PETAL_ID = {petal: i for i, petal in enumerate(PETALS)}  # joy=0, trust=1, ... anticipation=7

LABELS = [l for ls in PETALS.values() for l in ls]
LABEL_INFO = {l: (petal, i + 1) for petal, ls in PETALS.items() for i, l in enumerate(ls)}

# which input most influenced the label
MODALITIES = ["text", "audio", "video"]
_MODALITY_WORDS = {
    "text": ["text", "transcript", "words", "word", "speech content"],
    "audio": ["audio", "voice", "sound", "tone", "prosody"],
    "video": ["video", "face", "facial", "body", "visual", "expression", "gesture"],
}


def normalize(text):
    """Map raw model text to one of the 24 labels, else None."""
    if not isinstance(text, str):
        return None
    # the prompt lists labels as "interest (mild)"; models sometimes copy the tag
    t = re.sub(r"\((mild|basic|intense|strong)\)", "", text.lower())
    t = re.sub(r"[^a-z]", "", t)
    return t if t in LABEL_INFO else None


def normalize_modality(text):
    """Map raw model text to 'text' | 'audio' | 'video', else None (also None if it names more than one)."""
    if not isinstance(text, str):
        return None
    t = text.lower().strip()
    hits = [m for m, words in _MODALITY_WORDS.items() if any(w in t for w in words)]
    return hits[0] if len(hits) == 1 else None


def petal_of(label):
    return LABEL_INFO[label][0] if label in LABEL_INFO else None


def petal_id_of(label):
    return PETAL_ID[LABEL_INFO[label][0]] if label in LABEL_INFO else None


def level_of(label):
    return LABEL_INFO[label][1] if label in LABEL_INFO else None
