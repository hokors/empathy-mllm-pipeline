"""32-label Plutchik set: 24 petal labels (8 petals x 3 intensity levels) + 8 primary dyads.

Petals are numbered 0-7 clockwise around Plutchik's wheel, starting at joy.
Levels: 1 = mild (outer ring), 2 = basic (middle ring), 3 = intense (centre).
A primary dyad blends two neighbouring petals and has no intensity level.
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

DYADS = {  # primary dyad -> (petal, petal), two neighbours on the wheel, in clockwise order
    "love": ("joy", "trust"),
    "submission": ("trust", "fear"),
    "awe": ("fear", "surprise"),
    "disapproval": ("surprise", "sadness"),
    "remorse": ("sadness", "disgust"),
    "contempt": ("disgust", "anger"),
    "aggressiveness": ("anger", "anticipation"),
    "optimism": ("anticipation", "joy"),
}

PETAL_LABELS = [l for ls in PETALS.values() for l in ls]
LABELS = PETAL_LABELS + list(DYADS)  # all 32
LABEL_INFO = {l: (petal, i + 1) for petal, ls in PETALS.items() for i, l in enumerate(ls)}  # petal labels only

# which input most influenced the label
MODALITIES = ["text", "audio", "video"]
_MODALITY_WORDS = {
    "text": ["text", "transcript", "words", "word", "speech content"],
    "audio": ["audio", "voice", "sound", "tone", "prosody"],
    "video": ["video", "face", "facial", "body", "visual", "expression", "gesture"],
}


def normalize(text):
    """Map raw model text to one of the 32 labels, else None."""
    if not isinstance(text, str):
        return None
    # the prompt lists labels as "interest (mild)" / "love (joy + trust)"; models sometimes copy the tag
    t = re.sub(r"\([^)]*\)", "", text.lower())
    t = re.sub(r"[^a-z]", "", t)
    t = SYNONYMS.get(t, t)
    return t if t in LABEL_INFO or t in DYADS else None


# Group decision (Dec 2026), applied to every model: other names for one of the 32 labels.
# "sad" / "anticipating" are word forms of sadness / anticipation.
# "disappointment" is a common name for Plutchik's surprise + sadness dyad, which our list calls "disapproval".
SYNONYMS = {"disappointment": "disapproval", "sad": "sadness", "anticipating": "anticipation"}


def normalize_modality(text):
    """Map raw model text to 'text' | 'audio' | 'video', else None (also None if it names more than one)."""
    if not isinstance(text, str):
        return None
    t = text.lower().strip()
    hits = [m for m, words in _MODALITY_WORDS.items() if any(w in t for w in words)]
    return hits[0] if len(hits) == 1 else None


def is_dyad(label):
    return label in DYADS


def petals_of(label):
    """The label's petal set: [petal] for a petal label, [petal, petal] for a dyad, [] if unknown."""
    if label in LABEL_INFO:
        return [LABEL_INFO[label][0]]
    return list(DYADS.get(label, ()))


def petal_of(label):
    """'anger' for a petal label, 'disgust+anger' for a dyad, None if unknown."""
    return "+".join(petals_of(label)) or None


def petal_id_of(label):
    """0-7 for a petal label, '5+6' for a dyad, None if unknown."""
    ids = [str(PETAL_ID[pt]) for pt in petals_of(label)]
    if not ids:
        return None
    return int(ids[0]) if len(ids) == 1 else "+".join(ids)


def level_of(label):
    """1-3 for a petal label; None for a dyad (no intensity) or unknown."""
    return LABEL_INFO[label][1] if label in LABEL_INFO else None
