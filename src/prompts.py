from .labels import PETALS

MODE_FLAGS = {  # text, audio, video
    "T": (True, False, False),
    "TA": (True, True, False),
    "TV": (True, False, True),
    "AV": (False, True, True),
    "TAV": (True, True, True),
}


def mode_flags(mode):
    return MODE_FLAGS[mode]


def _inputs_desc(mode):
    t, a, v = MODE_FLAGS[mode]
    parts = []
    if t:
        parts.append("a transcript of the words spoken")
    if a:
        parts.append("the audio (the speaker's voice)")
    if v:
        parts.append("the video (the speaker's face and body)" + ("" if a else ", without sound"))
    return " and ".join(parts)


def build_prompt(mode, transcript):
    t, _, _ = MODE_FLAGS[mode]
    family_lines = "\n".join(f"- {p}: {mild} (mild), {strong} (strong)" for p, (mild, strong) in PETALS.items())
    prompt = (
        "You are annotating the emotion expressed by the speaker in a short (about 10 seconds) segment of a "
        "Filipino political video (a street interview or a vlog). Speech may be Tagalog, English, or a mix.\n\n"
        "Choose exactly ONE label from this list (Plutchik's wheel, 8 emotion families, 2 intensity levels each):\n"
        f"{family_lines}\n\n"
        f"You are given ONLY: {_inputs_desc(mode)}. Base your answer strictly on what is present in these inputs. "
        "Do not describe or assume any facial expression, tone of voice or words that you cannot actually perceive in them.\n\n"
        "Reply with JSON only, no other text:\n"
        '{"label": "<one of the 16 labels>", '
        '"explanation": "<2-4 sentences giving concrete evidence for the label and saying which input '
        '(words, voice, or face/body) supports it>"}'
    )
    if t:
        prompt += f'\n\nTranscript:\n"""{transcript.strip() or "(no speech detected)"}"""'
    return prompt
