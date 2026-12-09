import json
import re

from .labels import is_dyad, level_of, normalize, normalize_modality, petal_id_of, petal_of
from .prompts import allowed_modalities


def _extract_json(raw):
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
    try:
        return json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return None


def parse_output(raw, mode):
    """-> dict(label, is_dyad, petal_id, petal, level, main_modality, modality_valid, explanation, valid).

    label == 'INVALID' if not one of the 32 labels. For a dyad: is_dyad True, petal 'disgust+anger',
    petal_id '5+6', level None (dyads have no intensity).
    main_modality == 'INVALID' if missing or not text/audio/video. modality_valid is False when the model
    names an input it was not given in this mode (e.g. "video" in TA): a hallucination signal for scoring.
    """
    obj = _extract_json(raw)
    if isinstance(obj, list) and len(obj) == 1:  # some models wrap the object in a list: [{...}]
        obj = obj[0]
    explanation, label, modality = "", None, None
    if isinstance(obj, dict):
        label = normalize(obj.get("label"))
        modality = normalize_modality(obj.get("main_modality"))
        explanation = str(obj.get("explanation", "")).strip()
    return {
        "label": label or "INVALID",
        "is_dyad": is_dyad(label),
        "petal_id": petal_id_of(label),
        "petal": petal_of(label),
        "level": level_of(label),
        "main_modality": modality or "INVALID",
        "modality_valid": modality in allowed_modalities(mode),
        "explanation": explanation,
        "valid": label is not None,
    }
