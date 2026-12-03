import json
import re

from .labels import normalize, petal_of, level_of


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


def parse_output(raw):
    """-> dict(label, petal, level, explanation, valid). label == 'INVALID' if not one of the 16 labels."""
    obj = _extract_json(raw)
    explanation = ""
    label = None
    if isinstance(obj, dict):
        label = normalize(obj.get("label"))
        explanation = str(obj.get("explanation", "")).strip()
    return {
        "label": label or "INVALID",
        "petal": petal_of(label),
        "level": level_of(label),
        "explanation": explanation,
        "valid": label is not None,
    }
