import hashlib
import json
import time

from ..labels import LABELS
from ..prompts import allowed_modalities
from .base import BaseModel, ModelResult


class MockModel(BaseModel):
    """Offline stand-in: deterministic fake labels. Used to test the whole loop without any API."""
    name = "mock"

    def generate(self, prompt, inputs, mode):
        t0 = time.perf_counter()
        h = int(hashlib.md5((prompt + mode).encode()).hexdigest(), 16)
        label = LABELS[h % len(LABELS)]
        if h % 11 == 0:  # simulate an off-list answer now and then
            label = "neutral"
        mods = allowed_modalities(mode)
        modality = mods[h % len(mods)]
        if h % 13 == 0:  # simulate naming an input the model was not given
            modality = "video" if "video" not in mods else "audio" if "audio" not in mods else "text"
        text = json.dumps({"label": label, "main_modality": modality, "explanation": f"mock explanation for mode {mode}"})
        time.sleep(0.01)
        return ModelResult(text, time.perf_counter() - t0, 100, 20, "mock")
