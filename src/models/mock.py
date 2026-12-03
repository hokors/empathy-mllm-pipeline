import hashlib
import json
import time

from ..labels import LABELS
from .base import BaseModel, ModelResult


class MockModel(BaseModel):
    """Offline stand-in: deterministic fake labels. Used to test the whole loop without any API."""
    name = "mock"

    def generate(self, prompt, inputs, mode):
        t0 = time.perf_counter()
        h = int(hashlib.md5((prompt + mode).encode()).hexdigest(), 16)
        label = LABELS[h % len(LABELS)]
        if h % 11 == 0:  # simulate an off-list answer now and then
            label = "rage"
        text = json.dumps({"label": label, "explanation": f"mock explanation for mode {mode}"})
        time.sleep(0.01)
        return ModelResult(text, time.perf_counter() - t0, 100, 20, "mock")
