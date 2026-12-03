import time
from dataclasses import dataclass


@dataclass
class ModelResult:
    text: str
    latency_s: float
    input_tokens: int = 0
    output_tokens: int = 0
    model_id: str = ""


class BaseModel:
    """generate(prompt, inputs, mode) -> ModelResult. One fresh, independent call per segment (no history)."""
    name = "base"

    def __init__(self, cfg):
        self.cfg = cfg

    def generate(self, prompt, inputs, mode):
        raise NotImplementedError

    @staticmethod
    def timed(fn):
        t0 = time.perf_counter()
        out = fn()
        return out, time.perf_counter() - t0
