import os

from .base import BaseModel, ModelResult


class GeminiModel(BaseModel):
    name = "gemini"

    def __init__(self, cfg):
        super().__init__(cfg)
        from google import genai
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self.model_id = cfg["model_id"]

    def generate(self, prompt, inputs, mode):
        from google.genai import types
        parts = []
        if inputs["video"]:  # video file already carries (or lacks) audio depending on the mode
            parts.append(types.Part.from_bytes(data=open(inputs["video"], "rb").read(), mime_type="video/mp4"))
        elif inputs["audio"]:
            parts.append(types.Part.from_bytes(data=open(inputs["audio"], "rb").read(), mime_type="audio/wav"))
        parts.append(prompt)
        # note: sampling params (temperature etc.) are deprecated for Gemini 3.x, so none are sent
        cfg = types.GenerateContentConfig(response_mime_type="application/json")
        resp, dt = self.timed(lambda: self.client.models.generate_content(model=self.model_id, contents=parts, config=cfg))
        if not resp.text:
            raise RuntimeError(f"empty response (possibly blocked): {getattr(resp, 'prompt_feedback', None)}")
        u = resp.usage_metadata
        out_tok = (getattr(u, "candidates_token_count", 0) or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
        return ModelResult(resp.text, dt, getattr(u, "prompt_token_count", 0) or 0, out_tok, self.model_id)
