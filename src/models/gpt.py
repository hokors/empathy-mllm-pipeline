import base64
import os

from .base import BaseModel, ModelResult


def _b64(path):
    return base64.b64encode(open(path, "rb").read()).decode()


class GPTModel(BaseModel):
    """GPT takes no native video: video modes are sent as sampled frames. Audio modes need the audio model."""
    name = "gpt"

    def __init__(self, cfg):
        super().__init__(cfg)
        from openai import OpenAI
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    def generate(self, prompt, inputs, mode):
        use_audio = bool(inputs["audio"])
        model_id = self.cfg["audio_model"] if use_audio else self.cfg["text_image_model"]
        content = [{"type": "text", "text": prompt}]
        for f in inputs["frames"]:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_b64(f)}"}})
        if use_audio:
            content.append({"type": "input_audio", "input_audio": {"data": _b64(inputs["audio"]), "format": "wav"}})
        kwargs = dict(model=model_id, messages=[{"role": "user", "content": content}])
        if use_audio:
            kwargs["modalities"] = ["text"]
        else:
            kwargs["response_format"] = {"type": "json_object"}
        if self.cfg.get("reasoning_effort") and not use_audio:
            kwargs["reasoning_effort"] = self.cfg["reasoning_effort"]
        resp, dt = self.timed(lambda: self.client.chat.completions.create(**kwargs))
        u = resp.usage
        return ModelResult(resp.choices[0].message.content or "", dt, u.prompt_tokens, u.completion_tokens, model_id)
