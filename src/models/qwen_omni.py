"""Qwen-Omni run locally with Hugging Face transformers (intended for a Colab GPU, see notebooks/).
UNTESTED in the dev sandbox (no GPU): check it on Colab with 2 segments first."""
from .base import BaseModel, ModelResult


class QwenOmniModel(BaseModel):
    name = "qwen_omni"

    def __init__(self, cfg):
        super().__init__(cfg)
        import torch
        from transformers import AutoProcessor
        self.torch = torch
        self.model_id = cfg["model_id"]
        if "Qwen3" in self.model_id:
            from transformers import Qwen3OmniMoeForConditionalGeneration as Cls
        else:
            from transformers import Qwen2_5OmniForConditionalGeneration as Cls
        self.model = Cls.from_pretrained(self.model_id, torch_dtype="auto", device_map="auto")
        if hasattr(self.model, "disable_talker"):
            self.model.disable_talker()  # text answers only, saves memory/time
        self.processor = AutoProcessor.from_pretrained(self.model_id)

    def generate(self, prompt, inputs, mode):
        from qwen_omni_utils import process_mm_info
        content = []
        use_audio_in_video = bool(inputs["video"] and inputs["video_has_audio"])
        if inputs["video"]:
            content.append({"type": "video", "video": inputs["video"]})
        elif inputs["audio"]:
            content.append({"type": "audio", "audio": inputs["audio"]})
        content.append({"type": "text", "text": prompt})
        conv = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        audios, images, videos = process_mm_info(conv, use_audio_in_video=use_audio_in_video)
        batch = self.processor(text=text, audio=audios, images=images, videos=videos, return_tensors="pt",
                               padding=True, use_audio_in_video=use_audio_in_video)
        batch = batch.to(self.model.device).to(self.model.dtype)

        def _go():
            with self.torch.no_grad():
                out = self.model.generate(**batch, use_audio_in_video=use_audio_in_video, max_new_tokens=300,
                                          do_sample=False, return_audio=False)
            return out[0] if isinstance(out, tuple) else out

        ids, dt = self.timed(_go)
        ids = getattr(ids, "sequences", ids)
        n_in = batch["input_ids"].shape[1]
        answer = self.processor.batch_decode(ids[:, n_in:], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        return ModelResult(answer, dt, n_in, int(ids.shape[1] - n_in), self.model_id)
