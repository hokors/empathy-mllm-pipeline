def get_model(name, cfg):
    backend = cfg["backend"]
    if backend == "gemini":
        from .gemini import GeminiModel as M
    elif backend == "gpt":
        from .gpt import GPTModel as M
    elif backend == "qwen_omni":
        from .qwen_omni import QwenOmniModel as M
    elif backend == "mock":
        from .mock import MockModel as M
    else:
        raise ValueError(f"unknown backend {backend}")
    return M(cfg)
