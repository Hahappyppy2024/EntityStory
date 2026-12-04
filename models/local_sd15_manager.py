from __future__ import annotations

from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline


class LocalSD15Manager:
    _pipe = None
    _loaded_model_path = None

    @classmethod
    def get_pipe(cls, model_path: str):
        model_path = str(Path(model_path))
        if cls._pipe is not None and cls._loaded_model_path == model_path:
            return cls._pipe

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        pipe = StableDiffusionPipeline.from_pretrained(model_path, torch_dtype=dtype)
        pipe.safety_checker = None
        pipe.enable_attention_slicing()

        if torch.cuda.is_available():
            try:
                pipe = pipe.to('cuda')
            except Exception:
                pipe.enable_model_cpu_offload()
        cls._pipe = pipe
        cls._loaded_model_path = model_path
        return cls._pipe
