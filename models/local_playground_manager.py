from __future__ import annotations

# Load Playground once per process and reuse the same Diffusers pipeline across
# scenes. The cache key includes every model-construction option.

import os
from pathlib import Path

import torch
from diffusers import DiffusionPipeline, EDMDPMSolverMultistepScheduler


class LocalPlaygroundManager:
    """Load and cache one local Playground v2.5 Diffusers pipeline."""

    _pipe = None
    _loaded_key = None

    @classmethod
    def get_pipe(cls, model_path: str):
        resolved_path = str(Path(model_path).expanduser().resolve())
        device = os.getenv(
            "PLAYGROUND_DEVICE",
            "cuda" if torch.cuda.is_available() else "cpu",
        ).strip()
        dtype_name = os.getenv(
            "PLAYGROUND_DTYPE",
            "float16" if device.startswith("cuda") else "float32",
        ).strip().lower()
        scheduler_name = os.getenv(
            "PLAYGROUND_SCHEDULER",
            "edm_dpm",
        ).strip().lower()
        variant = os.getenv("PLAYGROUND_VARIANT", "auto").strip().lower()
        loaded_key = (
            resolved_path,
            device,
            dtype_name,
            scheduler_name,
            variant,
        )

        if cls._pipe is not None and cls._loaded_key == loaded_key:
            # Avoid reloading several gigabytes of weights for every scene.
            return cls._pipe

        path = Path(resolved_path)
        if not path.is_dir():
            raise FileNotFoundError(
                f"Playground model directory does not exist: {path}"
            )

        required_dirs = {
            "scheduler",
            "tokenizer",
            "tokenizer_2",
            "text_encoder",
            "text_encoder_2",
            "unet",
            "vae",
        }
        missing = sorted(
            name for name in required_dirs if not (path / name).is_dir()
        )
        if missing:
            raise FileNotFoundError(
                "The Playground directory is not a complete Diffusers model. "
                f"Missing: {', '.join(missing)}"
            )

        dtype_map = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        if dtype_name not in dtype_map:
            raise ValueError(
                "PLAYGROUND_DTYPE must be float16, bfloat16, or float32."
            )
        dtype = dtype_map[dtype_name]
        if not device.startswith("cuda") and dtype != torch.float32:
            dtype = torch.float32

        common_kwargs = {
            "torch_dtype": dtype,
            "use_safetensors": True,
            "local_files_only": True,
        }
        if variant in {"", "none"}:
            pipe = DiffusionPipeline.from_pretrained(
                resolved_path,
                **common_kwargs,
            )
        elif variant == "auto":
            try:
                pipe = DiffusionPipeline.from_pretrained(
                    resolved_path,
                    variant="fp16",
                    **common_kwargs,
                )
            except (OSError, ValueError):
                pipe = DiffusionPipeline.from_pretrained(
                    resolved_path,
                    **common_kwargs,
                )
        else:
            pipe = DiffusionPipeline.from_pretrained(
                resolved_path,
                variant=variant,
                **common_kwargs,
            )

        if scheduler_name in {"edm_dpm", "edm", "playground"}:
            # Use the EDM DPM scheduler selected for the Playground setting.
            pipe.scheduler = EDMDPMSolverMultistepScheduler.from_config(
                pipe.scheduler.config
            )
        elif scheduler_name not in {"model_default", "default", ""}:
            raise ValueError(
                "PLAYGROUND_SCHEDULER must be edm_dpm or model_default."
            )

        pipe.set_progress_bar_config(disable=False)
        if device.startswith("cuda"):
            pipe = pipe.to(device)
        else:
            pipe = pipe.to("cpu")

        if os.getenv(
            "PLAYGROUND_ENABLE_ATTENTION_SLICING",
            "false",
        ).strip().lower() in {"1", "true", "yes", "on"}:
            pipe.enable_attention_slicing()

        cls._pipe = pipe
        cls._loaded_key = loaded_key
        return cls._pipe
