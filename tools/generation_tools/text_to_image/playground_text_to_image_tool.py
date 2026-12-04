from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path

import torch

from framework.user_input import UserInput
from models.local_playground_manager import LocalPlaygroundManager
from tools.generation_tools.text_to_image.base_text_to_image_tool import (
    BaseTextToImageTool,
)
from tools.prompt_policy import count_tokenizers


class PlaygroundTextToImageTool(BaseTextToImageTool):
    """Local Playground v2.5 1024px text-to-image generation tool.

    Paper setting: 1024 x 1024 pixels, 30 denoising steps, guidance scale 3.0,
    and seed 42. Environment variables can override these values for ablations.
    """

    def __init__(self):
        super().__init__(
            tool_name="playground_text_to_image",
            output_dir=os.getenv("IMAGE_OUTPUT_DIR", "generated_images"),
        )
        self.model_path = os.getenv(
            "PLAYGROUND_MODEL_PATH",
            "models/playground_v2_5",
        ).strip()
        self.width = int(
            os.getenv("IMAGE_WIDTH", os.getenv("PLAYGROUND_WIDTH", "1024"))
        )
        self.height = int(
            os.getenv("IMAGE_HEIGHT", os.getenv("PLAYGROUND_HEIGHT", "1024"))
        )
        self.steps = int(
            os.getenv("PLAYGROUND_NUM_INFERENCE_STEPS", "30")
        )
        self.guidance_scale = float(
            os.getenv("PLAYGROUND_GUIDANCE_SCALE", "3.0")
        )
        self.seed = int(
            os.getenv("IMAGE_SEED", os.getenv("PLAYGROUND_SEED", "42"))
        )

        if self.width % 8 or self.height % 8:
            raise ValueError(
                "Playground width and height must be divisible by 8."
            )
        if self.steps < 1:
            raise ValueError(
                "PLAYGROUND_NUM_INFERENCE_STEPS must be at least 1."
            )

    @staticmethod
    def _sanitize_name(text: str) -> str:
        value = re.sub(r'[\\/:*?"<>|]', "_", str(text or "unknown").strip())
        return re.sub(r"\s+", "_", value)[:100]

    def inspect_prompt(self, prompt: str) -> dict:
        pipe = LocalPlaygroundManager.get_pipe(self.model_path)
        tokenizers = [
            ("tokenizer", getattr(pipe, "tokenizer", None)),
            ("tokenizer_2", getattr(pipe, "tokenizer_2", None)),
        ]
        info = count_tokenizers(tokenizers, prompt)
        info.update(
            {
                "tool_name": self.tool_name,
                "model_family": "playground-v2.5-1024px-aesthetic",
                "model_path": self.model_path,
            }
        )
        return info

    def generate(
        self,
        prompt: str,
        user_input: UserInput,
        negative_prompt: str = "",
        width: int | None = None,
        height: int | None = None,
        seed: int | None = None,
    ) -> dict:
        pipe = LocalPlaygroundManager.get_pipe(self.model_path)
        prompt_token_info = self.inspect_prompt(prompt)
        if prompt_token_info["exceeds_safe_limit"]:
            raise ValueError(
                "Playground prompt exceeds the configured safe token limit: "
                f"{prompt_token_info['max_count']} > "
                f"{prompt_token_info['safe_max_tokens']}. "
                "The Tool Adapter should compress it before generation."
            )

        effective_width = int(width if width is not None else self.width)
        effective_height = int(height if height is not None else self.height)
        effective_seed = int(seed if seed is not None else self.seed)
        if effective_width % 8 or effective_height % 8:
            raise ValueError("Generation width and height must be divisible by 8.")

        execution_device = getattr(pipe, "_execution_device", None)
        if execution_device is None:
            execution_device = (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        generator = torch.Generator(
            device=str(execution_device)
        ).manual_seed(effective_seed)

        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt or None,
            width=effective_width,
            height=effective_height,
            num_inference_steps=self.steps,
            guidance_scale=self.guidance_scale,
            generator=generator,
        )
        image = result.images[0]

        metadata = user_input.metadata or {}
        story_name = self._sanitize_name(
            metadata.get(
                "story_folder",
                metadata.get("story_id", "story"),
            )
        )
        scene_id = self._sanitize_name(
            metadata.get("scene_id", "scene")
        )
        image_output_dir = metadata.get("image_output_dir")
        story_output_dir = metadata.get("story_output_dir")
        if image_output_dir:
            save_dir = Path(image_output_dir) / story_name / scene_id
        elif story_output_dir:
            save_dir = Path(story_output_dir) / "images" / story_name / scene_id
        else:
            save_dir = Path(self.output_dir) / story_name / scene_id
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "edits").mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        file_name = (
            f"{story_name}_{scene_id}_playground_{timestamp}.png"
        )
        save_path = save_dir / file_name
        image.save(save_path)
        print(
            "[PlaygroundTextToImageTool] "
            f"Image saved to: {save_path}"
        )

        return {
            "image_path": str(save_path),
            "image_directory": str(save_dir),
            "file_name": file_name,
            "story_name": story_name,
            "scene_id": scene_id,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "tool_name": self.tool_name,
            "model_path": self.model_path,
            "model_family": "playground-v2.5-1024px-aesthetic",
            "width": effective_width,
            "height": effective_height,
            "seed": effective_seed,
            "num_inference_steps": self.steps,
            "guidance_scale": self.guidance_scale,
            "prompt_token_info": prompt_token_info,
        }
