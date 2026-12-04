from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path

import torch

from framework.user_input import UserInput
from models.local_sd15_manager import LocalSD15Manager
from tools.generation_tools.text_to_image.base_text_to_image_tool import (
    BaseTextToImageTool,
)
from tools.prompt_policy import count_tokenizers


class SD15TextToImageTool(BaseTextToImageTool):
    """
    Local Stable Diffusion 1.5 text-to-image generation tool.

    Output structure:

    story_output_dir/
    └── images/
        ├── scene_01/
        │   ├── story_scene_01_timestamp.png
        │   └── story_scene_01_timestamp.png
        ├── scene_02/
        │   └── story_scene_02_timestamp.png
        └── ...
    """

    def __init__(self):
        super().__init__(
            tool_name="sd15_text_to_image",
            output_dir=os.getenv(
                "IMAGE_OUTPUT_DIR",
                "generated_images",
            ),
        )

        self.model_path = os.getenv("SD15_LOCAL_MODEL")

        if not self.model_path:
            raise ValueError(
                "Missing SD15_LOCAL_MODEL in .env"
            )

        self.width = int(
            os.getenv(
                "SD15_WIDTH",
                "512",
            )
        )

        self.height = int(
            os.getenv(
                "SD15_HEIGHT",
                "512",
            )
        )

        self.steps = int(
            os.getenv(
                "SD15_NUM_INFERENCE_STEPS",
                "30",
            )
        )

        self.guidance_scale = float(
            os.getenv(
                "SD15_GUIDANCE_SCALE",
                "7.5",
            )
        )
        self.seed = int(os.getenv("SD15_SEED", "42"))

    def _sanitize_name(
        self,
        text: str,
    ) -> str:
        """
        Convert a string into a Windows-safe folder or file name.
        """

        text = str(
            text or "unknown"
        ).strip()

        text = re.sub(
            r'[\\/:*?"<>|]',
            "_",
            text,
        )

        text = re.sub(
            r"\s+",
            "_",
            text,
        )

        return text[:100]


    def inspect_prompt(self, prompt: str) -> dict:
        """Count tokens with the exact tokenizer used by the loaded pipeline."""
        pipe = LocalSD15Manager.get_pipe(self.model_path)
        tokenizers = [("tokenizer", getattr(pipe, "tokenizer", None))]
        tokenizer_2 = getattr(pipe, "tokenizer_2", None)
        if tokenizer_2 is not None:
            tokenizers.append(("tokenizer_2", tokenizer_2))
        info = count_tokenizers(tokenizers, prompt)
        info.update({
            "tool_name": self.tool_name,
            "model_family": "stable-diffusion-1.5",
        })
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
        """
        Generate one image and save it inside the corresponding
        scene folder.
        """

        # -------------------------------------------------
        # 1. Load model and validate prompt with its tokenizer
        # -------------------------------------------------

        pipe = LocalSD15Manager.get_pipe(
            self.model_path
        )
        prompt_token_info = self.inspect_prompt(prompt)
        if prompt_token_info["exceeds_safe_limit"]:
            raise ValueError(
                "Text-to-image prompt exceeds the configured safe token limit: "
                f"{prompt_token_info['max_count']} > "
                f"{prompt_token_info['safe_max_tokens']}. "
                "The Tool Adapter should compress it before generation."
            )

        # -------------------------------------------------
        # 2. Generate the image
        # -------------------------------------------------

        effective_width = int(width if width is not None else self.width)
        effective_height = int(height if height is not None else self.height)
        effective_seed = int(seed if seed is not None else self.seed)
        generator_device = "cuda" if torch.cuda.is_available() else "cpu"
        generator = torch.Generator(device=generator_device).manual_seed(
            effective_seed
        )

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

        # -------------------------------------------------
        # 3. Read story and scene metadata
        # -------------------------------------------------

        metadata = user_input.metadata or {}

        story_name = self._sanitize_name(
            metadata.get(
                "story_folder",
                metadata.get(
                    "story_id",
                    "story",
                ),
            )
        )

        scene_id = self._sanitize_name(
            metadata.get(
                "scene_id",
                "scene",
            )
        )

        story_output_dir = metadata.get(
            "story_output_dir"
        )

        image_output_dir = metadata.get(
            "image_output_dir"
        )

        # -------------------------------------------------
        # 4. Build scene-specific output folder
        # -------------------------------------------------

        if image_output_dir:
            # run_pipeline_old.py already passes:
            #
            # story_dir / "images"
            #
            # Therefore append the current story and scene folders.
            save_dir = (
                Path(image_output_dir)
                / story_name
                / scene_id
            )

        elif story_output_dir:
            # Fallback when only the story output directory
            # is available.
            save_dir = (
                Path(story_output_dir)
                / "images"
                / story_name
                / scene_id
            )

        else:
            # Final fallback for standalone tool execution.
            save_dir = (
                Path(self.output_dir)
                / story_name
                / scene_id
            )

        save_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        (save_dir / "edits").mkdir(
            parents=True,
            exist_ok=True,
        )

        # -------------------------------------------------
        # 5. Generate a unique filename
        # -------------------------------------------------

        # Microseconds are included so two images generated
        # in the same second cannot overwrite each other.
        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        file_name = (
            f"{story_name}_"
            f"{scene_id}_"
            f"{timestamp}.png"
        )

        save_path = save_dir / file_name

        # -------------------------------------------------
        # 6. Save the generated image
        # -------------------------------------------------

        image.save(save_path)

        print(
            f"[SD15TextToImageTool] "
            f"Image saved to: {save_path}"
        )

        # -------------------------------------------------
        # 7. Return generation metadata
        # -------------------------------------------------

        return {
            "image_path": str(save_path),
            "image_directory": str(save_dir),
            "file_name": file_name,
            "story_name": story_name,
            "scene_id": scene_id,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "tool_name": self.tool_name,
            "width": effective_width,
            "height": effective_height,
            "seed": effective_seed,
            "num_inference_steps": self.steps,
            "guidance_scale": self.guidance_scale,
            "prompt_token_info": prompt_token_info,
        }
