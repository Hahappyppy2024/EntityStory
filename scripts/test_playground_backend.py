from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import find_dotenv, load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from framework.user_input import UserInput
from tools.tool_pool import ToolPool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate one image through the registered Playground backend."
    )
    parser.add_argument(
        "--prompt",
        default=(
            "A small wooden cabin beside a clear mountain lake at sunrise, "
            "soft golden light, detailed realistic landscape."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="playground_smoke_test",
    )
    return parser.parse_args()


def main() -> None:
    env_path = find_dotenv(".env", usecwd=True)
    if env_path:
        load_dotenv(env_path, override=True)
    os.environ["IMAGE_GENERATOR"] = "playground"
    os.environ["IMAGE_EDITOR"] = "none"
    args = parse_args()

    output_dir = Path(args.output_dir).resolve()
    user_input = UserInput(
        text="",
        generation_constraints={
            "width": int(os.getenv("IMAGE_WIDTH", "1024")),
            "height": int(os.getenv("IMAGE_HEIGHT", "1024")),
            "seed": int(os.getenv("IMAGE_SEED", "42")),
        },
        metadata={
            "story_id": "playground_smoke_test",
            "story_folder": "playground_smoke_test",
            "scene_id": "S1",
            "image_output_dir": str(output_dir),
        },
    )

    pool = ToolPool()
    result = pool.execute_with_inputs(
        pool.default_text_to_image_tool,
        {
            "prompt": args.prompt,
            "negative_prompt": os.getenv("NEGATIVE_PROMPT", "").strip(),
            "user_input": user_input,
            **user_input.generation_constraints,
        },
    )
    print("Generator:", result["tool_name"])
    print("Model:", result["model_family"])
    print("Image:", result["image_path"])


if __name__ == "__main__":
    main()
