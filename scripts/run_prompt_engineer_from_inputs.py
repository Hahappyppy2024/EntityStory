from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from models.llm_client import LLMClient


ENV_PATH = find_dotenv(".env", usecwd=True)
load_dotenv(ENV_PATH, override=True)


SYSTEM_PROMPT = """You are a Prompt Engineer for story image generation.

Your job is to convert one scene-level input into one concise text-to-image prompt.

Requirements:
- Use only the entities provided in the input.
- Include the scene action, location, composition, visible characters, supporting characters, and objects.
- Preserve entity identity details from the input.
- Do not introduce new characters, objects, events, or background facts.
- Do not include negative prompt.
- Do not decide visual style unless style is explicitly provided.
- Return only the final image-generation prompt.
"""


def save_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text if text is not None else "", encoding="utf-8")


def main() -> None:
    input_root_value = os.getenv("PROMPT_ENGINEER_INPUT_ROOT")
    output_root = Path(os.getenv("OUTPUT_ROOT", "experiment_results"))

    temperature = float(os.getenv("PROMPT_ENGINEER_TEMPERATURE", "0.2"))
    max_stories = int(os.getenv("MAX_STORIES", "999999"))
    max_scenes = int(os.getenv("MAX_SCENES", "999999"))

    if not input_root_value:
        raise ValueError("Missing PROMPT_ENGINEER_INPUT_ROOT in .env")

    input_root = Path(input_root_value).expanduser()

    if not input_root.exists():
        raise FileNotFoundError(f"PROMPT_ENGINEER_INPUT_ROOT not found: {input_root}")

    if not input_root.is_dir():
        raise NotADirectoryError(f"PROMPT_ENGINEER_INPUT_ROOT must be a folder: {input_root}")

    run_name = datetime.now().strftime("%Y%m%d_%H%M%S_prompt_engineer_outputs")
    output_base = output_root / run_name / "prompt_engineer_outputs"
    output_base.mkdir(parents=True, exist_ok=True)

    print("PROMPT_ENGINEER_INPUT_ROOT:", input_root)
    print("OUTPUT ROOT:", output_base)

    llm_client = LLMClient()

    story_dirs = sorted([p for p in input_root.iterdir() if p.is_dir()])
    story_dirs = story_dirs[:max_stories]

    if not story_dirs:
        raise FileNotFoundError(f"No story folders found under: {input_root}")

    for story_dir in story_dirs:
        story_name = story_dir.name
        output_story_dir = output_base / story_name
        output_story_dir.mkdir(parents=True, exist_ok=True)

        print("\n================ STORY ================")
        print(story_name)

        scene_files = sorted(story_dir.glob("*.txt"))[:max_scenes]

        if not scene_files:
            print(f"No scene txt files found in: {story_dir}")
            continue

        for scene_file in scene_files:
            scene_id = scene_file.stem

            print(f"\nRunning Prompt Engineer: {story_name} / {scene_id}")

            user_prompt = scene_file.read_text(encoding="utf-8")

            try:
                output_text = llm_client.chat(
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    temperature=temperature,
                )

                save_text(output_story_dir / f"{scene_id}.txt", output_text)

                print("Saved:", output_story_dir / f"{scene_id}.txt")

            except Exception as exc:
                error_path = output_story_dir / f"{scene_id}_error.txt"
                save_text(error_path, repr(exc))
                print("ERROR:", repr(exc))
                print("Saved error:", error_path)
                raise

    print("\n========== FINISHED ==========")
    print(output_base)


if __name__ == "__main__":
    main()