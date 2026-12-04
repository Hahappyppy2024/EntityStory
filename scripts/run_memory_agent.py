from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import find_dotenv, load_dotenv

from agents.memory_architect import EntityMemoryArchitect
from datasets.dataset_loader import DatasetLoader
from framework.state import SessionState
from models.llm_client import LLMClient


# ==================================================
# Load ENV
# ==================================================

ENV_PATH = find_dotenv(".env", usecwd=True)
print("================ ENV DEBUG ================")
print("ENV FILE:")
print(ENV_PATH)
print("============================================")
load_dotenv(ENV_PATH, override=True)


# ==================================================
# Utilities
# ==================================================

STYLE_CONFIG = {
    "name": "cinematic_western_realism",
    "positive_prompt": (
        "cinematic Western realism, muted earth-tone palette, "
        "soft twilight lighting, realistic textures, "
        "natural depth of field, single cinematic frame"
    ),
    "negative_prompt": (
        "anime, cartoon, watercolor, 3D render, collage, "
        "multiple panels, text, watermark, malformed anatomy, "
        "extra hands, extra arms, duplicated limbs, extra fingers"
    ),
    "preserve_during_edit": (
        "cinematic Western realism, muted earth-tone palette, "
        "soft twilight lighting, realistic textures"
    ),
}


def save_text(path: Path, text: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(text if text is not None else ""), encoding="utf-8")


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def safe_name(text: Any) -> str:
    return re.sub(r'[\\/:*?"<>|]', "_", str(text))


def error_dict(agent: str, exc: Exception) -> dict:
    return {
        "agent": agent,
        "error_type": type(exc).__name__,
        "error_message": str(exc),
    }


# ==================================================
# Main
# ==================================================


def main() -> None:
    dataset_path = os.getenv("DATASET_PATH")
    max_stories = int(os.getenv("MAX_STORIES", "100"))
    max_scenes = int(os.getenv("MAX_SCENES", "8"))
    output_root = Path(os.getenv("OUTPUT_ROOT", "experiment_results"))

    if not dataset_path:
        raise ValueError("Missing DATASET_PATH in .env")

    run_name = datetime.now().strftime("%Y%m%d_%H%M%S_memory_only")
    run_dir = output_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print("\nOUTPUT:", run_dir)

    loader = DatasetLoader(dataset_path)
    stories = loader.load()[:max_stories]

    llm_client = LLMClient()
    memory_agent = EntityMemoryArchitect("Memory Architect", llm_client)

    all_results = []

    for story in stories:
        story_folder = safe_name(Path(story.file_name).stem)
        story_dir = run_dir / story_folder
        story_dir.mkdir(parents=True, exist_ok=True)

        print("\n================ STORY ================")
        print(story_folder)
        print("========================================")

        memory_dir = story_dir / "01_memory_architect"
        input_dir = story_dir / "input"

        for directory in (memory_dir, input_dir):
            directory.mkdir(parents=True, exist_ok=True)

        save_text(input_dir / "story.txt", story.story_text)
        save_text(story_dir / "original_story.txt", story.story_text)

        state = SessionState(
            story_id=story.story_id,
            story=story.story_text,
            style_config=dict(STYLE_CONFIG),
        )

        # ------------------------------
        # Entity Memory Architect
        # ------------------------------
        try:
            memory = memory_agent.run(state)
            state.entity_memory = memory

            save_text(memory_dir / "system_prompt.txt", memory_agent.last_system_prompt)
            save_text(memory_dir / "user_prompt.txt", memory_agent.last_user_prompt)
            save_text(memory_dir / "raw_output.txt", memory_agent.last_raw_output)
            save_json(memory_dir / "memory_raw_json.json", memory_agent.last_json_output)
            save_json(memory_dir / "entity_memory.json", memory.to_dict())
        except Exception as exc:
            save_text(
                memory_dir / "system_prompt.txt",
                getattr(memory_agent, "last_system_prompt", ""),
            )
            save_text(
                memory_dir / "user_prompt.txt",
                getattr(memory_agent, "last_user_prompt", ""),
            )
            save_text(
                memory_dir / "raw_output.txt",
                getattr(memory_agent, "last_raw_output", ""),
            )
            save_json(
                memory_dir / "memory_raw_json.json",
                getattr(memory_agent, "last_json_output", {}),
            )
            save_json(memory_dir / "error.json", error_dict("Memory Architect", exc))
            raise

        scenes = []
        for scene in memory.scene_structure.items[:max_scenes]:
            scenes.append(
                {
                    "scene_id": scene.scene_id,
                    "title": scene.title,
                    "description": scene.description,
                    "location": scene.location,
                    "time": scene.time,
                    "main_event": scene.main_event,
                    "visual_focus": scene.visual_focus,
                }
            )

        save_json(story_dir / "scene_structure.json", scenes)

        story_result = {
            "story": story_folder,
            "story_id": story.story_id,
            "status": "memory_completed",
            "scenes": scenes,
            "memory_path": str(memory_dir / "entity_memory.json"),
            "scene_structure_path": str(story_dir / "scene_structure.json"),
        }

        all_results.append(story_result)
        save_json(story_dir / "story_result.json", story_result)
        save_json(run_dir / "results.json", all_results)

        print("Memory Architect finished. Scene pipeline skipped.")

    save_json(run_dir / "results.json", all_results)
    print("\n========== MEMORY AGENT FINISHED ==========")
    print(run_dir)


if __name__ == "__main__":
    main()