from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import find_dotenv, load_dotenv

from agents.prompt_engineer import PromptEngineer
from datasets.dataset_loader import DatasetLoader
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
# Style Config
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


# ==================================================
# Utilities
# ==================================================

def save_text(path: Path, text: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(text if text is not None else ""), encoding="utf-8")


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def safe_name(text: Any) -> str:
    return re.sub(r'[\\/:*?"<>|]', "_", str(text))


def error_dict(agent: str, exc: Exception) -> dict:
    return {
        "agent": agent,
        "error_type": type(exc).__name__,
        "error_message": str(exc),
    }


# ==================================================
# Raw Memory Extractor
# ==================================================

def build_card_map(cards: Any) -> dict[str, str]:
    card_map = {}

    if isinstance(cards, dict):
        for name, value in cards.items():
            if isinstance(value, str):
                card_map[name] = value
            elif isinstance(value, dict):
                card_map[name] = (
                    value.get("description")
                    or value.get("visual_description")
                    or value.get("appearance")
                    or json.dumps(value, ensure_ascii=False)
                )
        return card_map

    if isinstance(cards, list):
        for card in cards:
            if not isinstance(card, dict):
                continue

            name = (
                card.get("name")
                or card.get("entity_name")
                or card.get("id")
            )

            description = (
                card.get("description")
                or card.get("visual_description")
                or card.get("appearance")
                or card.get("identity")
                or json.dumps(card, ensure_ascii=False)
            )

            if name:
                card_map[name] = description

    return card_map


def get_scene_by_id(memory_raw: dict, scene_id: str) -> dict:
    for scene in memory_raw.get("scene_structure", []):
        if scene.get("scene_id") == scene_id:
            return scene

    raise ValueError(f"Scene not found: {scene_id}")


def get_scene_matrix(memory_raw: dict, scene_id: str) -> dict:
    matrix = memory_raw.get("scene_entity_matrix", {})

    if isinstance(matrix, dict):
        return matrix.get(scene_id, {})

    if isinstance(matrix, list):
        for item in matrix:
            if isinstance(item, dict) and item.get("scene_id") == scene_id:
                return item

    return {}


def normalize_name_list(value: Any) -> list[str]:
    if value is None:
        return []

    if isinstance(value, str):
        return [value]

    if isinstance(value, list):
        names = []
        for item in value:
            if isinstance(item, str):
                names.append(item)
            elif isinstance(item, dict):
                name = item.get("name") or item.get("entity_name") or item.get("id")
                if name:
                    names.append(name)
        return names

    return []


def build_prompt_engineer_input(
    memory_raw: dict,
    scene_id: str,
    story_text: str,
    style_config: dict,
) -> dict:
    scene = get_scene_by_id(memory_raw, scene_id)
    matrix = get_scene_matrix(memory_raw, scene_id)

    main_map = build_card_map(memory_raw.get("main_character_cards", []))
    supporting_map = build_card_map(memory_raw.get("supporting_character_cards", []))
    object_map = build_card_map(memory_raw.get("object_cards", []))

    main_names = normalize_name_list(
        matrix.get("main_characters")
        or matrix.get("main_character")
        or matrix.get("main_entities")
    )

    supporting_names = normalize_name_list(
        matrix.get("supporting_characters")
        or matrix.get("supporting_character")
        or matrix.get("supporting_entities")
    )

    object_names = normalize_name_list(
        matrix.get("objects")
        or matrix.get("object")
        or matrix.get("recurring_objects")
    )

    return {
        "task": "generate_scene_prompt",
        "story_context": story_text,
        "scene": {
            "scene_id": scene.get("scene_id", scene_id),
            "title": scene.get("title", ""),
            "description": scene.get("description", ""),
            "location": scene.get("location", ""),
            "time": scene.get("time", ""),
            "main_event": scene.get("main_event", ""),
            "visual_focus": scene.get("visual_focus", ""),
        },
        "entities": {
            "main_characters": [
                {
                    "name": name,
                    "description": main_map.get(name, ""),
                }
                for name in main_names
            ],
            "supporting_characters": [
                {
                    "name": name,
                    "description": supporting_map.get(name, ""),
                }
                for name in supporting_names
            ],
            "objects": [
                {
                    "name": name,
                    "description": object_map.get(name, ""),
                }
                for name in object_names
            ],
        },
        "scene_entity_constraints": {
            "entity_actions": matrix.get("entity_actions", {}),
            "spatial_layout": matrix.get("spatial_layout", ""),
            "must_keep_consistent": matrix.get("must_keep_consistent", []),
        },
        "style_config": style_config,
        "output_requirement": {
            "format": "json",
            "fields": [
                "scene_id",
                "generation_prompt",
                "negative_prompt",
                "entities_to_preserve",
            ],
        },
    }


def normalize_prompt_output(output: Any) -> dict:
    if isinstance(output, dict):
        return output

    if hasattr(output, "to_dict"):
        return output.to_dict()

    if isinstance(output, str):
        try:
            return json.loads(output)
        except Exception:
            return {"raw_text": output}

    return {"raw_output": str(output)}


# ==================================================
# Main
# ==================================================

def main() -> None:
    dataset_path = os.getenv("DATASET_PATH")
    raw_memory_root = Path(os.getenv("RAW_MEMORY_ROOT", "experiment_results"))
    max_stories = int(os.getenv("MAX_STORIES", "100"))
    max_scenes = int(os.getenv("MAX_SCENES", "8"))
    output_root = Path(os.getenv("OUTPUT_ROOT", "experiment_results"))

    if not dataset_path:
        raise ValueError("Missing DATASET_PATH in .env")

    run_name = datetime.now().strftime("%Y%m%d_%H%M%S_raw_memory_to_prompt")
    run_dir = output_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    print("\nOUTPUT:", run_dir)

    loader = DatasetLoader(dataset_path)
    stories = loader.load()[:max_stories]

    llm_client = LLMClient()
    prompt_agent = PromptEngineer("Prompt Engineer", llm_client)

    all_results = []

    for story in stories:
        story_folder = safe_name(Path(story.file_name).stem)

        story_dir = run_dir / story_folder
        story_dir.mkdir(parents=True, exist_ok=True)

        input_dir = story_dir / "input"
        prompt_dir = story_dir / "02_prompt_engineer"

        input_dir.mkdir(parents=True, exist_ok=True)
        prompt_dir.mkdir(parents=True, exist_ok=True)

        print("\n================ STORY ================")
        print(story_folder)
        print("========================================")

        save_text(input_dir / "story.txt", story.story_text)

        raw_memory_path = (
            raw_memory_root
            / story_folder
            / "01_memory_architect"
            / "memory_raw_json.json"
        )

        if not raw_memory_path.exists():
            raise FileNotFoundError(f"Raw memory not found: {raw_memory_path}")

        raw_memory = load_json(raw_memory_path)

        save_json(story_dir / "memory_raw_json_used.json", raw_memory)

        scenes = raw_memory.get("scene_structure", [])[:max_scenes]
        save_json(story_dir / "scene_structure.json", scenes)

        scene_prompt_results = []

        for scene in scenes:
            scene_id = scene.get("scene_id")

            if not scene_id:
                raise ValueError(f"Scene missing scene_id: {scene}")

            print(f"\n----- Prompt Engineer: {scene_id} -----")

            try:
                prompt_input = build_prompt_engineer_input(
                    memory_raw=raw_memory,
                    scene_id=scene_id,
                    story_text=story.story_text,
                    style_config=STYLE_CONFIG,
                )

                save_json(prompt_dir / f"{scene_id}_prompt_input.json", prompt_input)

                prompt_output = prompt_agent.run(prompt_input)
                prompt_output_json = normalize_prompt_output(prompt_output)

                save_text(
                    prompt_dir / f"{scene_id}_system_prompt.txt",
                    getattr(prompt_agent, "last_system_prompt", ""),
                )
                save_text(
                    prompt_dir / f"{scene_id}_user_prompt.txt",
                    getattr(prompt_agent, "last_user_prompt", ""),
                )
                save_text(
                    prompt_dir / f"{scene_id}_raw_output.txt",
                    getattr(prompt_agent, "last_raw_output", ""),
                )
                save_json(
                    prompt_dir / f"{scene_id}_prompt_output.json",
                    prompt_output_json,
                )

                scene_prompt_results.append(
                    {
                        "scene_id": scene_id,
                        "status": "prompt_completed",
                        "prompt_input_path": str(
                            prompt_dir / f"{scene_id}_prompt_input.json"
                        ),
                        "prompt_output_path": str(
                            prompt_dir / f"{scene_id}_prompt_output.json"
                        ),
                    }
                )

            except Exception as exc:
                save_json(
                    prompt_dir / f"{scene_id}_error.json",
                    error_dict("Prompt Engineer", exc),
                )

                scene_prompt_results.append(
                    {
                        "scene_id": scene_id,
                        "status": "prompt_failed",
                        "error": error_dict("Prompt Engineer", exc),
                    }
                )

                raise

        save_json(story_dir / "scene_prompt_results.json", scene_prompt_results)

        story_result = {
            "story": story_folder,
            "story_id": story.story_id,
            "status": "raw_memory_to_prompt_completed",
            "raw_memory_path": str(raw_memory_path),
            "scene_structure_path": str(story_dir / "scene_structure.json"),
            "scene_prompt_results_path": str(story_dir / "scene_prompt_results.json"),
        }

        all_results.append(story_result)

        save_json(story_dir / "story_result.json", story_result)
        save_json(run_dir / "results.json", all_results)

        print("\nRaw memory loaded.")
        print("Prompt Engineer finished.")
        print("Memory Architect skipped.")

    save_json(run_dir / "results.json", all_results)

    print("\n========== RAW MEMORY TO PROMPT FINISHED ==========")
    print(run_dir)


if __name__ == "__main__":
    main()