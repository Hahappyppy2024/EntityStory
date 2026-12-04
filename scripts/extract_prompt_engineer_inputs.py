from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import find_dotenv, load_dotenv


ENV_PATH = find_dotenv(".env", usecwd=True)
load_dotenv(ENV_PATH, override=True)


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
}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def safe_name(text: Any) -> str:
    return re.sub(r'[\\/:*?"<>|]', "_", str(text))


def read_story_text(story_root: Path) -> str:
    candidates = [
        story_root / "original_story.txt",
        story_root / "input" / "story.txt",
    ]

    for path in candidates:
        if path.exists():
            return path.read_text(encoding="utf-8")

    return ""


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

            name = card.get("name") or card.get("entity_name") or card.get("id")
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


def format_entities(names: list[str], card_map: dict[str, str]) -> str:
    if not names:
        return "None"

    lines = []
    for name in names:
        description = card_map.get(name, "")
        if description:
            lines.append(f"- {name}: {description}")
        else:
            lines.append(f"- {name}")

    return "\n".join(lines)


def build_prompt_engineer_input_txt(
    story_name: str,
    story_text: str,
    memory_raw: dict,
    scene: dict,
) -> str:
    scene_id = scene.get("scene_id", "")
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

    entity_actions = matrix.get("entity_actions", {})
    spatial_layout = matrix.get("spatial_layout", "")
    must_keep_consistent = matrix.get("must_keep_consistent", [])

    return f"""Task:
Generate one image-generation prompt for the following story scene.

Story Name:
{story_name}

Scene ID:
{scene_id}

Scene Title:
{scene.get("title", "")}

Scene Description:
{scene.get("description", "")}

Location:
{scene.get("location", "")}

Time:
{scene.get("time", "")}

Main Event:
{scene.get("main_event", "")}

Visual Focus:
{scene.get("visual_focus", "")}

Main Characters:
{format_entities(main_names, main_map)}

Supporting Characters:
{format_entities(supporting_names, supporting_map)}

Objects:
{format_entities(object_names, object_map)}

Entity Actions:
{json.dumps(entity_actions, ensure_ascii=False, indent=2)}

Spatial Layout:
{spatial_layout}

Must Keep Consistent:
{json.dumps(must_keep_consistent, ensure_ascii=False, indent=2)}

Style:
{STYLE_CONFIG["positive_prompt"]}

Negative Prompt:
{STYLE_CONFIG["negative_prompt"]}

Output Requirement:
Return a concise image-generation prompt for this scene.
The prompt must include the scene, characters, supporting characters, objects, actions, location, composition, and visual style.
Do not introduce entities that are not listed above.


"""
# Original Story Context:
# {story_text}

def main() -> None:
    raw_memory_root = Path(os.getenv("RAW_MEMORY_ROOT", "")).expanduser()
    output_root = Path(os.getenv("OUTPUT_ROOT", "experiment_results"))
    max_scenes = int(os.getenv("MAX_SCENES", "8"))

    if not raw_memory_root:
        raise ValueError("Missing RAW_MEMORY_ROOT in .env")

    if not raw_memory_root.exists():
        raise FileNotFoundError(f"RAW_MEMORY_ROOT not found: {raw_memory_root}")

    run_name = datetime.now().strftime("%Y%m%d_%H%M%S_prompt_engineer_inputs")
    run_dir = output_root / run_name
    prompt_input_root = run_dir / "prompt_engineer_inputs"
    prompt_input_root.mkdir(parents=True, exist_ok=True)

    raw_memory_paths = sorted(raw_memory_root.rglob("memory_raw_json.json"))

    if not raw_memory_paths:
        raise FileNotFoundError(
            f"No memory_raw_json.json found under: {raw_memory_root}"
        )

    print("RAW_MEMORY_ROOT:", raw_memory_root)
    print("OUTPUT:", prompt_input_root)
    print("FOUND RAW MEMORY FILES:", len(raw_memory_paths))

    for raw_memory_path in raw_memory_paths:
        story_root = raw_memory_path.parents[1]
        story_name = story_root.name

        print("\n================ STORY ================")
        print(story_name)
        print("RAW MEMORY:", raw_memory_path)
        print("========================================")

        memory_raw = load_json(raw_memory_path)
        story_text = read_story_text(story_root)

        story_output_dir = prompt_input_root / story_name
        story_output_dir.mkdir(parents=True, exist_ok=True)

        scenes = memory_raw.get("scene_structure", [])[:max_scenes]

        for scene in scenes:
            scene_id = scene.get("scene_id", "")

            if not scene_id:
                raise ValueError(f"Scene missing scene_id in story: {story_name}")

            scene_file = story_output_dir / f"{safe_name(scene_id)}.txt"

            prompt_input_txt = build_prompt_engineer_input_txt(
                story_name=story_name,
                story_text=story_text,
                memory_raw=memory_raw,
                scene=scene,
            )

            save_text(scene_file, prompt_input_txt)

            print("Saved:", scene_file)

    print("\n========== FINISHED ==========")
    print(prompt_input_root)


if __name__ == "__main__":
    main()