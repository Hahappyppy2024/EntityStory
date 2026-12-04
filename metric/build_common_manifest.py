#!/usr/bin/env python3
r"""
Build a preview manifest containing only scenes for which every method has
an existing image.

Example:
    python build_common_manifest.py ^
      --input evaluation/manifest.json ^
      --output evaluation/manifest_common_preview.json

PowerShell example:
    python .\build_common_manifest.py `
      --input ".\evaluation\manifest.json" `
      --output ".\evaluation\manifest_common_preview.json"
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Keep only scenes whose image paths are present and valid for "
            "every method listed in the manifest."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("evaluation/manifest.json"),
        help="Path to the original manifest JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/manifest_common_preview.json"),
        help="Path to the filtered manifest JSON.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest does not exist: {path.resolve()}")

    with path.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("Manifest root must be a JSON object.")

    if not isinstance(data.get("methods"), list) or not data["methods"]:
        raise ValueError("Manifest must contain a non-empty 'methods' list.")

    if not isinstance(data.get("stories"), list):
        raise ValueError("Manifest must contain a 'stories' list.")

    return data


def resolve_image_path(image_path: str, manifest_dir: Path) -> Path:
    path = Path(image_path).expanduser()
    if not path.is_absolute():
        path = manifest_dir / path
    return path


def scene_label(story: dict[str, Any], scene: dict[str, Any]) -> str:
    story_id = story.get("story_id", story.get("id", "UNKNOWN_STORY"))
    scene_id = scene.get("scene_id", scene.get("id", "UNKNOWN_SCENE"))
    return f"{story_id} / {scene_id}"


def build_common_manifest(
    data: dict[str, Any],
    manifest_dir: Path,
) -> tuple[dict[str, Any], Counter[str], list[tuple[str, list[str]]]]:
    methods = [str(method) for method in data["methods"]]
    filtered_stories: list[dict[str, Any]] = []
    missing_by_method: Counter[str] = Counter()
    removed_scenes: list[tuple[str, list[str]]] = []

    for story in data["stories"]:
        if not isinstance(story, dict):
            raise ValueError("Every item in 'stories' must be a JSON object.")

        scenes = story.get("scenes")
        if not isinstance(scenes, list):
            raise ValueError(
                f"Story {story.get('story_id', story.get('id', 'UNKNOWN'))!r} "
                "does not contain a valid 'scenes' list."
            )

        complete_scenes: list[dict[str, Any]] = []

        for scene in scenes:
            if not isinstance(scene, dict):
                raise ValueError("Every scene must be a JSON object.")

            images = scene.get("images")
            if not isinstance(images, dict):
                images = {}

            invalid_methods: list[str] = []

            for method in methods:
                image_path = images.get(method)

                if not isinstance(image_path, str) or not image_path.strip():
                    invalid_methods.append(method)
                    missing_by_method[method] += 1
                    continue

                resolved_path = resolve_image_path(
                    image_path.strip(),
                    manifest_dir,
                )
                if not resolved_path.is_file():
                    invalid_methods.append(method)
                    missing_by_method[method] += 1

            if invalid_methods:
                removed_scenes.append(
                    (scene_label(story, scene), invalid_methods)
                )
            else:
                complete_scenes.append(deepcopy(scene))

        if complete_scenes:
            filtered_story = deepcopy(story)
            filtered_story["scenes"] = complete_scenes
            filtered_stories.append(filtered_story)

    filtered_data = deepcopy(data)
    filtered_data["stories"] = filtered_stories

    return filtered_data, missing_by_method, removed_scenes


def count_scenes(stories: list[dict[str, Any]]) -> int:
    return sum(len(story.get("scenes", [])) for story in stories)


def main() -> None:
    args = parse_args()
    input_path = args.input.resolve()
    output_path = args.output.resolve()

    if input_path == output_path:
        raise ValueError(
            "--output must be different from --input so the original "
            "manifest is not overwritten."
        )

    data = load_json(input_path)
    original_scene_count = count_scenes(data["stories"])

    filtered_data, missing_by_method, removed_scenes = build_common_manifest(
        data=data,
        manifest_dir=input_path.parent,
    )

    common_scene_count = count_scenes(filtered_data["stories"])

    if common_scene_count == 0:
        raise RuntimeError(
            "No common scenes were found. The output manifest was not written."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(filtered_data, file, ensure_ascii=False, indent=2)
        file.write("\n")

    print(f"Input manifest:  {input_path}")
    print(f"Output manifest: {output_path}")
    print(f"Methods:         {', '.join(map(str, data['methods']))}")
    print(f"Original scenes: {original_scene_count}")
    print(f"Common scenes:   {common_scene_count}")
    print(f"Removed scenes:  {len(removed_scenes)}")
    print()
    print("Invalid or missing image paths by method:")
    for method in data["methods"]:
        print(f"  {method}: {missing_by_method[str(method)]}")
    print()
    print(
        "The output contains only scenes for which every listed method has "
        "an existing image."
    )


if __name__ == "__main__":
    main()