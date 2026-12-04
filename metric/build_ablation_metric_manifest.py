#!/usr/bin/env python3
"""Build a two-method ablation manifest from an existing evaluation manifest."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path


METHOD_DIRS = {
    "ablation_earliest": "ablation_earliest",
    "ablation_second_earliest": "ablation_second_earliest",
}
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Reuse captions/entities from a baseline manifest and map every scene "
            "to the earliest and second-earliest ablation image."
        )
    )
    parser.add_argument(
        "--base-manifest",
        required=True,
        help="Existing metric manifest containing the fixed captions and entities.",
    )
    parser.add_argument(
        "--evaluation-images",
        required=True,
        help=(
            "Directory containing ablation_earliest and "
            "ablation_second_earliest."
        ),
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output JSON manifest path.",
    )
    return parser.parse_args()


def locate_image(method_dir: Path, stem: str) -> Path:
    matches = [
        method_dir / f"{stem}{extension}"
        for extension in IMAGE_EXTENSIONS
        if (method_dir / f"{stem}{extension}").is_file()
    ]
    if len(matches) != 1:
        raise ValueError(
            f"{method_dir}: expected exactly one image for {stem!r}, "
            f"found {len(matches)}"
        )
    return matches[0].resolve()


def main() -> None:
    args = parse_args()
    base_manifest = Path(args.base_manifest).resolve()
    evaluation_images = Path(args.evaluation_images).resolve()
    output = Path(args.output).resolve()

    raw = json.loads(base_manifest.read_text(encoding="utf-8"))
    if raw.get("schema_version") != 1:
        raise ValueError("The base manifest must use schema_version 1")
    if not isinstance(raw.get("stories"), list) or not raw["stories"]:
        raise ValueError("The base manifest contains no stories")

    manifest = copy.deepcopy(raw)
    manifest["methods"] = list(METHOD_DIRS)
    scene_count = 0

    for story in manifest["stories"]:
        story_id = str(story.get("story_id", "")).strip()
        if not story_id:
            raise ValueError("Every story requires a non-empty story_id")
        for scene in story.get("scenes", []):
            scene_id = str(scene.get("scene_id", "")).strip()
            if not scene_id:
                raise ValueError(f"{story_id}: every scene requires a scene_id")
            stem = f"{story_id}__{scene_id}"
            images: dict[str, str] = {}
            for method, directory_name in METHOD_DIRS.items():
                image = locate_image(evaluation_images / directory_name, stem)
                images[method] = os.path.relpath(image, output.parent)
            scene["images"] = images
            scene_count += 1

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Wrote: {output}")
    print(f"Methods: {', '.join(manifest['methods'])}")
    print(f"Scenes mapped for each method: {scene_count}")


if __name__ == "__main__":
    main()


    # python extract_ablation_datasets.py `
    #   --source "D:\pycharm_projects\AAAI_F\metric\data\ablation" `
    #   --output-root "D:\pycharm_projects\AAAI_F\metric\data\evaluation_images" `
    #   --missing-second use-earliest `
    #   --overwrite