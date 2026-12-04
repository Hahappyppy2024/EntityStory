#!/usr/bin/env python3
"""Build a one-method metric manifest for an ablation image directory."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
from typing import Any


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Find or load an existing EntityStory metric manifest, reuse its "
            "captions/entities, and map it to one ablation image directory."
        )
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help=(
            "Flat image directory. Filenames must be story_id__scene_id.png "
            "(or jpg/jpeg/webp)."
        ),
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Destination ablation_manifest.json.",
    )
    parser.add_argument(
        "--method",
        default="ablation_second_earliest",
        help="Method name written to the manifest.",
    )
    parser.add_argument(
        "--scene-policy",
        choices=("exact", "dataset-intersection"),
        default="exact",
        help=(
            "exact requires an image for every scene in the source annotations; "
            "dataset-intersection keeps only annotated scenes that have an image. "
            "Images without a matching annotation always cause an error."
        ),
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--base-manifest",
        help="Existing valid metric JSON manifest containing captions/entities.",
    )
    source.add_argument(
        "--search-root",
        help=(
            "Search this directory recursively for a unique compatible base "
            "manifest. The output manifest is automatically excluded."
        ),
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def is_metric_manifest(raw: dict[str, Any]) -> bool:
    if raw.get("schema_version") != 1:
        return False
    stories = raw.get("stories")
    if not isinstance(stories, list) or not stories:
        return False
    scene_count = 0
    for story in stories:
        if not isinstance(story, dict) or not str(story.get("story_id", "")).strip():
            return False
        scenes = story.get("scenes")
        if not isinstance(scenes, list):
            return False
        for scene in scenes:
            scene_count += 1
            if not isinstance(scene, dict):
                return False
            if not str(scene.get("scene_id", "")).strip():
                return False
            if not str(scene.get("caption", "")).strip():
                return False
            entities = scene.get("entities")
            if not isinstance(entities, list) or not entities:
                return False
            for entity in entities:
                if (
                    not isinstance(entity, dict)
                    or not str(entity.get("entity_id", "")).strip()
                    or str(entity.get("role", "")).strip().lower()
                    not in {"main", "support", "object"}
                    or not str(entity.get("query", "")).strip()
                ):
                    return False
    return scene_count > 0


def resolve_base_manifest(args: argparse.Namespace, output: Path) -> Path:
    if args.base_manifest:
        path = Path(args.base_manifest).resolve()
        raw = load_json(path)
        if raw is None or not is_metric_manifest(raw):
            raise ValueError(f"Not a compatible metric manifest: {path}")
        return path

    search_root = Path(args.search_root).resolve()
    if not search_root.is_dir():
        raise NotADirectoryError(search_root)

    candidates: list[Path] = []
    for path in search_root.rglob("*.json"):
        resolved = path.resolve()
        if resolved == output:
            continue
        raw = load_json(resolved)
        if raw is not None and is_metric_manifest(raw):
            candidates.append(resolved)

    if not candidates:
        raise FileNotFoundError(
            "No compatible base metric manifest was found under "
            f"{search_root}. A valid source must contain schema_version=1, "
            "stories, scene captions, and entity annotations."
        )
    if len(candidates) > 1:
        listing = "\n".join(f"  - {path}" for path in candidates)
        raise ValueError(
            "Multiple compatible manifests were found. Re-run with "
            f"--base-manifest and choose one:\n{listing}"
        )
    return candidates[0]


def index_images(dataset: Path) -> dict[str, Path]:
    if not dataset.is_dir():
        raise NotADirectoryError(dataset)
    images: dict[str, Path] = {}
    for path in dataset.iterdir():
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if path.stem in images:
            raise ValueError(
                f"Duplicate image stem {path.stem!r}: "
                f"{images[path.stem].name!r} and {path.name!r}"
            )
        images[path.stem] = path.resolve()
    if not images:
        raise ValueError(f"No supported images found in {dataset}")
    return images


def main() -> None:
    args = parse_args()
    dataset = Path(args.dataset).resolve()
    output = Path(args.output).resolve()
    method = str(args.method).strip()
    if not method:
        raise ValueError("--method cannot be empty")

    base_manifest = resolve_base_manifest(args, output)
    raw = load_json(base_manifest)
    assert raw is not None
    manifest = copy.deepcopy(raw)
    manifest["methods"] = [method]

    images = index_images(dataset)
    used_stems: set[str] = set()
    missing: list[str] = []
    scene_count = 0

    retained_stories: list[dict[str, Any]] = []
    for story in manifest["stories"]:
        story_id = str(story["story_id"]).strip()
        retained_scenes: list[dict[str, Any]] = []
        for scene in story["scenes"]:
            scene_id = str(scene["scene_id"]).strip()
            stem = f"{story_id}__{scene_id}"
            image = images.get(stem)
            if image is None:
                missing.append(stem)
                continue
            scene["images"] = {
                method: os.path.relpath(image, start=output.parent)
            }
            retained_scenes.append(scene)
            used_stems.add(stem)
            scene_count += 1
        if retained_scenes:
            story["scenes"] = retained_scenes
            retained_stories.append(story)

    if missing and args.scene_policy == "exact":
        preview = "\n".join(f"  - {stem}" for stem in missing[:20])
        suffix = (
            f"\n  ... and {len(missing) - 20} more"
            if len(missing) > 20
            else ""
        )
        raise FileNotFoundError(
            f"{len(missing)} manifest scene(s) have no matching image:\n"
            f"{preview}{suffix}"
        )

    extra = sorted(set(images) - used_stems)
    if extra:
        preview = "\n".join(f"  - {stem}" for stem in extra[:20])
        suffix = f"\n  ... and {len(extra) - 20} more" if len(extra) > 20 else ""
        raise ValueError(
            f"{len(extra)} image(s) do not match any manifest scene:\n"
            f"{preview}{suffix}"
        )

    manifest["stories"] = retained_stories
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Base manifest: {base_manifest}")
    print(f"Dataset: {dataset}")
    print(f"Wrote: {output}")
    print(f"Method: {method}")
    print(f"Scenes mapped: {scene_count}")
    if missing:
        print(
            "Annotated scenes excluded because the dataset has no image: "
            f"{len(missing)}"
        )


if __name__ == "__main__":
    main()

# cd "D:\pycharm_projects\AAAI_F\metric"
#
# python build_single_ablation_manifest.py `
#   --dataset "D:\pycharm_projects\AAAI_F\metric\data\evaluation_images\ablation_second_earliest" `
#   --base-manifest "D:\pycharm_projects\AAAI_F\metric\evaluation\manifest.json" `
#   --output "D:\pycharm_projects\AAAI_F\metric\data\ablation_manifest.json" `
#   --method "ablation_second_earliest" `
#   --scene-policy dataset-intersection


# python evaluate_metrics.py `
#   --manifest "D:\pycharm_projects\AAAI_F\metric\data\ablation_manifest.json" `
#   --output "D:\pycharm_projects\AAAI_F\metric\results\ablation_second_validation" `
#   --validate-only


# python evaluate_metrics.py `
#   --manifest "D:\pycharm_projects\AAAI_F\metric\data\ablation_manifest.json" `
#   --output "D:\pycharm_projects\AAAI_F\metric\results\ablation_second_metrics" `
#   --device cuda `
#   --aes-checkpoint "D:\pycharm_projects\AAAI_F\metric\weights\sac+logos+ava1-l14-linearMSE.pth"