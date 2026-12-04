#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path


def scene_sort_key(path: Path):
    """Sort S1, S2, ..., S10 numerically."""
    match = re.fullmatch(r"S(\d+)", path.name, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    return float("inf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract DreamStory output_image_00.png files and rename them "
            "as {story_id}__{scene_id}.png."
        )
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        required=True,
        help="Root directory containing DreamStory story folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for the flattened evaluation images.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite destination images if they already exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_root = args.input_root.resolve()
    output_dir = args.output_dir.resolve()

    if not input_root.is_dir():
        raise FileNotFoundError(
            f"DreamStory input directory does not exist: {input_root}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    skipped_existing = 0
    missing = []
    invalid_scene_dirs = []

    story_dirs = sorted(
        path for path in input_root.iterdir()
        if path.is_dir()
    )

    for story_dir in story_dirs:
        story_id = story_dir.name

        scene_dirs = sorted(
            (
                path for path in story_dir.iterdir()
                if path.is_dir() and re.fullmatch(
                    r"S\d+", path.name, flags=re.IGNORECASE
                )
            ),
            key=scene_sort_key,
        )

        if not scene_dirs:
            print(f"[WARNING] No S1/S2/... directories found: {story_id}")
            continue

        for scene_dir in scene_dirs:
            scene_id = scene_dir.name.upper()

            source_image = (
                scene_dir
                / "dreamstory_output"
                / "output_image_00.png"
            )

            if not source_image.is_file():
                missing.append(source_image)
                print(f"[MISSING] {source_image}")
                continue

            output_name = f"{story_id}__{scene_id}.png"
            destination = output_dir / output_name

            if destination.exists() and not args.overwrite:
                skipped_existing += 1
                print(f"[SKIP] Already exists: {destination.name}")
                continue

            # Copy rather than move, preserving the original DreamStory outputs.
            shutil.copy2(source_image, destination)
            copied += 1

            print(f"[COPIED] {source_image} -> {destination.name}")

    print("\n========== Extraction summary ==========")
    print(f"Story directories found : {len(story_dirs)}")
    print(f"Images copied           : {copied}")
    print(f"Existing images skipped : {skipped_existing}")
    print(f"Missing source images   : {len(missing)}")
    print(f"Output directory        : {output_dir}")

    if missing:
        missing_log = output_dir / "missing_dreamstory_images.txt"
        missing_log.write_text(
            "\n".join(str(path) for path in missing),
            encoding="utf-8",
        )
        print(f"Missing-image log       : {missing_log}")


if __name__ == "__main__":
    main()

    # python.\extract_dreamstory_images.py - -input - root
    # ".\data\dreamstory" - -output - dir
    # ".\evaluation_images\dreamstory"
