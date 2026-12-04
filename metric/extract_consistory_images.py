#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path


SCENE_IMAGE_RE = re.compile(r"^S(\d+)\.(png|jpg|jpeg|webp)$", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Copy ConsiStory scene images from per-story folders into one "
            "directory and rename them as {story_id}__{scene_id}.{ext}."
        )
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        required=True,
        help="Directory containing ConsiStory story folders.",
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
        help="Overwrite destination files that already exist.",
    )
    return parser.parse_args()


def scene_sort_key(image_path: Path) -> int:
    match = SCENE_IMAGE_RE.fullmatch(image_path.name)
    if match is None:
        return 10**9
    return int(match.group(1))


def main() -> None:
    args = parse_args()
    input_root = args.input_root.resolve()
    output_dir = args.output_dir.resolve()

    if not input_root.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_root}")

    # Prevent the destination from being mistaken for an input story folder.
    if output_dir == input_root or input_root in output_dir.parents:
        raise ValueError(
            "The output directory must not be the input directory or one of "
            "its subdirectories."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    story_dirs = sorted(path for path in input_root.iterdir() if path.is_dir())
    copied = 0
    skipped = 0
    stories_without_images: list[str] = []

    for story_dir in story_dirs:
        scene_images = sorted(
            (
                path
                for path in story_dir.iterdir()
                if path.is_file() and SCENE_IMAGE_RE.fullmatch(path.name)
            ),
            key=scene_sort_key,
        )

        if not scene_images:
            stories_without_images.append(story_dir.name)
            print(f"[WARNING] No S1/S2/... scene images found: {story_dir.name}")
            continue

        for source_image in scene_images:
            match = SCENE_IMAGE_RE.fullmatch(source_image.name)
            assert match is not None

            scene_id = f"S{int(match.group(1))}"
            extension = source_image.suffix.lower()
            destination = output_dir / (
                f"{story_dir.name}__{scene_id}{extension}"
            )

            if destination.exists() and not args.overwrite:
                skipped += 1
                print(f"[SKIP] Already exists: {destination.name}")
                continue

            shutil.copy2(source_image, destination)
            copied += 1
            print(f"[COPIED] {source_image} -> {destination.name}")

    print("\n========== Extraction summary ==========")
    print(f"Story directories found : {len(story_dirs)}")
    print(f"Images copied           : {copied}")
    print(f"Existing images skipped : {skipped}")
    print(f"Stories without images  : {len(stories_without_images)}")
    print(f"Output directory        : {output_dir}")

    if stories_without_images:
        log_path = output_dir / "stories_without_consistory_images.txt"
        log_path.write_text(
            "\n".join(stories_without_images) + "\n",
            encoding="utf-8",
        )
        print(f"Missing-story log       : {log_path}")


if __name__ == "__main__":
    main()