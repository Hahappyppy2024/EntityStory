#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import re
import shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path


# 示例：
# 3212_short-stories-by-J-Goethe__S1__qwen_edit_20260728_032616_787413_01.png
EDIT_PATTERN = re.compile(
    r"qwen_edit_"
    r"(?P<date>\d{8})_"
    r"(?P<time>\d{6})_"
    r"(?P<microsecond>\d{6})_"
    r"(?P<index>\d+)",
    re.IGNORECASE,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def parse_edit_file(path: Path):
    match = EDIT_PATTERN.search(path.stem)
    if not match:
        return None

    timestamp_text = (
        match.group("date")
        + match.group("time")
        + match.group("microsecond")
    )
    timestamp = datetime.strptime(timestamp_text, "%Y%m%d%H%M%S%f")
    index = int(match.group("index"))

    # 相同 timestamp 被视为同一轮 edit。
    round_key = (
        match.group("date"),
        match.group("time"),
        match.group("microsecond"),
    )
    return round_key, timestamp, index


def find_edit_rounds(edits_dir: Path):
    rounds = defaultdict(list)

    for image in edits_dir.iterdir():
        if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        parsed = parse_edit_file(image)
        if parsed is None:
            continue

        round_key, timestamp, index = parsed
        rounds[round_key].append(
            {
                "path": image,
                "timestamp": timestamp,
                "index": index,
            }
        )

    return sorted(
        rounds.values(),
        key=lambda items: min(item["timestamp"] for item in items),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Find scenes edited exactly twice and extract the image produced "
            "by the first edit round."
        )
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Root directory containing all story folders.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Flat output directory for first-edit images.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output images.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only report matches without copying images.",
    )
    args = parser.parse_args()

    source_root = Path(args.source).resolve()
    output_dir = Path(args.output).resolve()

    if not source_root.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {source_root}")

    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    records = []
    exactly_two_count = 0
    one_round_count = 0
    other_count = 0
    ambiguous_count = 0

    edits_directories = sorted(source_root.glob("*/*/edits"))

    for edits_dir in edits_directories:
        story_id = edits_dir.parent.parent.name
        scene_id = edits_dir.parent.name
        rounds = find_edit_rounds(edits_dir)

        if len(rounds) == 1:
            one_round_count += 1
            continue

        if len(rounds) != 2:
            other_count += 1
            continue

        exactly_two_count += 1
        first_round = rounds[0]

        # 如果第一轮产生多张图片，不擅自决定哪一张代表该轮最终结果。
        if len(first_round) != 1:
            ambiguous_count += 1
            print(
                f"[AMBIGUOUS] {story_id}/{scene_id}: "
                f"first edit round contains {len(first_round)} images"
            )
            continue

        source_image = first_round[0]["path"]
        destination = output_dir / f"{story_id}__{scene_id}{source_image.suffix.lower()}"

        if destination.exists() and not args.overwrite:
            raise FileExistsError(
                f"Output already exists: {destination}\n"
                "Use --overwrite to replace existing files."
            )

        if not args.dry_run:
            shutil.copy2(source_image, destination)

        records.append(
            {
                "story_id": story_id,
                "scene_id": scene_id,
                "edit_rounds": len(rounds),
                "first_edit_source": str(source_image),
                "output_image": str(destination),
            }
        )

        action = "WOULD COPY" if args.dry_run else "COPIED"
        print(f"[{action}] {source_image.name} -> {destination.name}")

    if not args.dry_run:
        report_path = output_dir.parent / f"{output_dir.name}_manifest.csv"
        with report_path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "story_id",
                    "scene_id",
                    "edit_rounds",
                    "first_edit_source",
                    "output_image",
                ],
            )
            writer.writeheader()
            writer.writerows(records)
        print(f"\nManifest: {report_path}")

    print("\nSummary")
    print(f"Scene edit folders found: {len(edits_directories)}")
    print(f"Scenes with one edit round: {one_round_count}")
    print(f"Scenes with exactly two edit rounds: {exactly_two_count}")
    print(f"First-edit images selected: {len(records)}")
    print(f"Ambiguous first rounds skipped: {ambiguous_count}")
    print(f"Scenes with zero or more than two rounds: {other_count}")


if __name__ == "__main__":
    main()

    # cd "D:\pycharm_projects\AAAI_F\metric"
    #
    # python extract_first_edit_from_two.py `
    #   --source "D:\pycharm_projects\AAAI_F\metric\data\edit" `
    #   --output "D:\pycharm_projects\AAAI_F\metric\data\evaluation_images\edit_first_of_two" `
    #   --dry-run

# python extract_first_edit_from_two.py `
#   --source "D:\pycharm_projects\AAAI_F\metric\data\edit" `
#   --output "D:\pycharm_projects\AAAI_F\metric\data\evaluation_images\edit_first_of_two"