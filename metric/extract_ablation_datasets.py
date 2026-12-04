#!/usr/bin/env python3
"""Extract metric-ready initial and first-refinement image datasets.

Expected input layout:

    ablation/
      <story_id>/
        S1/
          <story_id>_S1_playground_20260728_083129_317879.png
          <story_id>_S1_playground_20260728_083242_445468.png
          edits/

The timestamp is read from the filename, not from filesystem modification time.
The output is flattened and renamed for the existing metric code:

    evaluation_images/
      ablation_earliest/
        <story_id>__S1.png
      ablation_second_earliest/
        <story_id>__S1.png

If refinement was not triggered and only one image exists, the second dataset
can explicitly reuse the initial image via ``--missing-second use-earliest``.
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
SCENE_RE = re.compile(r"^S(\d+)$", re.IGNORECASE)
TIMESTAMP_RE = re.compile(
    r"(?<!\d)(?P<date>\d{8})_(?P<time>\d{6})"
    r"(?:_(?P<fraction>\d{1,6}))?(?!\d)"
)


@dataclass(frozen=True)
class Candidate:
    path: Path
    timestamp: datetime


@dataclass(frozen=True)
class SceneSelection:
    story: str
    scene: str
    candidates: tuple[Candidate, ...]

    @property
    def earliest(self) -> Candidate:
        return self.candidates[0]

    @property
    def second(self) -> Candidate:
        return self.candidates[1] if len(self.candidates) >= 2 else self.candidates[0]

    @property
    def second_is_fallback(self) -> bool:
        return len(self.candidates) == 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create two ablation datasets by selecting the earliest and "
            "second-earliest timestamped image in every story/scene folder."
        )
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Input ablation directory containing <story>/<S#>/ folders.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help=(
            "The evaluation_images directory in which the two method folders "
            "will be created. "
            "Default: the parent of --source."
        ),
    )
    parser.add_argument(
        "--earliest-name",
        default="ablation_earliest",
        help="Directory name for the earliest-image dataset.",
    )
    parser.add_argument(
        "--second-name",
        default="ablation_second_earliest",
        help="Directory name for the second-earliest-image dataset.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Replace existing output dataset directories. Without this flag, "
            "the script refuses to mix new files with old outputs."
        ),
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help=(
            "Skip invalid scenes instead of stopping. By default, every scene "
            "must contain at least two timestamped images with distinct times."
        ),
    )
    parser.add_argument(
        "--missing-second",
        choices=("error", "use-earliest"),
        default="error",
        help=(
            "How to handle a scene containing exactly one timestamped image. "
            "'error' stops (default); 'use-earliest' copies the initial image "
            "into the second dataset, representing an unchanged checkpoint "
            "when no refinement was triggered."
        ),
    )
    return parser.parse_args()


def parse_timestamp(path: Path) -> datetime | None:
    match = TIMESTAMP_RE.search(path.stem)
    if match is None:
        return None
    try:
        fraction = (match.group("fraction") or "").ljust(6, "0")
        return datetime.strptime(
            f"{match.group('date')}_{match.group('time')}_{fraction}",
            "%Y%m%d_%H%M%S_%f",
        )
    except ValueError:
        return None


def scene_sort_key(path: Path) -> tuple[int, str]:
    match = SCENE_RE.fullmatch(path.name)
    return (int(match.group(1)), path.name) if match else (sys.maxsize, path.name)


def scan_source(
    source: Path,
    missing_second: str,
) -> tuple[list[SceneSelection], list[str], list[str]]:
    selections: list[SceneSelection] = []
    errors: list[str] = []
    warnings: list[str] = []

    story_dirs = sorted(
        (path for path in source.iterdir() if path.is_dir()),
        key=lambda path: path.name.lower(),
    )
    if not story_dirs:
        errors.append(f"No story directories found under: {source}")
        return selections, errors, warnings

    for story_dir in story_dirs:
        scene_dirs = sorted(
            (
                path
                for path in story_dir.iterdir()
                if path.is_dir() and SCENE_RE.fullmatch(path.name)
            ),
            key=scene_sort_key,
        )
        if not scene_dirs:
            warnings.append(f"No S# scene directories found in: {story_dir}")
            continue

        for scene_dir in scene_dirs:
            candidates: list[Candidate] = []
            ignored_images: list[str] = []

            # Deliberately inspect direct children only; nested edits/ is ignored.
            for path in sorted(scene_dir.iterdir(), key=lambda item: item.name):
                if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                timestamp = parse_timestamp(path)
                if timestamp is None:
                    ignored_images.append(path.name)
                    continue
                candidates.append(Candidate(path=path, timestamp=timestamp))

            candidates.sort(key=lambda item: (item.timestamp, item.path.name))
            scene_label = f"{story_dir.name}/{scene_dir.name}"

            if ignored_images:
                warnings.append(
                    f"{scene_label}: ignored image(s) without a valid "
                    f"YYYYMMDD_HHMMSS timestamp: {', '.join(ignored_images)}"
                )

            if not candidates:
                errors.append(
                    f"{scene_label}: found no timestamped images."
                )
                continue

            if len(candidates) == 1:
                if missing_second == "use-earliest":
                    warnings.append(
                        f"{scene_label}: found 1 timestamped image; reusing it "
                        "for the second checkpoint."
                    )
                else:
                    errors.append(
                        f"{scene_label}: found 1 timestamped image; at least 2 "
                        "are required. Use '--missing-second use-earliest' only "
                        "if this means refinement was not triggered."
                    )
                    continue

            if (
                len(candidates) >= 2
                and candidates[0].timestamp == candidates[1].timestamp
            ):
                errors.append(
                    f"{scene_label}: the two earliest images share timestamp "
                    f"{candidates[0].timestamp:%Y%m%d_%H%M%S_%f}; chronological "
                    "rank is ambiguous."
                )
                continue

            selections.append(
                SceneSelection(
                    story=story_dir.name,
                    scene=scene_dir.name,
                    candidates=tuple(candidates),
                )
            )

    if not selections:
        errors.append("No valid scenes were found.")
    return selections, errors, warnings


def prepare_output(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output already exists: {path}\n"
                "Use --overwrite only after confirming that it is safe to replace."
            )
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    path.mkdir(parents=True)


def copy_selection(
    selection: SceneSelection,
    candidate: Candidate,
    dataset_root: Path,
) -> Path:
    # The existing metric code identifies a scene from this exact flat name.
    # Keep the source encoding/extension; generated inputs are normally PNG.
    destination = (
        dataset_root
        / f"{selection.story}__{selection.scene}{candidate.path.suffix.lower()}"
    )
    shutil.copy2(candidate.path, destination)
    return destination


def write_manifest(
    path: Path,
    rows: list[dict[str, str]],
) -> None:
    fieldnames = [
        "story",
        "scene",
        "rank",
        "timestamp",
        "source_file",
        "output_file",
        "candidate_count",
        "selection_mode",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    source = args.source.expanduser().resolve()
    if not source.is_dir():
        print(f"ERROR: source directory does not exist: {source}", file=sys.stderr)
        return 2

    output_root = (
        args.output_root.expanduser().resolve()
        if args.output_root is not None
        else source.parent
    )
    earliest_root = output_root / args.earliest_name
    second_root = output_root / args.second_name

    if earliest_root == second_root:
        print("ERROR: the two output dataset names must differ.", file=sys.stderr)
        return 2
    if source == earliest_root or source == second_root:
        print("ERROR: an output directory cannot equal --source.", file=sys.stderr)
        return 2

    selections, errors, warnings = scan_source(source, args.missing_second)

    for warning in warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        if not args.allow_incomplete:
            print(
                "\nNo files were copied. Fix the reported scenes or rerun with "
                "--allow-incomplete to skip them.",
                file=sys.stderr,
            )
            return 1
        print(
            f"\nSkipping {len(errors)} invalid issue(s) because "
            "--allow-incomplete was specified.",
            file=sys.stderr,
        )

    try:
        prepare_output(earliest_root, args.overwrite)
        prepare_output(second_root, args.overwrite)
    except (FileExistsError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    manifest_rows: list[dict[str, str]] = []
    for selection in selections:
        for rank, candidate, dataset_root in (
            ("earliest", selection.earliest, earliest_root),
            ("second_earliest", selection.second, second_root),
        ):
            destination = copy_selection(selection, candidate, dataset_root)
            manifest_rows.append(
                {
                    "story": selection.story,
                    "scene": selection.scene,
                    "rank": rank,
                    "timestamp": candidate.timestamp.strftime(
                        "%Y-%m-%d %H:%M:%S.%f"
                    ),
                    "source_file": str(candidate.path),
                    "output_file": str(destination),
                    "candidate_count": str(len(selection.candidates)),
                    "selection_mode": (
                        "fallback_to_earliest"
                        if rank == "second_earliest"
                        and selection.second_is_fallback
                        else "chronological"
                    ),
                }
            )

    manifest_path = output_root / "ablation_manifest.csv"
    write_manifest(manifest_path, manifest_rows)

    print(f"Valid scenes: {len(selections)}")
    print(f"Earliest dataset:        {earliest_root}")
    print(f"Second-earliest dataset: {second_root}")
    print(f"Images in each dataset:  {len(selections)}")
    print(
        "Second-checkpoint fallbacks: "
        f"{sum(selection.second_is_fallback for selection in selections)}"
    )
    print(f"Selection manifest:      {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# python extract_ablation_datasets.py `
# >>   --source "D:\pycharm_projects\AAAI_F\metric\data\ablation" `
# >>   --output-root "D:\pycharm_projects\AAAI_F\metric\ablation_data" `
# >>   --missing-second use-earliest