from __future__ import annotations

"""Prepare the fixed 100-story DS-500 subset used by EntityStory.

The script copies data from a separately downloaded official DreamStory
checkout. Keeping acquisition separate avoids silently relicensing third-party
dataset files as part of this source-code repository.
"""

import argparse
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy the first 100 real DS-500 stories into this project."
    )
    parser.add_argument(
        "--dreamstory-root",
        type=Path,
        required=True,
        help="Path to the official hehuiguo/DreamStory checkout.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/DS500/Real-Stories-100"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.dreamstory_root / "DS-500" / "Real-Stories-100"
    if not source.is_dir():
        raise NotADirectoryError(
            "Expected the official dataset at "
            f"{source}. Check --dreamstory-root."
        )

    story_files = sorted(source.glob("*.txt"))
    if len(story_files) < 100:
        raise ValueError(
            f"Expected at least 100 real stories, found {len(story_files)}."
        )

    selected = story_files[:100]
    args.output.mkdir(parents=True, exist_ok=True)
    for path in selected:
        shutil.copy2(path, args.output / path.name)

    print(f"Prepared {len(selected)} stories in {args.output.resolve()}")
    print(f"First story: {selected[0].name}")
    print(f"Last story:  {selected[-1].name}")


if __name__ == "__main__":
    main()
