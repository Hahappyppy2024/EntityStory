#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EVALUATOR_DIR = ROOT / "entitystory_metrics"

sys.path.insert(0, str(EVALUATOR_DIR))

import evaluate_metrics as evaluator  # noqa: E402


METHOD = "EntityStory"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a success-only preview evaluation on currently available "
            "EntityStory images without creating a temporary manifest."
        )
    )

    parser.add_argument(
        "--manifest",
        default=str(ROOT / "evaluation" / "manifest.json"),
        help="Original evaluation manifest.",
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "evaluation" / "preview_entitystory"),
        help="Directory for preview metric results.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=sorted(evaluator.ALL_METRICS),
        default=[
            "clip_t",
            "main_ds",
            "supp_ds",
            "obj_p",
            "entity_comp",
        ],
    )
    parser.add_argument(
        "--clip-model",
        default="openai/clip-vit-base-patch16",
    )
    parser.add_argument(
        "--detector-model",
        default="IDEA-Research/grounding-dino-tiny",
    )
    parser.add_argument(
        "--aes-checkpoint",
        default=str(
            ROOT / "weights" / "sac+logos+ava1-l14-linearMSE.pth"
        ),
    )
    parser.add_argument(
        "--box-threshold",
        type=float,
        default=0.30,
    )
    parser.add_argument(
        "--text-threshold",
        type=float,
        default=0.25,
    )
    parser.add_argument(
        "--duplicate-iou",
        type=float,
        default=0.70,
    )
    parser.add_argument(
        "--max-detection-candidates",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--crop-margin",
        type=float,
        default=0.10,
    )
    parser.add_argument(
        "--bootstrap-repetitions",
        type=int,
        default=2000,
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=2027,
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
    )

    return parser.parse_args()


def install_entitystory_filter() -> None:
    """
    Replace the evaluator's manifest loader with an in-memory filter.

    Rules:
    1. Read the original manifest.
    2. Keep only EntityStory.
    3. Keep only scenes whose EntityStory image actually exists.
    4. Do not write a second manifest.
    """
    original_loader = evaluator.load_manifest

    def load_entitystory_scenes(
        manifest_path: Path,
        allow_missing_images: bool = False,
    ):
        methods, scenes = original_loader(
            manifest_path,
            allow_missing_images=True,
        )

        if METHOD not in methods:
            raise ValueError(
                f"{METHOD!r} is not listed in manifest.methods. "
                f"Available methods: {methods}"
            )

        filtered_scenes = []

        for scene in scenes:
            image_path = scene.images.get(METHOD)

            if image_path is None or not image_path.is_file():
                continue

            filtered_scenes.append(
                replace(
                    scene,
                    images={METHOD: image_path},
                )
            )

        if not filtered_scenes:
            raise RuntimeError(
                "No valid EntityStory images were found."
            )

        story_ids = {
            scene.story_id
            for scene in filtered_scenes
        }

        print("=" * 70)
        print("EntityStory success-only preview")
        print(f"Stories with available images: {len(story_ids)}")
        print(f"Available scenes: {len(filtered_scenes)}")
        print(
            "Important: missing scenes are excluded because they have not "
            "been generated yet."
        )
        print("=" * 70)

        return [METHOD], filtered_scenes

    evaluator.load_manifest = load_entitystory_scenes


def main() -> None:
    args = parse_args()

    manifest_path = Path(args.manifest).resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}"
        )

    install_entitystory_filter()

    # The replacement loader already performs success-only filtering.
    args.allow_missing_images = True

    evaluator.evaluate(args)


if __name__ == "__main__":
    main()

