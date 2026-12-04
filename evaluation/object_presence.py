from __future__ import annotations

"""Compute the Object Presence (Obj-P) metric from detector outputs.

The paper defines Obj-P as the mean of per-scene object recall values. Scenes
without a required object are excluded because their denominator is zero.
Object detection itself is intentionally kept separate so that the detector
configuration and its raw outputs can be archived independently.
"""

import argparse
import json
from pathlib import Path
from typing import Any


def normalize_object_name(name: str) -> str:
    """Normalize spacing and case before matching object labels."""
    return " ".join(str(name).lower().strip().split())


def object_match(required_object: str, detected_objects: list[str]) -> bool:
    """Return whether a required label matches a detected label.

    Exact and bidirectional substring matching reproduce the label-normalization
    behavior of the original metric helper. For stricter evaluation, prepare
    canonical detector labels before calling this function.
    """
    required = normalize_object_name(required_object)
    for detected_object in detected_objects:
        detected = normalize_object_name(detected_object)
        if required == detected or required in detected or detected in required:
            return True
    return False


def _scene_entries(data: dict[str, Any]) -> dict[str, Any]:
    """Accept either a matrix directly or a serialized EntityMemory object."""
    matrix = data.get("scene_entity_matrix", data)
    if not isinstance(matrix, dict):
        raise TypeError("The scene-entity matrix must be a JSON object.")
    return matrix


def compute_object_presence(
    scene_entity_matrix: dict[str, Any],
    detection_results: dict[str, Any],
) -> dict[str, Any]:
    """Compute macro-averaged per-scene object recall."""
    per_scene: dict[str, Any] = {}
    valid_scores: list[float] = []

    for scene_id, scene_info in _scene_entries(scene_entity_matrix).items():
        if not isinstance(scene_info, dict):
            continue
        required = scene_info.get("required_objects", scene_info.get("objects", []))
        detected_info = detection_results.get(scene_id, {})
        detected = (
            detected_info.get("detected_objects", [])
            if isinstance(detected_info, dict)
            else []
        )
        required = [str(item) for item in required or []]
        detected = [str(item) for item in detected or []]

        if not required:
            per_scene[scene_id] = {
                "required_objects": [],
                "detected_objects": detected,
                "matched": 0,
                "total": 0,
                "obj_p": None,
                "excluded_from_mean": True,
            }
            continue

        matched = sum(object_match(item, detected) for item in required)
        score = matched / len(required)
        valid_scores.append(score)
        per_scene[scene_id] = {
            "required_objects": required,
            "detected_objects": detected,
            "matched": matched,
            "total": len(required),
            "obj_p": score,
            "excluded_from_mean": False,
        }

    return {
        "overall_obj_p": (
            sum(valid_scores) / len(valid_scores) if valid_scores else 0.0
        ),
        "evaluated_scenes": len(valid_scores),
        "per_scene_scores": per_scene,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute EntityStory Obj-P.")
    parser.add_argument("--scene-entity-matrix", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    matrix = json.loads(args.scene_entity_matrix.read_text(encoding="utf-8"))
    detections = json.loads(args.detections.read_text(encoding="utf-8"))
    result = compute_object_presence(matrix, detections)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Obj-P: {result['overall_obj_p']:.6f}")
    print(f"Evaluated scenes: {result['evaluated_scenes']}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
