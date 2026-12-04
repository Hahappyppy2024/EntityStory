#!/usr/bin/env python3
"""Build an evaluation manifest from a fixed DreamStory scene list.

The scene list, rather than any method's generated images, defines the
evaluation set. Missing images are written as null. Ambiguous image matches
remain errors because they usually indicate a naming or extraction problem.
Entity cards define each entity's global category; the scene-entity matrix
defines only scene-level presence. Category disagreements are resolved using
the card category and recorded in a conflict report.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any


GROUP_TO_ROLE = {
    "main_characters": "main",
    "supporting_characters": "support",
    "objects": "object",
}


def normalize_scene_id(value: Any) -> str:
    text = str(value).strip()
    lower = text.lower().replace("scene", "").strip()
    if lower.isdigit():
        return f"S{int(lower)}"
    if lower.startswith("s") and lower[1:].strip().isdigit():
        return f"S{int(lower[1:].strip())}"
    return text


def as_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        return ", ".join(str(v).strip() for v in value.values() if str(v).strip())
    if isinstance(value, list):
        return ", ".join(str(v).strip() for v in value if str(v).strip())
    return ""


def entity_query(card: dict[str, Any], role: str) -> str:
    pieces: list[str] = []
    if role == "object":
        pieces.append(as_text(card.get("category")))
    else:
        pieces.append(as_text(card.get("role")))
    pieces.extend(
        [
            as_text(card.get("description", card.get("semantic_description"))),
            as_text(card.get("appearance")),
            as_text(card.get("clothing")),
            as_text(card.get("identity_cues")),
        ]
    )
    query = ", ".join(piece for piece in pieces if piece)
    return query or str(card.get("name", "")).strip()


def parse_method_specs(values: list[str]) -> dict[str, str]:
    methods: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Method must have NAME=GLOB_TEMPLATE form: {value!r}")
        name, template = value.split("=", 1)
        name, template = name.strip(), template.strip()
        if not name or not template or name in methods:
            raise ValueError(f"Invalid or duplicate method specification: {value!r}")
        required = {"{story_id}", "{scene_id}"}
        missing = [token for token in required if token not in template]
        if missing:
            raise ValueError(f"{name}: template is missing {missing}")
        methods[name] = template
    return methods


def resolve_image(template: str, story_id: str, scene_id: str) -> str | None:
    pattern = template.format(story_id=story_id, scene_id=scene_id)
    matches = sorted(Path(item).resolve() for item in glob.glob(pattern, recursive=True))
    files = [item for item in matches if item.is_file()]
    if not files:
        return None
    if len(files) > 1:
        raise ValueError(
            f"Expected at most one image for {story_id}/{scene_id}; "
            f"pattern={pattern!r}, matches={len(files)}"
        )
    return str(files[0])


def _add_scene(
    stories: OrderedDict[str, list[str]],
    story_id: Any,
    scene_id: Any,
    source: Path,
) -> None:
    story = str(story_id).strip()
    scene = normalize_scene_id(scene_id)
    if not story or not scene:
        raise ValueError(f"{source}: every scene requires story_id and scene_id")
    scenes = stories.setdefault(story, [])
    if scene in scenes:
        raise ValueError(f"{source}: duplicate scene {story}/{scene}")
    scenes.append(scene)


def _load_scene_list_json(path: Path) -> OrderedDict[str, list[str]]:
    """Accept a manifest, a story-to-scenes mapping, or a flat scene list."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    stories: OrderedDict[str, list[str]] = OrderedDict()

    if isinstance(raw, dict) and "stories" in raw:
        raw = raw["stories"]

    if isinstance(raw, dict):
        for story_id, scene_values in raw.items():
            if isinstance(scene_values, dict):
                scene_values = scene_values.get("scenes")
            if not isinstance(scene_values, list):
                raise ValueError(f"{path}: scenes for {story_id!r} must be a list")
            for scene_value in scene_values:
                scene_id = (
                    scene_value.get("scene_id")
                    if isinstance(scene_value, dict)
                    else scene_value
                )
                _add_scene(stories, story_id, scene_id, path)
        return stories

    if not isinstance(raw, list):
        raise ValueError(f"{path}: scene list JSON must be an object or a list")

    for item in raw:
        if not isinstance(item, dict):
            raise ValueError(f"{path}: list entries must be objects")
        story_id = item.get("story_id")
        if isinstance(item.get("scenes"), list):
            for scene_value in item["scenes"]:
                scene_id = (
                    scene_value.get("scene_id")
                    if isinstance(scene_value, dict)
                    else scene_value
                )
                _add_scene(stories, story_id, scene_id, path)
        else:
            _add_scene(stories, story_id, item.get("scene_id"), path)
    return stories


def _load_scene_list_csv(path: Path) -> OrderedDict[str, list[str]]:
    stories: OrderedDict[str, list[str]] = OrderedDict()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        required = {"story_id", "scene_id"}
        if not required.issubset(fields):
            raise ValueError(f"{path}: CSV must contain columns {sorted(required)}")
        for row in reader:
            _add_scene(stories, row["story_id"], row["scene_id"], path)
    return stories


def load_scene_list(path: Path) -> OrderedDict[str, list[str]]:
    """Load the authoritative DreamStory story/scene selection."""
    if not path.is_file():
        raise FileNotFoundError(f"Scene list not found: {path}")
    if path.suffix.lower() == ".csv":
        stories = _load_scene_list_csv(path)
    else:
        stories = _load_scene_list_json(path)
    if not stories or not any(stories.values()):
        raise ValueError(f"{path}: scene list is empty")
    return stories


def index_memory_files(root: Path) -> dict[str, Path]:
    paths = sorted(root.glob("*/01_memory_architect/memory_raw_json.json"))
    if not paths:
        raise FileNotFoundError(f"No memory files found under {root}")
    indexed: dict[str, Path] = {}
    for path in paths:
        story_id = path.parents[1].name
        if story_id in indexed:
            raise ValueError(f"Duplicate memory files for story {story_id!r}")
        indexed[story_id] = path
    return indexed


def load_story(
    memory_path: Path,
    story_id: str,
    expected_scene_ids: list[str],
    methods: dict[str, str],
) -> tuple[
    dict[str, Any],
    list[dict[str, str]],
    list[dict[str, str]],
]:
    data = json.loads(memory_path.read_text(encoding="utf-8"))
    scene_structure = data.get("scene_structure", [])
    if not isinstance(scene_structure, list):
        raise ValueError(f"{memory_path}: scene_structure must be a list")
    scene_by_id = {
        normalize_scene_id(item.get("scene_id")): item
        for item in scene_structure
        if isinstance(item, dict)
    }
    matrix = data.get("scene_entity_matrix", {})
    if not isinstance(matrix, dict):
        raise ValueError(f"{memory_path}: scene_entity_matrix must be an object")

    cards_root = data.get("entity_cards", {})
    if not isinstance(cards_root, dict):
        cards_root = {}
    fallback = {
        "main_characters": "main_character_cards",
        "supporting_characters": "supporting_character_cards",
        "objects": "object_cards",
    }
    cards: dict[str, dict[str, dict[str, Any]]] = {}
    card_index: dict[str, tuple[str, dict[str, Any]]] = {}
    for group in GROUP_TO_ROLE:
        raw_cards = cards_root.get(group, data.get(fallback[group], []))
        if not isinstance(raw_cards, list):
            raise ValueError(f"{memory_path}: cards for {group} must be a list")
        cards[group] = {}
        for card in raw_cards:
            if not isinstance(card, dict):
                continue
            name = str(card.get("name", "")).strip()
            if not name:
                continue
            key = name.lower()
            if key in cards[group]:
                raise ValueError(
                    f"{memory_path}: duplicate {group} card for {name!r}"
                )
            if key in card_index:
                previous_group, previous_card = card_index[key]
                previous_name = str(previous_card.get("name", "")).strip()
                raise ValueError(
                    f"{memory_path}: entity {name!r} has cards in both "
                    f"{previous_group} (as {previous_name!r}) and {group}; "
                    "card category is not unique"
                )
            cards[group][key] = card
            card_index[key] = (group, card)

    matrix_by_id: dict[str, dict[str, Any]] = {}
    for raw_scene_id, entry in matrix.items():
        if not isinstance(entry, dict):
            raise ValueError(f"{memory_path}: matrix entry {raw_scene_id!r} is not an object")
        scene_id = normalize_scene_id(raw_scene_id)
        if scene_id in matrix_by_id:
            raise ValueError(f"{memory_path}: duplicate normalized matrix scene {scene_id}")
        matrix_by_id[scene_id] = entry

    scenes: list[dict[str, Any]] = []
    missing_rows: list[dict[str, str]] = []
    conflict_rows: list[dict[str, str]] = []
    for scene_id in expected_scene_ids:
        entry = matrix_by_id.get(scene_id)
        if entry is None:
            raise ValueError(
                f"{memory_path}: fixed DreamStory scene {scene_id} is absent from "
                "scene_entity_matrix"
            )
        scene_info = scene_by_id.get(scene_id)
        if scene_info is None:
            raise ValueError(f"{memory_path}: no scene_structure entry for {scene_id}")
        caption = as_text(scene_info.get("description"))
        if not caption:
            caption = as_text(scene_info.get("main_event"))
        if not caption:
            raise ValueError(f"{memory_path}: {scene_id} has no evaluation caption")

        entities: list[dict[str, str]] = []
        seen_entities: set[str] = set()
        for matrix_group in GROUP_TO_ROLE:
            names = entry.get(matrix_group, [])
            if isinstance(names, str):
                names = [names]
            if not isinstance(names, list):
                raise ValueError(
                    f"{memory_path}: {scene_id}/{matrix_group} must be a list"
                )
            for name_value in names:
                name = str(name_value).strip()
                if not name:
                    raise ValueError(
                        f"{memory_path}: {scene_id}/{matrix_group} contains "
                        "an empty entity name"
                    )
                key = name.lower()
                resolved = card_index.get(key)
                if resolved is None:
                    raise ValueError(
                        f"{memory_path}: {scene_id}/{matrix_group} has no card "
                        f"in any category for {name!r}"
                    )
                card_group, card = resolved
                if matrix_group != card_group:
                    conflict_rows.append(
                        {
                            "story_id": story_id,
                            "scene_id": scene_id,
                            "entity": name,
                            "matrix_group": matrix_group,
                            "card_group": card_group,
                            "resolved_group": card_group,
                        }
                    )
                if key in seen_entities:
                    continue
                seen_entities.add(key)
                role = GROUP_TO_ROLE[card_group]
                query = entity_query(card, role)
                if not query:
                    raise ValueError(f"{memory_path}: empty query for {name!r}")
                canonical_name = str(card.get("name", "")).strip()
                entities.append(
                    {
                        "entity_id": canonical_name,
                        "role": role,
                        "query": query,
                    }
                )
        if not entities:
            raise ValueError(f"{memory_path}: {scene_id} contains no required entities")
        images: dict[str, str | None] = {}
        generation_failed: dict[str, bool] = {}
        for method, template in methods.items():
            image_path = resolve_image(template, story_id, scene_id)
            images[method] = image_path
            generation_failed[method] = image_path is None
            if image_path is None:
                missing_rows.append(
                    {
                        "method": method,
                        "story_id": story_id,
                        "scene_id": scene_id,
                        "expected_pattern": template.format(
                            story_id=story_id,
                            scene_id=scene_id,
                        ),
                    }
                )
        scenes.append(
            {
                "scene_id": scene_id,
                "caption": caption,
                "images": images,
                "generation_failed": generation_failed,
                "entities": entities,
            }
        )
    return (
        {"story_id": story_id, "scenes": scenes},
        missing_rows,
        conflict_rows,
    )


def report_filename(method: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", method).strip("._")
    return f"{safe or 'method'}_missing.csv"


def write_missing_reports(
    report_dir: Path,
    methods: list[str],
    missing_rows: list[dict[str, str]],
    expected_scenes: int,
) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    fields = ["method", "story_id", "scene_id", "expected_pattern"]

    def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    write_csv(report_dir / "all_missing_images.csv", missing_rows)
    summary: dict[str, Any] = {
        "expected_scenes_per_method": expected_scenes,
        "methods": {},
    }
    for method in methods:
        rows = [row for row in missing_rows if row["method"] == method]
        write_csv(report_dir / report_filename(method), rows)
        generated = expected_scenes - len(rows)
        summary["methods"][method] = {
            "generated": generated,
            "missing": len(rows),
            "success_rate": generated / expected_scenes if expected_scenes else None,
        }
    (report_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def write_category_conflicts(
    path: Path,
    rows: list[dict[str, str]],
) -> None:
    """Write matrix/card category disagreements, including an empty header."""
    fields = [
        "story_id",
        "scene_id",
        "entity",
        "matrix_group",
        "card_group",
        "resolved_group",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--memory-root",
        required=True,
        help="Run root containing STORY/01_memory_architect/memory_raw_json.json",
    )
    parser.add_argument(
        "--scene-list",
        required=True,
        help=(
            "Authoritative DreamStory scene list (.json or .csv). CSV requires "
            "story_id,scene_id; JSON may use manifest-style stories."
        ),
    )
    parser.add_argument(
        "--method",
        action="append",
        required=True,
        help="Repeat NAME=GLOB_TEMPLATE; template must contain {story_id} and {scene_id}",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--missing-report-dir",
        help="Report directory (default: OUTPUT parent/missing_image_reports)",
    )
    parser.add_argument(
        "--category-conflict-report",
        help="Conflict CSV path (default: OUTPUT parent/category_conflicts.csv)",
    )
    args = parser.parse_args()

    root = Path(args.memory_root).resolve()
    scene_list_path = Path(args.scene_list).resolve()
    methods = parse_method_specs(args.method)
    fixed_scenes = load_scene_list(scene_list_path)
    memory_files = index_memory_files(root)
    missing_memories = [story_id for story_id in fixed_scenes if story_id not in memory_files]
    if missing_memories:
        preview = ", ".join(missing_memories[:5])
        suffix = " ..." if len(missing_memories) > 5 else ""
        raise FileNotFoundError(
            f"Missing memory for {len(missing_memories)} fixed-list stories: "
            f"{preview}{suffix}"
        )

    stories: list[dict[str, Any]] = []
    missing_rows: list[dict[str, str]] = []
    conflict_rows: list[dict[str, str]] = []
    for story_id, scene_ids in fixed_scenes.items():
        story, story_missing, story_conflicts = load_story(
            memory_files[story_id],
            story_id,
            scene_ids,
            methods,
        )
        stories.append(story)
        missing_rows.extend(story_missing)
        conflict_rows.extend(story_conflicts)

    manifest = {
        "schema_version": 1,
        "methods": list(methods),
        "scene_list_source": str(scene_list_path),
        "entity_category_policy": (
            "entity cards define global categories; scene-entity matrix "
            "defines scene-level presence"
        ),
        "stories": stories,
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    report_dir = (
        Path(args.missing_report_dir).resolve()
        if args.missing_report_dir
        else output.parent / "missing_image_reports"
    )
    expected_scenes = sum(len(scene_ids) for scene_ids in fixed_scenes.values())
    write_missing_reports(
        report_dir,
        list(methods),
        missing_rows,
        expected_scenes,
    )
    conflict_report = (
        Path(args.category_conflict_report).resolve()
        if args.category_conflict_report
        else output.parent / "category_conflicts.csv"
    )
    write_category_conflicts(conflict_report, conflict_rows)

    print(f"Wrote {len(stories)} stories / {expected_scenes} scenes to {output}")
    for method in methods:
        missing = sum(row["method"] == method for row in missing_rows)
        print(
            f"{method}: {expected_scenes - missing}/{expected_scenes} images "
            f"({missing} missing)"
        )
    print(f"Missing-image reports: {report_dir}")
    print(
        f"Category conflicts: {len(conflict_rows)} "
        f"(resolved by card category; report: {conflict_report})"
    )


if __name__ == "__main__":
    main()