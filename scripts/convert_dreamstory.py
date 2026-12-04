#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any


HEADERS = [
    "Task",
    "Story Name",
    "Scene ID",
    "Scene Title",
    "Scene Description",
    "Location",
    "Time",
    "Main Event",
    "Visual Focus",
    "Main Characters",
    "Supporting Characters",
    "Objects",
    "Entity Actions",
    "Spatial Layout",
    "Must Keep Consistent",
    "Style",
    "Negative Prompt",
    "Output Requirement",
]

SECTION_RE = re.compile(
    r"^(?P<header>" + "|".join(re.escape(h) for h in HEADERS) + r"):\s*$",
    re.MULTILINE,
)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def clean(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip())


def parse_sections(text: str) -> dict[str, str]:
    matches = list(SECTION_RE.finditer(text))
    sections: dict[str, str] = {}
    for i, match in enumerate(matches):
        header = match.group("header")
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections[header] = text[start:end].strip()
    return sections


def parse_bullets(block: str) -> dict[str, str]:
    block = block.strip()
    if not block or block.lower() == "none":
        return {}

    entities: dict[str, str] = {}
    current_name: str | None = None
    current_desc: list[str] = []

    def flush() -> None:
        nonlocal current_name, current_desc
        if current_name:
            entities[current_name] = clean(" ".join(current_desc))
        current_name = None
        current_desc = []

    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        bullet = re.match(r"^[-*]\s*([^:]+):\s*(.*)$", line)
        if bullet:
            flush()
            current_name = clean(bullet.group(1))
            current_desc = [bullet.group(2).strip()]
        elif current_name:
            current_desc.append(line)

    flush()
    return entities


def parse_jsonish(block: str) -> Any:
    block = block.strip()
    if not block:
        return None
    try:
        return json.loads(block)
    except json.JSONDecodeError:
        return block


def short_prompt(name: str, description: str) -> str:
    description = clean(description)
    if not description:
        return name
    sentence = re.split(r"(?<=[.!?])\s+", description)[0]
    sentence = sentence.rstrip(".")
    if sentence.lower().startswith(name.lower()):
        return sentence
    return f"{name}, {sentence[0].lower() + sentence[1:] if sentence else description}"


def scene_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"S(\d+)", path.stem, re.IGNORECASE)
    return (int(match.group(1)) if match else 10**9, path.name)


def build_scene_prompt(
    sections: dict[str, str],
    scene_main: dict[str, str],
    scene_supporting: dict[str, str],
    scene_objects: dict[str, str],
) -> str:
    parts: list[str] = []
    for key in ["Scene Description", "Location", "Time", "Main Event", "Visual Focus"]:
        value = clean(sections.get(key, ""))
        if value:
            label = key.lower().replace(" ", " ")
            parts.append(f"{label}: {value}")

    subject_bits = []
    for name, desc in {**scene_main, **scene_supporting}.items():
        subject_bits.append(f"{name}: {clean(desc)}")
    if subject_bits:
        parts.append("subjects: " + "; ".join(subject_bits))

    object_bits = [f"{name}: {clean(desc)}" for name, desc in scene_objects.items()]
    if object_bits:
        parts.append("objects: " + "; ".join(object_bits))

    actions = parse_jsonish(sections.get("Entity Actions", ""))
    if isinstance(actions, dict) and actions:
        parts.append(
            "actions: "
            + "; ".join(f"{name}: {clean(str(action))}" for name, action in actions.items())
        )

    spatial = clean(sections.get("Spatial Layout", ""))
    if spatial:
        parts.append(f"spatial layout: {spatial}")

    style = clean(sections.get("Style", ""))
    if style:
        parts.append(f"style: {style}")

    return ". ".join(part.rstrip(".") for part in parts if part).strip() + "."


def dreamstory_empty() -> dict[str, list[Any]]:
    return {
        "character_type_list": [],
        "character_short_prompts_list": [],
        "character_prompts_list": [],
        "scene_prompts_list": [],
        "scene_character_list": [],
    }


def add_subject(meta: dict[str, list[Any]], registry: dict[str, int], name: str, desc: str) -> int:
    if name in registry:
        return registry[name]
    registry[name] = len(meta["character_type_list"])
    meta["character_type_list"].append(name)
    meta["character_short_prompts_list"].append(short_prompt(name, desc))
    meta["character_prompts_list"].append(clean(desc) or name)
    return registry[name]


def convert_story(story_dir: Path) -> tuple[dict[str, Any], dict[str, Any], Counter[int]]:
    dream = dreamstory_empty()
    extended: dict[str, Any] = {
        "story_name": story_dir.name,
        "main_character_cards": {},
        "supporting_character_cards": {},
        "object_cards": {},
        "scene_structure": [],
        "scene_entity_matrix": {},
        "dreamstory_mapping": {
            "main_characters": "subject",
            "supporting_characters": "subject",
            "objects": "scene_prompt_only",
        },
    }
    registry: dict[str, int] = {}
    subject_count_hist: Counter[int] = Counter()

    for scene_path in sorted(story_dir.glob("S*.txt"), key=scene_sort_key):
        sections = parse_sections(read_text(scene_path))
        scene_id = clean(sections.get("Scene ID", scene_path.stem)) or scene_path.stem
        scene_main = parse_bullets(sections.get("Main Characters", ""))
        scene_supporting = parse_bullets(sections.get("Supporting Characters", ""))
        scene_objects = parse_bullets(sections.get("Objects", ""))

        scene_indices: list[int] = []
        for name, desc in scene_main.items():
            extended["main_character_cards"].setdefault(name, clean(desc))
            scene_indices.append(add_subject(dream, registry, name, desc))
        for name, desc in scene_supporting.items():
            extended["supporting_character_cards"].setdefault(name, clean(desc))
            scene_indices.append(add_subject(dream, registry, name, desc))
        for name, desc in scene_objects.items():
            extended["object_cards"].setdefault(name, clean(desc))

        scene_prompt = build_scene_prompt(sections, scene_main, scene_supporting, scene_objects)
        dream["scene_prompts_list"].append([scene_prompt])
        dream["scene_character_list"].append(scene_indices)
        subject_count_hist[len(scene_indices)] += 1

        extended["scene_structure"].append(
            {
                "scene_id": scene_id,
                "title": clean(sections.get("Scene Title", "")),
                "description": clean(sections.get("Scene Description", "")),
                "location": clean(sections.get("Location", "")),
                "time": clean(sections.get("Time", "")),
                "main_event": clean(sections.get("Main Event", "")),
                "visual_focus": clean(sections.get("Visual Focus", "")),
                "prompt": scene_prompt,
                "negative_prompt": clean(sections.get("Negative Prompt", "")),
            }
        )
        extended["scene_entity_matrix"][scene_id] = {
            "main_characters": list(scene_main),
            "supporting_characters": list(scene_supporting),
            "objects": list(scene_objects),
            "dreamstory_subject_indices": scene_indices,
        }

    return dream, extended, subject_count_hist


def validate_meta(meta: dict[str, list[Any]], label: str) -> None:
    n = len(meta["character_type_list"])
    if len(meta["character_short_prompts_list"]) != n:
        raise ValueError(f"{label}: short prompt list length mismatch")
    if len(meta["character_prompts_list"]) != n:
        raise ValueError(f"{label}: prompt list length mismatch")
    if len(meta["scene_prompts_list"]) != len(meta["scene_character_list"]):
        raise ValueError(f"{label}: scene prompt and scene character lengths differ")
    for scene_i, indices in enumerate(meta["scene_character_list"]):
        for idx in indices:
            if not isinstance(idx, int) or idx < 0 or idx >= n:
                raise ValueError(f"{label}: scene {scene_i} has invalid subject index {idx}")


def merge_into_group(
    grouped: dict[str, dict[str, list[Any]]],
    group_name: str,
    story_name: str,
    scene_id: str,
    local_meta: dict[str, list[Any]],
    local_scene_i: int,
    manifest_scenes: list[dict[str, Any]],
) -> None:
    group = grouped[group_name]
    remap: dict[int, int] = {}
    for old_idx in local_meta["scene_character_list"][local_scene_i]:
        key = (
            local_meta["character_type_list"][old_idx],
            local_meta["character_prompts_list"][old_idx],
        )
        existing = {
            (name, desc): i
            for i, (name, desc) in enumerate(
                zip(group["character_type_list"], group["character_prompts_list"])
            )
        }
        if key in existing:
            remap[old_idx] = existing[key]
        else:
            remap[old_idx] = len(group["character_type_list"])
            group["character_type_list"].append(local_meta["character_type_list"][old_idx])
            group["character_short_prompts_list"].append(
                local_meta["character_short_prompts_list"][old_idx]
            )
            group["character_prompts_list"].append(local_meta["character_prompts_list"][old_idx])

    group["scene_prompts_list"].append(local_meta["scene_prompts_list"][local_scene_i])
    group["scene_character_list"].append(
        [remap[idx] for idx in local_meta["scene_character_list"][local_scene_i]]
    )
    manifest_scenes.append(
        {
            "group": group_name,
            "story_name": story_name,
            "scene_id": scene_id,
            "subject_count": len(local_meta["scene_character_list"][local_scene_i]),
            "group_scene_index": len(group["scene_prompts_list"]) - 1,
        }
    )


def find_prompt_root(input_dir: Path) -> Path:
    if (input_dir / "prompt_engineer_inputs").is_dir():
        return input_dir / "prompt_engineer_inputs"
    nested = list(input_dir.glob("*/prompt_engineer_inputs"))
    if len(nested) == 1:
        return nested[0]
    raise FileNotFoundError(
        f"Could not find prompt_engineer_inputs under {input_dir}. "
        "Point --input-dir at the extracted root or at prompt_engineer_inputs itself."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert prompt-engineer scene folders to DreamStory-style metadata."
    )
    parser.add_argument("--input-zip", type=Path, help="Zip containing prompt_engineer_inputs.")
    parser.add_argument("--input-dir", type=Path, help="Extracted directory or prompt_engineer_inputs.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--zip-output", action="store_true", help="Also create OUTPUT_DIR.zip.")
    args = parser.parse_args()

    if not args.input_zip and not args.input_dir:
        parser.error("Provide --input-zip or --input-dir.")

    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)

    if args.input_zip:
        extracted = output_dir / "_extracted_input"
        extracted.mkdir()
        with zipfile.ZipFile(args.input_zip) as zf:
            zf.extractall(extracted)
        prompt_root = find_prompt_root(extracted)
    else:
        input_dir = args.input_dir.resolve()
        prompt_root = input_dir if input_dir.name == "prompt_engineer_inputs" else find_prompt_root(input_dir)

    out_prompt_root = output_dir / "prompt_engineer_inputs"
    shutil.copytree(prompt_root, out_prompt_root)

    grouped = {
        "no_subject_meta.json": dreamstory_empty(),
        "1-subject_meta.json": dreamstory_empty(),
        "2-subject_meta.json": dreamstory_empty(),
        "3-subject_meta.json": dreamstory_empty(),
    }
    manifest_scenes: list[dict[str, Any]] = []
    story_summaries: list[dict[str, Any]] = []
    total_hist: Counter[int] = Counter()

    for story_dir in sorted(p for p in out_prompt_root.iterdir() if p.is_dir()):
        dream, extended, hist = convert_story(story_dir)
        validate_meta(dream, story_dir.name)

        (story_dir / "dreamstory_meta.json").write_text(
            json.dumps(dream, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (story_dir / "ours_extended_meta.json").write_text(
            json.dumps(extended, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        scene_ids = [scene["scene_id"] for scene in extended["scene_structure"]]
        for i, scene_id in enumerate(scene_ids):
            subject_count = len(dream["scene_character_list"][i])
            if subject_count == 0:
                group_name = "no_subject_meta.json"
            elif subject_count == 1:
                group_name = "1-subject_meta.json"
            elif subject_count == 2:
                group_name = "2-subject_meta.json"
            else:
                group_name = "3-subject_meta.json"
            merge_into_group(grouped, group_name, story_dir.name, scene_id, dream, i, manifest_scenes)

        total_hist.update(hist)
        story_summaries.append(
            {
                "story_name": story_dir.name,
                "scene_count": len(dream["scene_prompts_list"]),
                "subject_count_distribution": dict(sorted(hist.items())),
                "main_character_count": len(extended["main_character_cards"]),
                "supporting_character_count": len(extended["supporting_character_cards"]),
                "object_count": len(extended["object_cards"]),
            }
        )

    grouped_dir = output_dir / "dreamstory_grouped_meta"
    grouped_dir.mkdir()
    for name, meta in grouped.items():
        validate_meta(meta, name)
        (grouped_dir / name).write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    manifest = {
        "source": str(args.input_zip or args.input_dir),
        "mapping_rule": {
            "main_characters": "DreamStory subject",
            "supporting_characters": "DreamStory subject",
            "objects": "included in scene_prompts_list and ours_extended_meta only",
            "three_subject_group": "scenes with three or more subjects are placed in 3-subject_meta.json",
        },
        "total_story_count": len(story_summaries),
        "total_scene_count": sum(item["scene_count"] for item in story_summaries),
        "subject_count_distribution": dict(sorted(total_hist.items())),
        "stories": story_summaries,
        "grouped_scene_manifest": manifest_scenes,
    }
    (output_dir / "conversion_summary.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if args.input_zip:
        shutil.rmtree(output_dir / "_extracted_input")

    if args.zip_output:
        archive = shutil.make_archive(str(output_dir), "zip", output_dir)
        print(archive)

    print(f"Converted {manifest['total_scene_count']} scenes from {manifest['total_story_count']} stories.")
    print(f"Output: {output_dir}")


if __name__ == "__main__":
    main()