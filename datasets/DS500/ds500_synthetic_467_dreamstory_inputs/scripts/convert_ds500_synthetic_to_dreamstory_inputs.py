from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

CATEGORY_FILES = {
    "0subject": "no_subject_meta.json",
    "1subject": "1-subject_meta.json",
    "2subjects": "2-subject_meta.json",
    "3subjects": "3-subject_meta.json",
}

STOPWORDS = set("""
a an the with and or of in on at under over beside near into from for to while
wearing holding standing sitting walking running smiling looking bright dark young
old1 small large big little is are by as has have its his her their this that
""".split())


def normalize_scene_prompt(scene_prompt: Any) -> str:
    if isinstance(scene_prompt, list):
        return str(scene_prompt[0]).strip() if scene_prompt else ""
    return str(scene_prompt).strip()


def word_list(text: str) -> List[str]:
    return re.findall(r"[A-Za-z]+", text.lower())


def select_subject_words(
    character_type: str,
    short_prompt: str,
    full_prompt: str,
    scene_prompt: str,
    max_words: int = 3,
) -> List[str]:
    """Select DreamStory subject_word tokens likely to appear in both subject and scene prompts."""
    scene_words = set(word_list(scene_prompt))
    selected: List[str] = []

    for word in word_list(character_type):
        if word in scene_words and word not in selected:
            selected.append(word)

    for source in (short_prompt, full_prompt):
        for word in word_list(source):
            if len(word) <= 2 or word in STOPWORDS:
                continue
            if word in scene_words and word not in selected:
                selected.append(word)
            if len(selected) >= max_words:
                break
        if len(selected) >= max_words:
            break

    if not selected:
        type_words = word_list(character_type)
        selected = [type_words[0] if type_words else character_type.lower()]

    return selected[:max_words]


def build_dreamstory_case(category: str, case_idx: int, scene_prompt: Any, char_indices: List[int], meta: Dict[str, Any]) -> Dict[str, Any]:
    scene_text = normalize_scene_prompt(scene_prompt)
    subjects = []
    scene_subject_word = []
    scene_ref_token_idx = []

    for char_idx in char_indices:
        character_type = str(meta["character_type_list"][char_idx]).strip()
        short_prompt = str(meta["character_short_prompts_list"][char_idx]).strip()
        full_prompt = str(meta["character_prompts_list"][char_idx]).strip()
        subject_words = select_subject_words(character_type, short_prompt, full_prompt, scene_text)

        subjects.append({
            "subject_name": character_type,
            "prompt": full_prompt,
            "subject_detection_keywords": " ".join(subject_words),
            "word_token_idx": {},
            "subject_word": subject_words,
            "ref_token_idx": [],
            "source_character_index": char_idx,
            "character_short_prompt": short_prompt,
        })
        scene_subject_word.append(subject_words)
        scene_ref_token_idx.append([])

    return {
        "test_case_name": f"ds500_{category}_{case_idx:03d}",
        "source": {
            "dataset": "DS-500",
            "subset": "Synthetic-Cases-400",
            "category": category,
            "case_index": case_idx,
            "num_subjects": len(char_indices),
            "original_character_indices": char_indices,
        },
        "subjects": subjects,
        "scene": {
            "prompt": scene_text,
            "word_token_idx": {},
            "subject_word": scene_subject_word,
            "ref_token_idx": scene_ref_token_idx,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert DS-500 Synthetic-Cases meta files to DreamStory-style input JSON files.")
    parser.add_argument("--input_dir", required=True, help="Folder containing no_subject_meta.json, 1-subject_meta.json, etc.")
    parser.add_argument("--output_dir", default="data/ds500_synthetic_467_dreamstory_inputs")
    parser.add_argument("--limit_per_category", type=int, default=0, help="0 means convert all available scenes.")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    json_dir = output_dir / "jsons"
    json_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    summary = {"total": 0, "categories": {}}

    for category, filename in CATEGORY_FILES.items():
        meta_path = input_dir / filename
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)

        scene_prompts = meta["scene_prompts_list"]
        scene_characters = meta["scene_character_list"]
        n = len(scene_prompts) if args.limit_per_category <= 0 else min(args.limit_per_category, len(scene_prompts))

        category_dir = json_dir / category
        category_dir.mkdir(parents=True, exist_ok=True)
        summary["categories"][category] = n

        for case_idx in range(n):
            case = build_dreamstory_case(
                category=category,
                case_idx=case_idx,
                scene_prompt=scene_prompts[case_idx],
                char_indices=list(scene_characters[case_idx]),
                meta=meta,
            )
            out_path = category_dir / f"{case['test_case_name']}.json"
            with out_path.open("w", encoding="utf-8") as f:
                json.dump(case, f, indent=2, ensure_ascii=False)

            manifest.append({
                "test_case_name": case["test_case_name"],
                "category": category,
                "num_subjects": len(case["subjects"]),
                "path": str(out_path.relative_to(output_dir)).replace("\\", "/"),
                "scene_prompt": case["scene"]["prompt"],
                "subject_names": [s["subject_name"] for s in case["subjects"]],
                "scene_subject_word": case["scene"]["subject_word"],
            })

    summary["total"] = len(manifest)

    with (output_dir / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for record in manifest:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
