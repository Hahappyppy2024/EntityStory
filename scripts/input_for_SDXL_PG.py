from pathlib import Path
import re


INPUT_DIR = Path(
    r"D:\pycharm_projects\AAAI2027\experiment_results\20260724_223450_prompt_engineer_inputs\prompt_engineer_inputs"
)

OUTPUT_DIR = Path(
    r"D:\pycharm_projects\AAAI2027\experiment_results\20260724_223450_scene_descriptions\scene_descriptions"
)


def extract_scene_description(text: str) -> str:
    pattern = re.compile(
        r"Scene Description:\s*(.*?)(?=\n[A-Z][A-Za-z ]{2,40}:\s*|\Z)",
        re.DOTALL
    )
    match = pattern.search(text)

    if not match:
        return ""

    return " ".join(match.group(1).strip().split())


def scene_sort_key(path: Path):
    match = re.search(r"S(\d+)", path.stem)
    return int(match.group(1)) if match else 9999


count = 0
missing = 0

for story_dir in sorted(INPUT_DIR.iterdir()):
    if not story_dir.is_dir():
        continue

    output_story_dir = OUTPUT_DIR / story_dir.name
    output_story_dir.mkdir(parents=True, exist_ok=True)

    for scene_file in sorted(story_dir.glob("S*.txt"), key=scene_sort_key):
        text = scene_file.read_text(encoding="utf-8", errors="ignore")
        scene_description = extract_scene_description(text)

        if not scene_description:
            missing += 1
            print(f"[Missing] {scene_file}")
            continue

        output_file = output_story_dir / scene_file.name
        output_file.write_text(scene_description, encoding="utf-8")

        count += 1


print(f"Done. Extracted {count} scene descriptions.")
print(f"Missing Scene Description: {missing}")
print(f"Saved to: {OUTPUT_DIR}")