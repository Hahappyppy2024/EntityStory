from __future__ import annotations

import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import run_generation_from_prompts as base_run


_original_load_dotenv = base_run.load_dotenv


def _load_dotenv_then_disable_editor(*args, **kwargs):
    result = _original_load_dotenv(*args, **kwargs)
    # Ablation setting: verifier failures must be repaired by full
    # text-to-image regeneration, never by image editing.
    os.environ["IMAGE_EDITOR"] = "none"
    return result


def main() -> None:
    os.environ.setdefault("OUTPUT_RUN_NAME", "regeneration_ablation_from_prompts")
    os.environ["IMAGE_EDITOR"] = "none"
    base_run.load_dotenv = _load_dotenv_then_disable_editor
    base_run.main()


if __name__ == "__main__":
    main()
