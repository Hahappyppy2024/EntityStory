from __future__ import annotations

"""Run EntityStory end to end from raw story text.

The recorded stages correspond to the paper pipeline: memory construction,
scene prompt construction, image generation, entity-aware verification, and
optional verifier-guided refinement.
"""

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from dotenv import find_dotenv, load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.memory_architect import EntityMemoryArchitect
from agents.orchestrator import MLLMOrchestrator
from agents.prompt_engineer import PromptEngineer
from agents.scene_verifier import EntityConsistencyVerifier
from agents.tool_adapter import ToolAdapter
from datasets.dataset_loader import DatasetLoader
from framework.state import SessionState
from framework.user_input import UserInput
from models.llm_client import LLMClient
from models.mllm_client import MLLMClient
from tools.tool_pool import ToolPool


def _bool_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _safe_name(value: Any) -> str:
    return re.sub(r'[\\/:*?"<>|]', "_", str(value))


def _save_text(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(value if value is not None else ""), encoding="utf-8")


def _save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def _error(agent: str, exc: Exception) -> Dict[str, str]:
    return {
        "agent": agent,
        "error_type": type(exc).__name__,
        "error_message": str(exc),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the entity-aware story visualization pipeline with Playground "
            "v2.5 or the SD smoke-test backend. "
            "Verification failures are corrected by full-scene regeneration "
            "when IMAGE_EDITOR=none."
        )
    )
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--max-stories", type=int, default=None)
    parser.add_argument("--max-scenes", type=int, default=None)
    parser.add_argument("--max-refinement-rounds", type=int, default=None)
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue to later scenes after a scene failure.",
    )
    return parser.parse_args()


def build_pipeline(max_refinement_rounds: int):
    llm_client = LLMClient()
    mllm_client = MLLMClient()
    tool_pool = ToolPool()
    memory_agent = EntityMemoryArchitect(
        "Entity Memory Architect",
        llm_client,
    )
    prompt_agent = PromptEngineer("Prompt Engineer", llm_client)
    tool_agent = ToolAdapter(
        "Tool Adapter",
        llm_client,
        tool_pool,
    )
    verifier_agent = EntityConsistencyVerifier(
        "Entity Consistency Verifier",
        mllm_client,
    )
    orchestrator = MLLMOrchestrator(
        "MLLM Orchestrator",
        mllm_client,
        prompt_agent,
        tool_agent,
        verifier_agent,
        max_refinement_rounds=max_refinement_rounds,
    )
    return memory_agent, orchestrator, tool_pool


def main() -> None:
    env_path = find_dotenv(".env", usecwd=True)
    if env_path:
        load_dotenv(env_path, override=True)
    args = parse_args()

    dataset_path = args.dataset or os.getenv("DATASET_PATH")
    if not dataset_path:
        raise ValueError("Set DATASET_PATH or pass --dataset.")
    max_stories = (
        args.max_stories
        if args.max_stories is not None
        else int(os.getenv("MAX_STORIES", "1"))
    )
    max_scenes = (
        args.max_scenes
        if args.max_scenes is not None
        else int(os.getenv("MAX_SCENES", "1"))
    )
    legacy_rounds = os.getenv("MAX_ROUNDS")
    max_refinement_rounds = (
        args.max_refinement_rounds
        if args.max_refinement_rounds is not None
        else int(
            os.getenv(
                "MAX_REFINEMENT_ROUNDS",
                legacy_rounds if legacy_rounds is not None else "1",
            )
        )
    )
    if min(max_stories, max_scenes) < 1:
        raise ValueError("MAX_STORIES and MAX_SCENES must be at least 1.")
    if max_refinement_rounds < 0:
        raise ValueError("MAX_REFINEMENT_ROUNDS cannot be negative.")

    output_root = Path(
        args.output_root
        or os.getenv("OUTPUT_ROOT", "experiment_results")
    )
    memory_agent, orchestrator, tool_pool = build_pipeline(
        max_refinement_rounds
    )
    generator_name = tool_pool.default_text_to_image_tool
    run_dir = output_root / datetime.now().strftime(
        f"%Y%m%d_%H%M%S_{_safe_name(generator_name)}_pipeline"
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    continue_on_error = args.continue_on_error or _bool_env(
        "CONTINUE_ON_ERROR",
        False,
    )

    style_config = {
        "name": os.getenv("STYLE_NAME", "").strip(),
        "positive_prompt": os.getenv("STYLE_PROMPT", "").strip(),
        "negative_prompt": os.getenv("NEGATIVE_PROMPT", "").strip(),
        "preserve_during_edit": os.getenv(
            "STYLE_PRESERVE_DURING_EDIT",
            "",
        ).strip(),
    }
    if generator_name == "playground_text_to_image":
        default_width = os.getenv("PLAYGROUND_WIDTH", "1024")
        default_height = os.getenv("PLAYGROUND_HEIGHT", "1024")
        default_seed = os.getenv("PLAYGROUND_SEED", "42")
    else:
        default_width = os.getenv("SD15_WIDTH", "512")
        default_height = os.getenv("SD15_HEIGHT", "512")
        default_seed = os.getenv("SD15_SEED", "42")
    generation_constraints = {
        "width": int(os.getenv("IMAGE_WIDTH", default_width)),
        "height": int(os.getenv("IMAGE_HEIGHT", default_height)),
        "seed": int(os.getenv("IMAGE_SEED", default_seed)),
    }

    _save_json(
        run_dir / "run_config.json",
        {
            "dataset_path": str(dataset_path),
            "max_stories": max_stories,
            "max_scenes": max_scenes,
            "max_refinement_rounds": max_refinement_rounds,
            "continue_on_error": continue_on_error,
            "generator": tool_pool.default_text_to_image_tool,
            "editing_enabled": tool_pool.supports_editing(),
            "style_config": style_config,
            "generation_constraints": generation_constraints,
        },
    )

    stories = DatasetLoader(str(dataset_path)).load()[:max_stories]
    if not stories:
        raise ValueError(f"No .txt stories found under: {dataset_path}")

    all_results = []
    for story in stories:
        story_name = _safe_name(Path(story.file_name).stem)
        story_dir = run_dir / story_name
        story_dir.mkdir(parents=True, exist_ok=True)
        _save_text(story_dir / "input" / "story.txt", story.story_text)
        print(f"\n========== STORY: {story_name} ==========")

        state = SessionState(
            story_id=story.story_id,
            story=story.story_text,
            style_config=dict(style_config),
        )
        story_result = {
            "story": story_name,
            "story_id": story.story_id,
            "scenes": [],
        }
        try:
            memory = memory_agent.run(state)
            state.entity_memory = memory
            memory_dir = story_dir / "01_memory_architect"
            _save_text(
                memory_dir / "system_prompt.txt",
                memory_agent.last_system_prompt,
            )
            _save_text(
                memory_dir / "user_prompt.txt",
                memory_agent.last_user_prompt,
            )
            _save_text(
                memory_dir / "raw_output.txt",
                memory_agent.last_raw_output,
            )
            _save_json(
                memory_dir / "memory_raw_json.json",
                memory_agent.last_json_output,
            )
            _save_json(memory_dir / "entity_memory.json", memory.to_dict())
        except Exception as exc:
            _save_json(
                story_dir / "01_memory_architect" / "error.json",
                _error("Entity Memory Architect", exc),
            )
            story_result["status"] = "memory_failed"
            story_result["error"] = _error("Entity Memory Architect", exc)
            all_results.append(story_result)
            _save_json(run_dir / "results.json", all_results)
            if continue_on_error:
                continue
            raise

        scenes = memory.scene_structure.items[:max_scenes]
        _save_json(
            story_dir / "scene_structure.json",
            [scene.to_dict() for scene in scenes],
        )

        for scene in scenes:
            scene_id = scene.scene_id
            print(f"\n--- {scene_id} ---")
            user_input = UserInput(
                # The story scene is already in Structured Entity Memory.
                # Empty text means there is no additional user override.
                text="",
                generation_constraints=dict(generation_constraints),
                metadata={
                    "story_id": story.story_id,
                    "story_folder": story_name,
                    "story_title": story.title,
                    "scene_id": scene_id,
                    "story_output_dir": str(story_dir),
                    "image_output_dir": str(story_dir / "images"),
                },
            )
            try:
                result = orchestrator.run_scene(
                    state,
                    user_input,
                    scene_id,
                    story_dir=story_dir,
                )
                result_dict = result.to_dict()
                story_result["scenes"].append(result_dict)
                scene_key = _safe_name(scene_id)
                _save_text(
                    story_dir
                    / "02_prompt_engineer"
                    / scene_key
                    / "final_prompt.txt",
                    result.final_prompt,
                )
                _save_json(
                    story_dir
                    / "05_orchestrator"
                    / scene_key
                    / "final_result.json",
                    result_dict,
                )
            except Exception as exc:
                scene_error = _error("Scene Pipeline", exc)
                scene_error["scene_id"] = scene_id
                story_result["scenes"].append(
                    {
                        "scene_id": scene_id,
                        "status": "failed",
                        "error": scene_error,
                    }
                )
                _save_json(
                    story_dir
                    / "05_orchestrator"
                    / _safe_name(scene_id)
                    / "scene_error.json",
                    scene_error,
                )
                _save_json(story_dir / "story_result.json", story_result)
                if not continue_on_error:
                    raise
            _save_json(story_dir / "story_result.json", story_result)

        story_result["status"] = "completed"
        all_results.append(story_result)
        _save_json(run_dir / "results.json", all_results)

    print("\n========== PIPELINE FINISHED ==========")
    print(run_dir)


if __name__ == "__main__":
    main()
