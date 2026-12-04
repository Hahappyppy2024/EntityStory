from __future__ import annotations

"""Run generation and refinement from saved Prompt Engineer outputs.

This entry point reproduces generation-stage experiments without rerunning the
Memory Architect or initial Prompt Engineer pass. Saved memory is still loaded
when verification and refinement are enabled.
"""

import argparse
import copy
import json
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable

from dotenv import find_dotenv, load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.memory_architect import EntityMemoryArchitect
from agents.orchestrator import MLLMOrchestrator
from agents.prompt_engineer import PromptEngineer
from agents.scene_verifier import EntityConsistencyVerifier
from agents.tool_adapter import ToolAdapter
from framework.message import OperationPlan, PlannedOperation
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


def _scene_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"(?:^|[_-])S(?:cene)?[_-]?(\d+)$|^S(\d+)$", path.stem, re.I)
    if match:
        number = next(int(item) for item in match.groups() if item)
        return number, path.stem
    match = re.search(r"(\d+)", path.stem)
    if match:
        return int(match.group(1)), path.stem
    return 999999, path.stem


def _save_text(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(value if value is not None else ""), encoding="utf-8")


def _save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def _load_json(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return data


def _scene_done_path(run_dir: Path, story_name: str, scene_id: str) -> Path:
    return run_dir / "scene_done" / f"{_safe_name(story_name)}__{_safe_name(scene_id)}.json"


def _candidate_image_path(candidate: dict) -> str:
    result = candidate.get("tool_result", {}) if isinstance(candidate, dict) else {}
    if isinstance(result, dict) and result.get("image_path"):
        return str(result["image_path"])
    if isinstance(candidate, dict) and candidate.get("image_path"):
        return str(candidate["image_path"])
    return ""


def _final_image_path(final_image_dir: Path, story_name: str, scene_id: str) -> Path | None:
    stem = f"{_safe_name(story_name)}__{_safe_name(scene_id)}"
    for path in sorted(final_image_dir.glob(f"{stem}.*")):
        if path.is_file():
            return path
    return None


def _image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    return [
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in exts
    ]


def _latest_image(paths: Iterable[Path]) -> Path | None:
    files = [path for path in paths if path.is_file()]
    if not files:
        return None
    return max(files, key=lambda path: (path.stat().st_mtime, path.name))


def _find_existing_scene_image(
    image_output_dir: Path,
    story_name: str,
    scene_id: str,
) -> Path | None:
    """Recover only from this story's own scene directory.

    Older runs used images/<scene_id>/..., but that layout mixes different
    stories that share scene ids such as S3. Resume must not reuse those files.
    """
    story_key = _safe_name(story_name)
    scene_key = _safe_name(scene_id)
    scene_dir = image_output_dir / story_key / scene_key

    latest_edit = _latest_image(_image_files(scene_dir / "edits"))
    if latest_edit is not None:
        return latest_edit

    latest_initial = _latest_image(_image_files(scene_dir))
    if latest_initial is not None:
        return latest_initial

    return None


def _scene_edits_empty(
    image_output_dir: Path,
    story_name: str,
    scene_id: str,
) -> bool:
    story_key = _safe_name(story_name)
    scene_key = _safe_name(scene_id)
    edits_dir = image_output_dir / story_key / scene_key / "edits"
    return not _image_files(edits_dir)


def _scene_verification_failed(done_path: Path) -> bool:
    if not done_path.exists():
        return False
    try:
        data = _load_json(done_path)
    except Exception:
        return False
    if data.get("passed") is False:
        return True
    verification = data.get("verification")
    if isinstance(verification, dict) and verification.get("passed") is False:
        return True
    status = str(data.get("status", "")).lower()
    stop_reason = str(data.get("stop_reason", "")).lower()
    return "fail" in status or "failed" in stop_reason


def _is_expected_scene_image_path(
    image_path: Path,
    image_output_dir: Path,
    story_name: str,
    scene_id: str,
) -> bool:
    story_key = _safe_name(story_name)
    scene_key = _safe_name(scene_id)
    expected_scene_dir = (image_output_dir / story_key / scene_key).resolve()
    try:
        image_path.resolve().relative_to(expected_scene_dir)
        return True
    except ValueError:
        return False


def _candidate_from_existing_image(image_path: Path, reason: str) -> Dict[str, Any]:
    return {
        "tool_name": "resumed_existing_image",
        "tool_result": {
            "image_path": str(image_path),
            "reused_existing_image": True,
            "resume_reason": reason,
        },
    }


def _export_final_image(
    final_image_dir: Path,
    story_name: str,
    scene_id: str,
    scene_result: Dict[str, Any],
) -> str:
    image_path = _candidate_image_path(scene_result.get("tool_execution", {}))
    if not image_path:
        return ""
    source = Path(image_path)
    if not source.exists():
        return ""
    final_image_dir.mkdir(parents=True, exist_ok=True)
    target = final_image_dir / f"{_safe_name(story_name)}__{_safe_name(scene_id)}{source.suffix or '.png'}"
    if source.resolve() != target.resolve():
        shutil.copy2(source, target)
    return str(target)


def _export_image_path_as_final(
    final_image_dir: Path,
    story_name: str,
    scene_id: str,
    image_path: Path | str | None,
) -> str:
    if not image_path:
        return ""
    source = Path(image_path)
    if not source.exists():
        return ""
    final_image_dir.mkdir(parents=True, exist_ok=True)
    target = final_image_dir / (
        f"{_safe_name(story_name)}__{_safe_name(scene_id)}{source.suffix or '.png'}"
    )
    if source.resolve() != target.resolve():
        shutil.copy2(source, target)
    return str(target)


def _build_completion_report(
    run_dir: Path,
    results: list[Dict[str, Any]],
) -> Dict[str, Any]:
    scenes = []
    for story in results:
        story_name = story.get("story", "")
        for scene in story.get("scenes", []) or []:
            if not isinstance(scene, dict):
                continue
            final_path = str(scene.get("final_image_path", "") or "")
            final_exists = bool(final_path and Path(final_path).exists())
            scenes.append(
                {
                    "story": story_name,
                    "scene_id": scene.get("scene_id", ""),
                    "status": scene.get("status", ""),
                    "passed": scene.get("passed", None),
                    "final_image_path": final_path,
                    "final_image_exists": final_exists,
                    "final_image_fallback_used": bool(
                        scene.get("final_image_fallback_used", False)
                    ),
                    "error_type": scene.get("error_type", ""),
                    "error_message": scene.get("error_message", ""),
                }
            )

    missing = [
        item
        for item in scenes
        if not item["final_image_exists"] and item.get("status") != "no_scene_prompts"
    ]
    failed = [item for item in scenes if item.get("status") == "failed"]
    fallback = [item for item in scenes if item.get("final_image_fallback_used")]
    return {
        "run_dir": str(run_dir),
        "stories": len(results),
        "scenes": len(scenes),
        "scenes_with_final_image": sum(1 for item in scenes if item["final_image_exists"]),
        "scenes_missing_final_image": len(missing),
        "failed_scenes": len(failed),
        "fallback_final_images": len(fallback),
        "missing_final_image_items": missing,
        "failed_scene_items": failed,
        "fallback_final_image_items": fallback,
    }


def _save_completion_report(run_dir: Path, results: list[Dict[str, Any]]) -> None:
    _save_json(
        run_dir / "generation_completion_report.json",
        _build_completion_report(run_dir, results),
    )


def _resolve_prompt_root(path_value: str) -> Path:
    root = Path(path_value).expanduser()
    nested = root / "prompt_engineer_outputs"
    if nested.is_dir():
        return nested
    return root


def _story_dirs(prompt_root: Path) -> list[Path]:
    return sorted(path for path in prompt_root.iterdir() if path.is_dir())


def _scene_prompt_files(story_dir: Path) -> list[Path]:
    files = [
        path
        for path in story_dir.glob("*.txt")
        if not path.name.endswith("_error.txt")
    ]
    return sorted(files, key=_scene_sort_key)


def _load_existing_memory(raw_memory_root: Path, story_name: str):
    memory_path = (
        raw_memory_root
        / story_name
        / "01_memory_architect"
        / "memory_raw_json.json"
    )
    if not memory_path.exists():
        raise FileNotFoundError(
            "Missing memory for verifier: "
            f"{memory_path}. RAW_MEMORY_ROOT must be the run root, not a single JSON file."
        )
    data = _load_json(memory_path)
    data, sanitizer_report = _sanitize_memory_json(data)
    parser = EntityMemoryArchitect("Existing Memory Parser", llm_client=None)
    memory = parser._parse_memory(data, json.dumps(data, ensure_ascii=False, indent=2))
    parser._validate_memory(memory)
    return memory, memory_path, sanitizer_report


def _normalize_entity_name(value: Any) -> str:
    return " ".join(str(value).strip().lower().split())


def _entity_card_items(data: Dict[str, Any], group: str) -> list[Dict[str, Any]]:
    cards = data.get("entity_cards", {})
    if not isinstance(cards, dict):
        cards = {}
    fallback_keys = {
        "main_characters": "main_character_cards",
        "supporting_characters": "supporting_character_cards",
        "objects": "object_cards",
    }
    value = cards.get(group, data.get(fallback_keys[group], []))
    return value if isinstance(value, list) else []


def _sanitize_memory_json(data: Dict[str, Any]) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Remove scene-matrix references that do not have canonical entity cards."""
    cleaned = copy.deepcopy(data)
    known = {
        group: {
            _normalize_entity_name(item.get("name"))
            for item in _entity_card_items(cleaned, group)
            if isinstance(item, dict) and _normalize_entity_name(item.get("name"))
        }
        for group in ("main_characters", "supporting_characters", "objects")
    }
    matrix = cleaned.get("scene_entity_matrix", {})
    removed: list[Dict[str, str]] = []
    if not isinstance(matrix, dict):
        return cleaned, {"removed_orphan_entities": removed}

    orphan_names_by_scene: dict[str, set[str]] = {}
    for scene_id, entry in matrix.items():
        if not isinstance(entry, dict):
            continue
        scene_orphans: set[str] = set()
        for group in ("main_characters", "supporting_characters", "objects"):
            values = entry.get(group, [])
            if isinstance(values, str):
                values = [values]
            if not isinstance(values, list):
                values = []
            kept = []
            for value in values:
                normalized = _normalize_entity_name(value)
                if normalized and normalized not in known[group]:
                    removed.append(
                        {
                            "scene_id": str(scene_id),
                            "group": group,
                            "entity": str(value),
                            "reason": "no canonical entity card",
                        }
                    )
                    scene_orphans.add(normalized)
                else:
                    kept.append(value)
            entry[group] = kept
        orphan_names_by_scene[str(scene_id)] = scene_orphans

        actions = entry.get("entity_actions")
        if isinstance(actions, dict):
            entry["entity_actions"] = {
                key: value
                for key, value in actions.items()
                if _normalize_entity_name(key) not in scene_orphans
            }
        keep_items = entry.get("must_keep_consistent")
        if isinstance(keep_items, list):
            entry["must_keep_consistent"] = [
                value
                for value in keep_items
                if _normalize_entity_name(value) not in scene_orphans
            ]

    return cleaned, {"removed_orphan_entities": removed}


def _style_config() -> Dict[str, str]:
    return {
        "name": os.getenv("STYLE_NAME", "").strip(),
        "positive_prompt": os.getenv("STYLE_PROMPT", "").strip(),
        "negative_prompt": os.getenv("NEGATIVE_PROMPT", "").strip(),
        "preserve_during_edit": os.getenv("STYLE_PRESERVE_DURING_EDIT", "").strip(),
    }


def _generation_constraints(generator_name: str) -> Dict[str, int]:
    if generator_name == "playground_text_to_image":
        default_width = os.getenv("PLAYGROUND_WIDTH", "1024")
        default_height = os.getenv("PLAYGROUND_HEIGHT", "1024")
        default_seed = os.getenv("PLAYGROUND_SEED", "42")
    else:
        default_width = os.getenv("SD15_WIDTH", "512")
        default_height = os.getenv("SD15_HEIGHT", "512")
        default_seed = os.getenv("SD15_SEED", "42")
    return {
        "width": int(os.getenv("IMAGE_WIDTH", default_width)),
        "height": int(os.getenv("IMAGE_HEIGHT", default_height)),
        "seed": int(os.getenv("IMAGE_SEED", default_seed)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate images from saved Prompt Engineer outputs. "
            "Memory is loaded only for verifier/orchestrator refinement."
        )
    )
    parser.add_argument("--prompt-result-root", default=None)
    parser.add_argument("--raw-memory-root", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--story-start", type=int, default=None)
    parser.add_argument("--max-stories", type=int, default=None)
    parser.add_argument("--max-scenes", type=int, default=None)
    parser.add_argument("--max-refinement-rounds", type=int, default=None)
    parser.add_argument(
        "--skip-verification",
        action="store_true",
        help="Only run prompt-to-image generation; do not load memory or call the verifier.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue to later scenes after a scene failure.",
    )
    parser.add_argument(
        "--reverify-existing-final-images",
        action="store_true",
        help=(
            "Do not skip scenes that already have final_images. Use the existing "
            "final image as the starting candidate, verify it, edit failed images "
            "for up to --max-refinement-rounds rounds, and overwrite final_images "
            "with the latest candidate."
        ),
    )
    parser.add_argument(
        "--repair-failed-scenes-without-edits",
        action="store_true",
        help=(
            "Only revisit scenes whose previous scene_done verification failed "
            "and whose images/<story>/<scene>/edits folder has no edit images. "
            "Reuse the existing final or scene image, then verify and edit for "
            "up to --max-refinement-rounds rounds."
        ),
    )
    return parser.parse_args()


def _build_agents(max_refinement_rounds: int):
    llm_client = LLMClient()
    mllm_client = MLLMClient()
    tool_pool = ToolPool()
    prompt_agent = PromptEngineer("Prompt Engineer", llm_client)
    tool_agent = ToolAdapter("Tool Adapter", llm_client, tool_pool)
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
    return prompt_agent, tool_agent, verifier_agent, orchestrator, tool_pool


def _save_source_prompt(story_dir: Path, scene_id: str, prompt: str) -> None:
    root = story_dir / "02_prompt_engineer" / _safe_name(scene_id) / "round_01"
    _save_text(root / "output_prompt.txt", prompt)
    _save_text(root / "source.txt", "Loaded from PROMPT_RESULT_ROOT; Prompt Engineer was not rerun.")


def _run_scene(
    *,
    story_dir: Path,
    story_name: str,
    scene_id: str,
    prompt: str,
    state: SessionState,
    tool_agent: ToolAdapter,
    orchestrator: MLLMOrchestrator,
    generation_constraints: Dict[str, int],
    image_output_dir: Path,
    verify: bool,
    resume_image_path: Path | None = None,
) -> Dict[str, Any]:
    scene_key = _safe_name(scene_id)
    user_input = UserInput(
        text=prompt,
        generation_constraints=dict(generation_constraints),
        metadata={
            "story_id": story_name,
            "story_folder": story_name,
            "scene_id": scene_id,
            "story_output_dir": str(story_dir),
            "image_output_dir": str(image_output_dir),
            "prompt_source": "PROMPT_RESULT_ROOT",
        },
    )
    state.current_prompt = prompt
    _save_source_prompt(story_dir, scene_id, prompt)

    if resume_image_path is not None:
        final_candidate = _candidate_from_existing_image(
            resume_image_path,
            "reused an existing scene image and resumed from verification",
        )
        tool_agent.last_system_prompt = "Recovered an existing scene image instead of regenerating."
        tool_agent.last_user_prompt = str(resume_image_path)
        tool_agent.last_tool_decision = {
            "tool_name": "resumed_existing_image",
            "reason": "Reused an existing image as the starting candidate for verification.",
        }
        tool_agent.last_tool_result = final_candidate["tool_result"]
        tool_agent.last_prompt_token_info = {
            "tokenizer_checked": False,
            "resumed_existing_image": True,
        }
        tool_agent.last_adapted_inputs = {"image_path": str(resume_image_path)}
    else:
        final_candidate = tool_agent.run_generation(
            prompt=prompt,
            user_input=user_input,
            style_config=state.style_config,
        )
    orchestrator._save_tool_outputs(
        orchestrator._round_dir(story_dir, "03_tool_adapter", scene_key, 1),
        final_candidate,
    )

    if not verify:
        return {
            "scene_id": scene_id,
            "status": "generated",
            "passed": None,
            "stop_reason": "verification_skipped",
            "final_prompt": prompt,
            "tool_execution": final_candidate,
            "verification": None,
            "rounds_used": 1,
            "orchestration_decisions": [],
        }

    scene_context = state.entity_memory.get_scene_context(scene_id)
    user_constraints = orchestrator._normalize_multimodal_user_input(user_input)
    resolved = orchestrator._resolve_scene_specification(
        scene_id,
        scene_context,
        user_constraints,
    )
    scene_description = orchestrator._build_scene_descriptive_context(resolved)
    user_description = orchestrator._describe_user_constraints(user_constraints)
    style_description = orchestrator._describe_style(state.style_config or {})
    user_input.metadata["required_entity_names"] = [
        str(entity.get("name"))
        for group in ("main_characters", "supporting_characters", "objects")
        for entity in scene_context.get(group, []) or []
        if isinstance(entity, dict) and entity.get("name")
    ]
    state.current_resolved_specification = resolved
    orchestrator.last_resolved_specification = resolved
    _save_json(
        story_dir / "05_orchestrator" / scene_key / "resolved_scene_specification.json",
        resolved,
    )

    final_prompt = prompt
    final_report = orchestrator._verify(
        state,
        final_candidate,
        user_input,
        scene_id,
        resolved,
        final_prompt,
        orchestrator._round_dir(
            story_dir,
            "04_verification_results_and_editing_suggestions",
            scene_key,
            1,
        ),
    )
    decisions = []
    edit_failures = []
    candidates_used = 1

    for refinement_index in range(1, orchestrator.max_refinement_rounds + 1):
        if final_report.passed:
            break

        candidate_round = refinement_index + 1
        if tool_agent.supports_editing():
            plan = orchestrator._build_operation_plan(
                scene_context,
                user_input,
                scene_id,
                final_report,
            )
            plan_mode = "local_edit_or_regenerate"
        else:
            plan = orchestrator._build_sd_only_regeneration_plan(final_report)
            plan_mode = "full_scene_regeneration"

        if not isinstance(plan, OperationPlan) or not plan.ordered_operations:
            break

        decision = {
            "refinement_round": refinement_index,
            "candidate_round": candidate_round,
            "mode": plan_mode,
            "operation_plan": plan.to_dict(),
        }
        decisions.append(decision)
        orchestrator_dir = orchestrator._round_dir(
            story_dir,
            "05_orchestrator",
            scene_key,
            candidate_round,
        )
        _save_json(orchestrator_dir / "decision.json", decision)
        _save_text(orchestrator_dir / "system_prompt.txt", orchestrator.last_system_prompt)
        _save_text(orchestrator_dir / "user_prompt.txt", orchestrator.last_user_prompt)

        verification_feedback = orchestrator._describe_verification_feedback(final_report)
        operations = plan.ordered_operations
        if tool_agent.supports_editing():
            combined_operation = PlannedOperation(
                operation_id="combined_edit",
                step=1,
                priority=1,
                action="replace",
                target="all failed scene requirements",
                instruction=" ".join(
                    f"{index}. {orchestrator._describe_operation(operation)}"
                    for index, operation in enumerate(operations, start=1)
                ),
                target_location="multiple relevant image regions",
                preserve=list(
                    dict.fromkeys(
                        item
                        for operation in operations
                        for item in operation.preserve
                    )
                ),
                reason_for_order=(
                    "Combined verifier corrections into one image edit because "
                    "an image editor is available."
                ),
            )
            operation_prompt = orchestrator.prompt_engineer.run_edit(
                scene_description=scene_description,
                initial_prompt=final_prompt,
                operation_description=orchestrator._describe_operation(combined_operation),
                verification_feedback=verification_feedback,
                user_constraints_description=user_description,
                style_description=style_description,
            )
        elif any(operation.action == "regenerate" for operation in operations):
            combined_operation = PlannedOperation(
                operation_id="combined_regeneration",
                step=1,
                priority=1,
                action="regenerate",
                target="entire scene",
                instruction=" ".join(
                    orchestrator._describe_operation(operation)
                    for operation in operations
                ),
                target_location="entire image",
                preserve=list(
                    dict.fromkeys(
                        item
                        for operation in operations
                        for item in operation.preserve
                    )
                ),
                reason_for_order="Combined all verifier corrections into one regeneration.",
            )
            operation_prompt = orchestrator.prompt_engineer.run_regeneration(
                resolved_scene_description=scene_description,
                previous_prompt=final_prompt,
                verification_feedback=verification_feedback,
                correction_requirements=orchestrator._describe_operation(combined_operation),
                user_constraints_description=user_description,
                style_description=style_description,
            )
            final_prompt = operation_prompt
            state.current_prompt = final_prompt
        else:
            combined_operation = PlannedOperation(
                operation_id="combined_regeneration",
                step=1,
                priority=1,
                action="regenerate",
                target="entire scene",
                instruction=" ".join(
                    orchestrator._describe_operation(operation)
                    for operation in operations
                ),
                target_location="entire image",
                preserve=list(
                    dict.fromkeys(
                        item
                        for operation in operations
                        for item in operation.preserve
                    )
                ),
                reason_for_order="No image editor is available, so corrections require regeneration.",
            )
            operation_prompt = orchestrator.prompt_engineer.run_regeneration(
                resolved_scene_description=scene_description,
                previous_prompt=final_prompt,
                verification_feedback=verification_feedback,
                correction_requirements=orchestrator._describe_operation(combined_operation),
                user_constraints_description=user_description,
                style_description=style_description,
            )
            final_prompt = operation_prompt
            state.current_prompt = final_prompt

        prompt_dir = orchestrator._step_dir(
            story_dir,
            "02_prompt_engineer",
            scene_key,
            candidate_round,
            combined_operation,
        )
        orchestrator._save_prompt_outputs(prompt_dir, operation_prompt)
        tool_dir = orchestrator._step_dir(
            story_dir,
            "03_tool_adapter",
            scene_key,
            candidate_round,
            combined_operation,
        )
        try:
            next_candidate = tool_agent.run_operation(
                candidate=final_candidate,
                operation=combined_operation,
                prompt=operation_prompt,
                initial_prompt=final_prompt,
                user_input=user_input,
                style_config=state.style_config,
            )
        except Exception as exc:
            edit_error = {
                "refinement_round": refinement_index,
                "candidate_round": candidate_round,
                "operation": combined_operation.to_dict(),
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "source_image_path": _candidate_image_path(final_candidate),
            }
            decision["tool_error"] = edit_error
            edit_failures.append(edit_error)
            _save_json(tool_dir / "tool_error.json", edit_error)
            print(
                "[FromPrompts] Edit round failed; "
                f"will continue if refinement rounds remain: {type(exc).__name__}: {exc}"
            )
            continue

        final_candidate = next_candidate
        orchestrator._save_tool_outputs(tool_dir, final_candidate)

        candidates_used += 1
        final_report = orchestrator._verify(
            state,
            final_candidate,
            user_input,
            scene_id,
            resolved,
            final_prompt,
            orchestrator._round_dir(
                story_dir,
                "04_verification_results_and_editing_suggestions",
                scene_key,
                candidate_round,
            ),
        )

    passed = final_report.passed
    if passed:
        state.verified_sequence.append(final_candidate)
    else:
        state.failed_sequence.append(final_candidate)
    state.current_candidate = final_candidate
    return {
        "scene_id": scene_id,
        "status": "accepted" if passed else "stopped",
        "passed": passed,
        "stop_reason": (
            "verification_passed"
            if passed
            else "maximum_refinement_rounds_reached"
        ),
        "user_input": user_input.to_dict(),
        "resolved_scene_specification": resolved,
        "final_prompt": final_prompt,
        "tool_execution": final_candidate,
        "verification": final_report.to_dict(),
        "rounds_used": candidates_used,
        "edit_failures": edit_failures,
        "orchestration_decisions": decisions,
    }


def main() -> None:
    env_path = find_dotenv(".env", usecwd=True)
    if env_path:
        load_dotenv(env_path, override=True)
    args = parse_args()

    prompt_root_value = args.prompt_result_root or os.getenv("PROMPT_RESULT_ROOT")
    if not prompt_root_value:
        raise ValueError("Set PROMPT_RESULT_ROOT or pass --prompt-result-root.")
    prompt_root = _resolve_prompt_root(prompt_root_value)
    if not prompt_root.is_dir():
        raise NotADirectoryError(f"PROMPT_RESULT_ROOT is not a folder: {prompt_root}")

    output_root = Path(args.output_root or os.getenv("OUTPUT_ROOT", "experiment_results"))
    max_stories = (
        args.max_stories
        if args.max_stories is not None
        else int(os.getenv("MAX_STORIES", "1"))
    )
    story_start = (
        args.story_start
        if args.story_start is not None
        else int(os.getenv("STORY_START", "0"))
    )
    max_scenes = (
        args.max_scenes
        if args.max_scenes is not None
        else int(os.getenv("MAX_SCENES", "1"))
    )
    max_refinement_rounds = (
        args.max_refinement_rounds
        if args.max_refinement_rounds is not None
        else int(os.getenv("MAX_REFINEMENT_ROUNDS", "0"))
    )
    if min(max_stories, max_scenes) < 1:
        raise ValueError("MAX_STORIES and MAX_SCENES must be at least 1.")
    if story_start < 0:
        raise ValueError("STORY_START cannot be negative.")
    if max_refinement_rounds < 0:
        raise ValueError("MAX_REFINEMENT_ROUNDS cannot be negative.")

    raw_memory_root_value = args.raw_memory_root or os.getenv("RAW_MEMORY_ROOT")
    skip_verification = args.skip_verification or _bool_env("SKIP_VERIFICATION", False)
    verify = not skip_verification
    raw_memory_root = Path(raw_memory_root_value).expanduser() if raw_memory_root_value else None
    if verify and raw_memory_root is None:
        raise ValueError(
            "Verifier needs memory. Set RAW_MEMORY_ROOT or pass --skip-verification."
        )
    if raw_memory_root is not None and not raw_memory_root.is_dir():
        raise NotADirectoryError(f"RAW_MEMORY_ROOT is not a folder: {raw_memory_root}")

    prompt_agent, tool_agent, verifier_agent, orchestrator, tool_pool = _build_agents(
        max_refinement_rounds=max_refinement_rounds,
    )
    generator_name = tool_pool.default_text_to_image_tool
    style_config = _style_config()
    generation_constraints = _generation_constraints(generator_name)
    continue_on_error = args.continue_on_error or _bool_env("CONTINUE_ON_ERROR", False)
    reverify_existing_final_images = (
        args.reverify_existing_final_images
        or _bool_env("REVERIFY_EXISTING_FINAL_IMAGES", False)
    )
    repair_failed_scenes_without_edits = (
        args.repair_failed_scenes_without_edits
        or _bool_env("REPAIR_FAILED_SCENES_WITHOUT_EDITS", False)
    )

    default_run_name = f"{_safe_name(generator_name)}_from_prompts"
    run_name = os.getenv("OUTPUT_RUN_NAME", default_run_name).strip() or default_run_name
    run_dir = output_root / _safe_name(run_name)
    image_output_dir = run_dir / "images"
    final_image_dir = run_dir / "final_images"
    run_dir.mkdir(parents=True, exist_ok=True)
    _save_json(
        run_dir / "run_config.json",
        {
            "mode": "from_prompt_engineer_outputs",
            "prompt_result_root": str(prompt_root),
            "raw_memory_root": str(raw_memory_root) if raw_memory_root else "",
            "story_start": story_start,
            "max_stories": max_stories,
            "max_scenes": max_scenes,
            "max_refinement_rounds": max_refinement_rounds,
            "verification_enabled": verify,
            "continue_on_error": continue_on_error,
            "reverify_existing_final_images": reverify_existing_final_images,
            "repair_failed_scenes_without_edits": repair_failed_scenes_without_edits,
            "generator": generator_name,
            "editing_enabled": tool_pool.supports_editing(),
            "style_config": style_config,
            "generation_constraints": generation_constraints,
            "image_output_dir": str(image_output_dir),
            "final_image_dir": str(final_image_dir),
        },
    )

    all_results = []
    story_dirs = _story_dirs(prompt_root)
    selected_story_dirs = story_dirs[story_start:story_start + max_stories]
    print(
        f"[FromPrompts] Selected stories {story_start} to "
        f"{story_start + len(selected_story_dirs) - 1} "
        f"from {len(story_dirs)} total stories."
    )

    for prompt_story_dir in selected_story_dirs:
        story_name = _safe_name(prompt_story_dir.name)
        story_dir = run_dir / story_name
        story_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n========== STORY: {story_name} ==========")

        memory = None
        memory_path = None
        memory_sanitizer_report: Dict[str, Any] = {"removed_orphan_entities": []}
        if verify:
            memory, memory_path, memory_sanitizer_report = _load_existing_memory(
                raw_memory_root,
                prompt_story_dir.name,
            )
            if memory_sanitizer_report.get("removed_orphan_entities"):
                print(
                    "[MemorySanitizer] Removed orphan scene-matrix entities: "
                    f"{len(memory_sanitizer_report['removed_orphan_entities'])}"
                )
            _save_json(story_dir / "01_memory_architect" / "loaded_memory_path.json", {"path": str(memory_path)})
            _save_json(
                story_dir / "01_memory_architect" / "memory_sanitizer_report.json",
                memory_sanitizer_report,
            )
            _save_json(story_dir / "01_memory_architect" / "entity_memory.json", memory.to_dict())

        state = SessionState(
            story_id=prompt_story_dir.name,
            story="",
            entity_memory=memory,
            style_config=dict(style_config),
        )
        story_result = {
            "story": story_name,
            "story_id": prompt_story_dir.name,
            "prompt_source_dir": str(prompt_story_dir),
            "memory_source": str(memory_path) if memory_path else "",
            "memory_sanitizer_report": memory_sanitizer_report,
            "scenes": [],
        }

        scene_files = _scene_prompt_files(prompt_story_dir)[:max_scenes]
        if not scene_files:
            story_result["status"] = "no_scene_prompts"
            all_results.append(story_result)
            _save_json(story_dir / "story_result.json", story_result)
            _save_json(run_dir / "results.json", all_results)
            _save_completion_report(run_dir, all_results)
            continue

        for scene_file in scene_files:
            scene_id = scene_file.stem
            print(f"[FromPrompts] {story_name} / {scene_id}")
            done_path = _scene_done_path(run_dir, story_name, scene_id)
            existing_final_path = _final_image_path(final_image_dir, story_name, scene_id)
            failed_without_edits = (
                repair_failed_scenes_without_edits
                and _scene_verification_failed(done_path)
                and _scene_edits_empty(image_output_dir, story_name, scene_id)
            )
            if existing_final_path is not None and not reverify_existing_final_images and not failed_without_edits:
                if done_path.exists():
                    scene_result = _load_json(done_path)
                else:
                    scene_result = {
                        "scene_id": scene_id,
                        "status": "completed_from_existing_final_image",
                    }
                scene_result["skipped_existing_completed_scene"] = True
                scene_result["final_image_path"] = str(existing_final_path)
                print(f"[FromPrompts] Skip completed scene: {story_name} / {scene_id}")
                story_result["scenes"].append(scene_result)
                _save_json(story_dir / "story_result.json", story_result)
                _save_json(run_dir / "results.json", all_results + [story_result])
                _save_completion_report(run_dir, all_results + [story_result])
                continue
            elif failed_without_edits:
                print(
                    "[FromPrompts] Previous verification failed and edits are empty; "
                    "repair from existing image with verification/edit rounds."
                )
            elif existing_final_path is not None:
                print(
                    "[FromPrompts] Existing final image found; reverify and refine from it: "
                    f"{existing_final_path}"
                )
            elif done_path.exists():
                print(
                    "[FromPrompts] Existing scene_done found but final image is missing; "
                    f"resume scene: {story_name} / {scene_id}"
                )
            try:
                prompt = scene_file.read_text(encoding="utf-8").strip()
                if not prompt:
                    raise ValueError(f"Empty prompt file: {scene_file}")
                _save_text(story_dir / "input_prompts" / f"{scene_id}.txt", prompt)
                resume_image_path = existing_final_path or _find_existing_scene_image(
                    image_output_dir,
                    story_name,
                    scene_id,
                )
                if resume_image_path is not None:
                    print(
                        "[FromPrompts] Reuse existing image for verification: "
                        f"{resume_image_path}"
                    )
                scene_result = _run_scene(
                    story_dir=story_dir,
                    story_name=story_name,
                    scene_id=scene_id,
                    prompt=prompt,
                    state=state,
                    tool_agent=tool_agent,
                    orchestrator=orchestrator,
                    generation_constraints=generation_constraints,
                    image_output_dir=image_output_dir,
                    verify=verify,
                    resume_image_path=resume_image_path,
                )
                scene_result["final_image_path"] = _export_final_image(
                    final_image_dir,
                    story_name,
                    scene_id,
                    scene_result,
                )
                if not scene_result["final_image_path"]:
                    fallback_image = _find_existing_scene_image(
                        image_output_dir,
                        story_name,
                        scene_id,
                    )
                    scene_result["final_image_path"] = _export_image_path_as_final(
                        final_image_dir,
                        story_name,
                        scene_id,
                        fallback_image,
                    )
                    if scene_result["final_image_path"]:
                        scene_result["final_image_fallback_used"] = True
                story_result["scenes"].append(scene_result)
                _save_json(done_path, scene_result)
                _save_json(story_dir / "story_result.json", story_result)
                _save_json(run_dir / "results.json", all_results + [story_result])
                _save_completion_report(run_dir, all_results + [story_result])
            except Exception as exc:
                fallback_image = _find_existing_scene_image(
                    image_output_dir,
                    story_name,
                    scene_id,
                )
                fallback_final_path = _export_image_path_as_final(
                    final_image_dir,
                    story_name,
                    scene_id,
                    fallback_image,
                )
                error = {
                    "scene_id": scene_id,
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "final_image_path": fallback_final_path,
                    "final_image_fallback_used": bool(fallback_final_path),
                    "fallback_source_image_path": str(fallback_image) if fallback_image else "",
                }
                story_result["scenes"].append(error)
                _save_json(story_dir / "errors" / f"{scene_id}.json", error)
                if fallback_final_path:
                    _save_json(done_path, error)
                _save_json(story_dir / "story_result.json", story_result)
                _save_json(run_dir / "results.json", all_results + [story_result])
                _save_completion_report(run_dir, all_results + [story_result])
                if not continue_on_error:
                    raise

        story_result["status"] = "completed"
        all_results.append(story_result)
        _save_json(story_dir / "story_result.json", story_result)
        _save_json(run_dir / "results.json", all_results)
        _save_completion_report(run_dir, all_results)

    print("\n========== FINISHED ==========")
    print(run_dir)


if __name__ == "__main__":
    main()
