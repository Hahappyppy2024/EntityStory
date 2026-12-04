from __future__ import annotations

"""Entity-aware verification of a generated scene.

Paper mapping: this module implements the Entity Consistency Verifier. It checks
main and supporting characters, recurring objects, completeness, actions,
spatial relations, text-image alignment, and overall visual quality. Failed
aspects are converted into structured correction operations.
"""

import json
from typing import Any, Dict, List

from agents.prompts.prompt_loader import load_prompt
from framework.base import BaseAgent
from framework.message import (
    ALLOWED_EDIT_ACTIONS,
    AspectResult,
    EditingOperation,
    EditingSuggestion,
    VerificationReport,
)
from framework.state import SessionState
from framework.user_input import UserInput
from models.mllm_client import MLLMClient


REQUIRED_ASPECTS = (
    "main_character_consistency",
    "supporting_character_consistency",
    "object_presence",
    "entity_completeness",
    "action_state_consistency",
    "spatial_relation_consistency",
    "image_text_alignment_quality",
    "overall_visual_quality",
)


class EntityConsistencyVerifier(BaseAgent):
    def __init__(self, name: str, mllm_client: MLLMClient):
        super().__init__(name)
        self.mllm_client = mllm_client
        self.last_system_prompt = ""
        self.last_user_prompt = ""
        self.last_response: Dict[str, Any] = {}

    def run(
        self,
        state: SessionState,
        candidate: dict,
        user_input: UserInput,
        scene_id: str,
        resolved_scene_specification: Dict[str, Any] | None = None,
        authoritative_prompt: str = "",
    ) -> VerificationReport:
        print(f"[{self.name}] Verifying {scene_id}...")

        scene_context = state.entity_memory.get_scene_context(scene_id)
        resolved_target = resolved_scene_specification or {
            "scene_context": scene_context,
            "accepted_user_overrides": [],
        }
        memory_text = json.dumps(resolved_target, ensure_ascii=False, indent=2)
        image_path = self._candidate_image_path(candidate)
        if not image_path:
            raise ValueError(f"SceneVerifier received no candidate image for {scene_id}.")

        self.last_system_prompt = load_prompt("scene_verifier", "system")
        self.last_user_prompt = load_prompt(
            "scene_verifier",
            "user",
            memory=memory_text,
            scene=user_input.text,
            scene_id=scene_id,
            authoritative_prompt=authoritative_prompt,
            image_path=image_path,
            candidate_metadata=json.dumps(candidate, ensure_ascii=False, indent=2, default=str),
            user_constraints=json.dumps(user_input.to_dict(), ensure_ascii=False, indent=2),
            style_config=json.dumps(state.style_config, ensure_ascii=False, indent=2),
        )

        print("\n===== Entity Consistency Verifier Prompt =====")
        print(self.last_system_prompt)
        print(self.last_user_prompt)
        print("===========================================\n")

        response = self.mllm_client.chat_json(
            self.last_system_prompt,
            self.last_user_prompt,
            image_paths=[image_path],
            temperature=0.1,
        )
        if not isinstance(response, dict):
            raise TypeError(
                "SceneVerifier expected MLLMClient.chat_json() to return a dict, "
                f"but received {type(response).__name__}."
            )

        self.last_response = response
        print("\n========== RAW VERIFIER RESPONSE ==========")
        print(json.dumps(response, ensure_ascii=False, indent=2))
        print("===========================================\n")
        return self._parse_result(response)

    @staticmethod
    def _memory_text(state: SessionState) -> str:
        memory = getattr(state, "entity_memory", None)
        if memory is None:
            return "{}"
        raw = getattr(memory, "raw_memory", None)
        if raw is not None:
            return raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False, indent=2, default=str)
        if hasattr(memory, "to_dict"):
            return json.dumps(memory.to_dict(), ensure_ascii=False, indent=2, default=str)
        return str(memory)

    @staticmethod
    def _candidate_image_path(candidate: dict) -> str:
        tool_result = candidate.get("tool_result", {})
        if isinstance(tool_result, dict) and tool_result.get("image_path"):
            return str(tool_result["image_path"])
        if candidate.get("image_path"):
            return str(candidate["image_path"])
        return ""

    def _parse_result(self, data: dict) -> VerificationReport:
        raw_aspects = data.get("aspects", {})
        if not isinstance(raw_aspects, dict):
            raw_aspects = {}

        aspects: Dict[str, AspectResult] = {}
        for name in REQUIRED_ASPECTS:
            value = raw_aspects.get(name, {})
            if not isinstance(value, dict):
                value = {}
            aspects[name] = AspectResult(
                name=name,
                passed=bool(value.get("passed", False)),
                message=str(value.get("message", "Aspect was not evaluated.")),
            )

        all_aspects_passed = all(item.passed for item in aspects.values())
        passed = bool(data.get("passed", False)) and all_aspects_passed

        raw_suggestion = data.get("editing_suggestion", {})
        if not isinstance(raw_suggestion, dict):
            raw_suggestion = {}
        raw_operations = raw_suggestion.get("operations", [])
        if not isinstance(raw_operations, list):
            raw_operations = []

        operations: List[EditingOperation] = []
        seen_ids = set()
        for index, item in enumerate(raw_operations, start=1):
            if not isinstance(item, dict):
                continue
            action = str(item.get("action", "")).strip().lower()
            if action not in ALLOWED_EDIT_ACTIONS:
                continue
            operation_id = str(item.get("operation_id", f"edit_{index}")).strip() or f"edit_{index}"
            if operation_id in seen_ids:
                operation_id = f"{operation_id}_{index}"
            seen_ids.add(operation_id)

            preserve = item.get("preserve", [])
            if isinstance(preserve, str):
                preserve = [preserve]
            elif not isinstance(preserve, list):
                preserve = []

            operations.append(
                EditingOperation(
                    operation_id=operation_id,
                    action=action,
                    target=str(item.get("target", "scene")),
                    reason=str(item.get("reason", "")),
                    instruction=str(item.get("instruction", "")),
                    target_location=str(item.get("target_location", "unknown")),
                    preserve=[str(value) for value in preserve],
                )
            )

        if passed:
            suggestion = EditingSuggestion(required=False, operations=[])
        else:
            if not operations:
                operations = [
                    EditingOperation(
                        operation_id="edit_fallback_regenerate",
                        action="regenerate",
                        target="entire scene",
                        reason="The candidate failed verification but no valid localized operation was returned.",
                        instruction="Regenerate the scene while satisfying all scene and entity-memory constraints.",
                        target_location="entire scene",
                        preserve=[],
                    )
                ]
            suggestion = EditingSuggestion(required=True, operations=operations)

        feedback = [item.message for item in aspects.values() if not item.passed and item.message]
        return VerificationReport(
            passed=passed,
            aspects=aspects,
            summary=str(data.get("summary", "")),
            editing_suggestion=suggestion,
            feedback=feedback,
            raw_response=data,
        )


# Backward compatibility for older imports.
SceneVerifier = EntityConsistencyVerifier
