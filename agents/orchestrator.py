from __future__ import annotations

"""Scene-level orchestration and verifier-guided refinement.

Paper mapping: this module implements the MLLM Orchestrator. For each scene it
retrieves the relevant memory, resolves user constraints, requests an initial
candidate, invokes the Scene Verifier, and coordinates at most the configured
number of editing or regeneration rounds.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from agents.prompts.prompt_loader import load_prompt
from framework.base import BaseAgent
from framework.message import (
    ALLOWED_EDIT_ACTIONS,
    OperationPlan,
    PlannedOperation,
    VerificationReport,
)
from framework.state import SessionState
from framework.user_input import UserInput
from models.mllm_client import MLLMClient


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


@dataclass
class SceneResult:
    scene_id: str
    status: str
    passed: bool
    stop_reason: str
    user_input: Dict[str, Any]
    resolved_scene_specification: Dict[str, Any]
    final_prompt: str
    tool_execution: Dict[str, Any]
    verification: Dict[str, Any]
    rounds_used: int
    orchestration_decisions: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "status": self.status,
            "passed": self.passed,
            "stop_reason": self.stop_reason,
            "user_input": self.user_input,
            "resolved_scene_specification": self.resolved_scene_specification,
            "final_prompt": self.final_prompt,
            "tool_execution": self.tool_execution,
            "verification": self.verification,
            "rounds_used": self.rounds_used,
            "orchestration_decisions": self.orchestration_decisions,
        }


class MLLMOrchestrator(BaseAgent):
    """Resolve scene intent and coordinate generation, verification, and repair."""

    def __init__(
        self,
        name: str,
        mllm_client: MLLMClient,
        prompt_engineer,
        tool_adapter,
        scene_verifier,
        max_refinement_rounds: int = 1,
    ):
        super().__init__(name)
        self.mllm_client = mllm_client
        self.prompt_engineer = prompt_engineer
        self.tool_adapter = tool_adapter
        self.scene_verifier = scene_verifier
        self.max_refinement_rounds = max(0, max_refinement_rounds)
        self.last_system_prompt = ""
        self.last_user_prompt = ""
        self.last_scene_context: Dict[str, Any] = {}
        self.last_user_constraints: Dict[str, Any] = {}
        self.last_resolved_specification: Dict[str, Any] = {}
        self.last_scene_description = ""
        self.last_user_constraints_description = ""
        self.last_style_description = ""

    def run_scene(
        self,
        state: SessionState,
        user_input: UserInput,
        scene_id: str,
        story_dir: Optional[Path] = None,
    ) -> SceneResult:
        if state.entity_memory is None:
            raise ValueError("Orchestrator requires state.entity_memory.")

        scene_context = state.entity_memory.get_scene_context(scene_id)
        user_constraints = self._normalize_multimodal_user_input(user_input)
        resolved = self._resolve_scene_specification(
            scene_id,
            scene_context,
            user_constraints,
        )
        scene_description = self._build_scene_descriptive_context(resolved)
        user_description = self._describe_user_constraints(user_constraints)
        style_description = self._describe_style(state.style_config or {})

        self.last_scene_context = scene_context
        self.last_user_constraints = user_constraints
        self.last_resolved_specification = resolved
        self.last_scene_description = scene_description
        self.last_user_constraints_description = user_description
        self.last_style_description = style_description
        state.current_resolved_specification = resolved
        state.log("resolved_scene_specification", resolved)
        user_input.metadata["required_entity_names"] = [
            str(entity.get("name"))
            for group in ("main_characters", "supporting_characters", "objects")
            for entity in scene_context.get(group, []) or []
            if isinstance(entity, dict) and entity.get("name")
        ]

        base_dir = Path(story_dir) if story_dir is not None else None
        scene_key = _safe_name(scene_id)
        decisions: List[Dict[str, Any]] = []

        if base_dir:
            root = base_dir / "05_orchestrator" / scene_key
            _save_json(root / "normalized_user_input.json", user_constraints)
            _save_json(root / "resolved_scene_specification.json", resolved)

        final_prompt = self.prompt_engineer.run_generation(
            scene_description=scene_description,
            user_constraints_description=user_description,
            style_description=style_description,
        )
        state.current_prompt = final_prompt
        self._save_prompt_outputs(
            self._round_dir(base_dir, "02_prompt_engineer", scene_key, 1),
            final_prompt,
        )

        final_candidate = self.tool_adapter.run_generation(
            prompt=final_prompt,
            user_input=user_input,
            style_config=state.style_config,
        )
        self._save_tool_outputs(
            self._round_dir(base_dir, "03_tool_adapter", scene_key, 1),
            final_candidate,
        )
        final_report = self._verify(
            state,
            final_candidate,
            user_input,
            scene_id,
            resolved,
            final_prompt,
            self._round_dir(
                base_dir,
                "04_verification_results_and_editing_suggestions",
                scene_key,
                1,
            ),
        )
        candidates_used = 1

        for refinement_index in range(1, self.max_refinement_rounds + 1):
            if final_report.passed:
                break

            candidate_round = refinement_index + 1
            print(
                f"[{self.name}] Refinement {refinement_index}/"
                f"{self.max_refinement_rounds}"
            )
            if self.tool_adapter.supports_editing():
                plan = self._build_operation_plan(
                    scene_context,
                    user_input,
                    scene_id,
                    final_report,
                )
                plan_mode = "local_edit_or_regenerate"
            else:
                plan = self._build_sd_only_regeneration_plan(final_report)
                plan_mode = "sd_only_regeneration"

            decision = {
                "refinement_round": refinement_index,
                "candidate_round": candidate_round,
                "mode": plan_mode,
                "operation_plan": plan.to_dict(),
            }
            decisions.append(decision)
            orchestrator_dir = self._round_dir(
                base_dir,
                "05_orchestrator",
                scene_key,
                candidate_round,
            )
            if orchestrator_dir:
                _save_json(orchestrator_dir / "decision.json", decision)
                _save_text(
                    orchestrator_dir / "system_prompt.txt",
                    self.last_system_prompt,
                )
                _save_text(
                    orchestrator_dir / "user_prompt.txt",
                    self.last_user_prompt,
                )

            if not plan.ordered_operations:
                break

            verification_feedback = self._describe_verification_feedback(
                final_report
            )
            operations = plan.ordered_operations
            if self.tool_adapter.supports_editing():
                combined_operation = PlannedOperation(
                    operation_id="combined_edit",
                    step=1,
                    priority=1,
                    action="replace",
                    target="all failed scene requirements",
                    instruction=" ".join(
                        f"{index}. {self._describe_operation(operation)}"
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
                operation_prompt = self.prompt_engineer.run_edit(
                    scene_description=scene_description,
                    initial_prompt=final_prompt,
                    operation_description=self._describe_operation(combined_operation),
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
                        self._describe_operation(operation)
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
                operation_prompt = self.prompt_engineer.run_regeneration(
                    resolved_scene_description=scene_description,
                    previous_prompt=final_prompt,
                    verification_feedback=verification_feedback,
                    correction_requirements=self._describe_operation(combined_operation),
                    user_constraints_description=user_description,
                    style_description=style_description,
                )
                # A regenerated prompt becomes the new authoritative prompt.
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
                        self._describe_operation(operation)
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
                operation_prompt = self.prompt_engineer.run_regeneration(
                    resolved_scene_description=scene_description,
                    previous_prompt=final_prompt,
                    verification_feedback=verification_feedback,
                    correction_requirements=self._describe_operation(combined_operation),
                    user_constraints_description=user_description,
                    style_description=style_description,
                )
                final_prompt = operation_prompt
                state.current_prompt = final_prompt

            prompt_dir = self._step_dir(
                base_dir,
                "02_prompt_engineer",
                scene_key,
                candidate_round,
                combined_operation,
            )
            self._save_prompt_outputs(prompt_dir, operation_prompt)

            final_candidate = self.tool_adapter.run_operation(
                candidate=final_candidate,
                operation=combined_operation,
                prompt=operation_prompt,
                initial_prompt=final_prompt,
                user_input=user_input,
                style_config=state.style_config,
            )
            self._save_tool_outputs(
                self._step_dir(
                    base_dir,
                    "03_tool_adapter",
                    scene_key,
                    candidate_round,
                    combined_operation,
                ),
                final_candidate,
            )

            candidates_used += 1
            final_report = self._verify(
                state,
                final_candidate,
                user_input,
                scene_id,
                resolved,
                final_prompt,
                self._round_dir(
                    base_dir,
                    "04_verification_results_and_editing_suggestions",
                    scene_key,
                    candidate_round,
                ),
            )

        passed = final_report.passed
        status = "accepted" if passed else "stopped"
        stop_reason = (
            "verification_passed"
            if passed
            else "maximum_refinement_rounds_reached"
        )
        if passed:
            state.verified_sequence.append(final_candidate)
        else:
            state.failed_sequence.append(final_candidate)
        state.current_candidate = final_candidate

        result = SceneResult(
            scene_id=scene_id,
            status=status,
            passed=passed,
            stop_reason=stop_reason,
            user_input=user_input.to_dict(),
            resolved_scene_specification=resolved,
            final_prompt=final_prompt,
            tool_execution=final_candidate,
            verification=final_report.to_dict(),
            rounds_used=candidates_used,
            orchestration_decisions=decisions,
        )
        if base_dir:
            _save_json(
                base_dir
                / "05_orchestrator"
                / scene_key
                / "final_result.json",
                result.to_dict(),
            )
        return result

    def _verify(
        self,
        state: SessionState,
        candidate: Dict[str, Any],
        user_input: UserInput,
        scene_id: str,
        resolved: Dict[str, Any],
        prompt: str,
        directory: Optional[Path],
    ) -> VerificationReport:
        report = self.scene_verifier.run(
            state,
            candidate,
            user_input,
            scene_id,
            resolved_scene_specification=resolved,
            authoritative_prompt=prompt,
        )
        self._save_verifier_outputs(directory, report)
        return report

    @staticmethod
    def _resolve_scene_specification(
        scene_id: str,
        scene_context: Dict[str, Any],
        user_constraints: Dict[str, Any],
    ) -> Dict[str, Any]:
        text = str(user_constraints.get("text_instruction", "")).strip()
        accepted_overrides = []
        if text:
            accepted_overrides.append(
                {
                    "scope": str(
                        user_constraints.get("metadata", {}).get(
                            "override_scope",
                            "scene",
                        )
                    ),
                    "instruction": text,
                    "source": "user",
                }
            )

        preserve = []
        for group in ("main_characters", "supporting_characters", "objects"):
            for entity in scene_context.get(group, []) or []:
                if isinstance(entity, dict) and entity.get("name"):
                    preserve.append(
                        f"canonical identity of {entity['name']}"
                    )
        preserve.extend(scene_context.get("must_keep_consistent", []) or [])

        return {
            "scene_id": scene_id,
            "scene_context": scene_context,
            "accepted_user_overrides": accepted_overrides,
            "reference_images": user_constraints.get("images", []),
            "spatial_constraints": user_constraints.get(
                "spatial_constraints",
                {},
            ),
            "generation_constraints": user_constraints.get(
                "generation_constraints",
                {},
            ),
            "preserve_constraints": list(dict.fromkeys(preserve)),
        }

    def _build_operation_plan(
        self,
        scene_context: Dict[str, Any],
        user_input: UserInput,
        scene_id: str,
        report: VerificationReport,
    ) -> OperationPlan:
        if report.passed:
            return OperationPlan(goal="accept_scene", ordered_operations=[])
        self.last_system_prompt = load_prompt("orchestrator", "system")
        self.last_user_prompt = load_prompt(
            "orchestrator",
            "user",
            scene_id=scene_id,
            user_input=json.dumps(
                self._normalize_multimodal_user_input(user_input),
                ensure_ascii=False,
                indent=2,
            ),
            scene_context=json.dumps(
                scene_context,
                ensure_ascii=False,
                indent=2,
            ),
            previous_verification=json.dumps(
                report.to_dict(),
                ensure_ascii=False,
                indent=2,
            ),
        )
        raw_plan = self.mllm_client.chat_json(
            self.last_system_prompt,
            self.last_user_prompt,
            image_paths=self._input_image_paths(user_input),
            temperature=0.1,
        )
        if not isinstance(raw_plan, dict):
            raise TypeError("Orchestrator expected a JSON object.")
        return self._parse_operation_plan(raw_plan, report)

    @staticmethod
    def _build_sd_only_regeneration_plan(
        report: VerificationReport,
    ) -> OperationPlan:
        corrections = []
        preserve = []
        for operation in report.editing_suggestion.operations:
            instruction = operation.instruction.strip() or operation.reason.strip()
            if instruction:
                corrections.append(
                    f"{operation.action.upper()} {operation.target}: {instruction}"
                )
            preserve.extend(operation.preserve)
        if not corrections:
            corrections.extend(report.feedback)
        instruction = (
            "Regenerate the complete scene and satisfy these corrections: "
            + " ".join(corrections)
        ).strip()
        return OperationPlan(
            goal="regenerate_failed_scene_without_editor",
            ordered_operations=[
                PlannedOperation(
                    operation_id="regenerate_all_failures",
                    step=1,
                    priority=1,
                    action="regenerate",
                    target="entire scene",
                    instruction=instruction,
                    target_location="entire image",
                    preserve=list(dict.fromkeys(preserve)),
                    reason_for_order=(
                        "No image editor is configured; all localized failures "
                        "must be corrected through full-scene regeneration."
                    ),
                )
            ],
        )

    @staticmethod
    def _parse_operation_plan(
        data: Dict[str, Any],
        report: VerificationReport,
    ) -> OperationPlan:
        sources = {
            operation.operation_id: operation
            for operation in report.editing_suggestion.operations
        }
        planned: List[PlannedOperation] = []
        used_ids = set()
        raw_operations = data.get("ordered_operations", [])
        if not isinstance(raw_operations, list):
            raw_operations = []
        for index, item in enumerate(raw_operations, start=1):
            if not isinstance(item, dict):
                continue
            operation_id = str(item.get("operation_id", "")).strip()
            source = sources.get(operation_id)
            if source is None or operation_id in used_ids:
                continue
            used_ids.add(operation_id)
            action = str(item.get("action", source.action)).strip().lower()
            if action not in ALLOWED_EDIT_ACTIONS or action != source.action:
                action = source.action
            try:
                priority = max(1, int(item.get("priority", index)))
            except (TypeError, ValueError):
                priority = index
            planned.append(
                PlannedOperation(
                    operation_id=operation_id,
                    step=index,
                    priority=priority,
                    action=action,
                    target=source.target,
                    instruction=source.instruction,
                    target_location=source.target_location,
                    preserve=list(source.preserve),
                    reason_for_order=str(item.get("reason_for_order", "")),
                )
            )

        for source in report.editing_suggestion.operations:
            if source.operation_id in used_ids:
                continue
            planned.append(
                PlannedOperation(
                    operation_id=source.operation_id,
                    step=len(planned) + 1,
                    priority=len(planned) + 1,
                    action=source.action,
                    target=source.target,
                    instruction=source.instruction,
                    target_location=source.target_location,
                    preserve=list(source.preserve),
                    reason_for_order=(
                        "Appended because the generated plan omitted a "
                        "verifier-required operation."
                    ),
                )
            )
        planned.sort(key=lambda item: (item.priority, item.step))
        for step, operation in enumerate(planned, start=1):
            operation.step = step
        return OperationPlan(
            goal=str(data.get("goal", "repair_scene")),
            ordered_operations=planned,
        )

    @staticmethod
    def _normalize_multimodal_user_input(
        user_input: UserInput,
    ) -> Dict[str, Any]:
        images = []
        if user_input.image_path:
            images.append(
                {
                    "path": user_input.image_path,
                    "purpose": "source_image",
                }
            )
        if user_input.reference_image_path:
            images.append(
                {
                    "path": user_input.reference_image_path,
                    "purpose": "identity_reference",
                }
            )
        for item in user_input.reference_images:
            if not isinstance(item, dict) or not item.get("path"):
                continue
            images.append(
                {
                    "path": str(item["path"]),
                    "purpose": str(item.get("purpose", "reference")),
                    "target_entity": str(item.get("target_entity", "")),
                }
            )
        return {
            "text_instruction": user_input.text,
            "images": images,
            "spatial_constraints": dict(user_input.spatial_constraints),
            "generation_constraints": dict(user_input.generation_constraints),
            "legacy_layout_path": user_input.layout_path,
            "refinement_note": user_input.refinement_note,
            "metadata": dict(user_input.metadata),
        }

    @staticmethod
    def _flatten(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, dict):
            return ", ".join(
                text
                for text in (
                    MLLMOrchestrator._flatten(item)
                    for item in value.values()
                )
                if text
            )
        if isinstance(value, (list, tuple, set)):
            return ", ".join(
                text
                for text in (
                    MLLMOrchestrator._flatten(item) for item in value
                )
                if text
            )
        return str(value).strip()

    @classmethod
    def _describe_character(cls, card: Dict[str, Any]) -> str:
        name = str(card.get("name", "the character")).strip()
        semantic = str(card.get("semantic_description", "")).strip()
        appearance = cls._flatten(card.get("appearance"))
        clothing = cls._flatten(card.get("clothing"))
        action = str(card.get("current_action", "")).strip()
        identity = semantic or ", ".join(
            item for item in (appearance, clothing) if item
        )
        sentence = f"{name}, {identity}" if identity else name
        if action:
            sentence += f", is {action.rstrip('.')}"
        return sentence.rstrip() + "."

    @classmethod
    def _describe_object(cls, card: Dict[str, Any]) -> str:
        name = str(card.get("name", "the object")).strip()
        semantic = str(card.get("semantic_description", "")).strip()
        category = str(card.get("category", "")).strip()
        appearance = cls._flatten(card.get("appearance"))
        state = str(card.get("current_action_or_state", "")).strip()
        identity = semantic or ", ".join(
            item for item in (category, appearance) if item
        )
        sentence = f"{name}, {identity}" if identity else name
        if state:
            sentence += f", is {state.rstrip('.')}"
        return sentence.rstrip() + "."

    @classmethod
    def _build_scene_descriptive_context(
        cls,
        resolved: Dict[str, Any],
    ) -> str:
        context = resolved.get("scene_context", {})
        scene = context.get("scene", {}) or {}
        environment = context.get("environment", {}) or {}
        lines = []
        description = str(scene.get("description", "")).strip()
        if description:
            lines.append(description.rstrip(".") + ".")
        event = str(scene.get("main_event", "")).strip()
        if event:
            lines.append(f"Visible event: {event.rstrip('.')}.")
        focus = str(scene.get("visual_focus", "")).strip()
        if focus:
            lines.append(f"Visual focus: {focus.rstrip('.')}.")

        mains = context.get("main_characters", []) or []
        supports = context.get("supporting_characters", []) or []
        objects = context.get("objects", []) or []
        if mains:
            lines.append(
                "Main characters: "
                + " ".join(
                    cls._describe_character(item)
                    for item in mains
                    if isinstance(item, dict)
                )
            )
        if supports:
            lines.append(
                "Supporting characters: "
                + " ".join(
                    cls._describe_character(item)
                    for item in supports
                    if isinstance(item, dict)
                )
            )
        if objects:
            lines.append(
                "Required objects: "
                + " ".join(
                    cls._describe_object(item)
                    for item in objects
                    if isinstance(item, dict)
                )
            )

        env_text = "; ".join(
            f"{key}: {cls._flatten(value)}"
            for key, value in environment.items()
            if cls._flatten(value)
        )
        if env_text:
            lines.append("Environment: " + env_text + ".")
        spatial = str(context.get("spatial_layout", "")).strip()
        if spatial:
            lines.append("Spatial layout: " + spatial.rstrip(".") + ".")
        relations = context.get("entity_relations", []) or []
        relation_text = [
            str(item.get("description", "")).strip()
            for item in relations
            if isinstance(item, dict) and item.get("description")
        ]
        if relation_text:
            lines.append("Visible relations: " + " ".join(relation_text))
        overrides = resolved.get("accepted_user_overrides", []) or []
        if overrides:
            lines.append(
                "Accepted scene overrides: "
                + " ".join(
                    str(item.get("instruction", "")).strip()
                    for item in overrides
                    if isinstance(item, dict)
                )
            )
        return "\n\n".join(line for line in lines if line.strip())

    @staticmethod
    def _describe_user_constraints(constraints: Dict[str, Any]) -> str:
        lines = []
        text = str(constraints.get("text_instruction", "")).strip()
        if text:
            lines.append(text)
        for item in constraints.get("images", []) or []:
            purpose = item.get("purpose", "reference")
            target = item.get("target_entity", "")
            suffix = f" for {target}" if target else ""
            lines.append(f"Use the supplied {purpose}{suffix}.")
        spatial = constraints.get("spatial_constraints", {}) or {}
        if spatial:
            lines.append("Spatial constraints: " + json.dumps(spatial))
        note = str(constraints.get("refinement_note", "")).strip()
        if note:
            lines.append(note)
        return " ".join(lines) or "No additional user override."

    @staticmethod
    def _describe_style(style_config: Dict[str, Any]) -> str:
        return str(style_config.get("positive_prompt", "")).strip()

    @staticmethod
    def _describe_operation(operation: PlannedOperation) -> str:
        preserve = ", ".join(operation.preserve) or "all correct content"
        return (
            f"Action: {operation.action}. Target: {operation.target}. "
            f"Required change: {operation.instruction.rstrip('.')}. "
            f"Target location: {operation.target_location}. "
            f"Preserve: {preserve}."
        )

    @staticmethod
    def _describe_verification_feedback(
        report: VerificationReport,
    ) -> str:
        messages = [report.summary.strip()] if report.summary.strip() else []
        messages.extend(
            item.message
            for item in report.aspects.values()
            if not item.passed and item.message
        )
        return " ".join(messages)

    def _save_prompt_outputs(
        self,
        directory: Optional[Path],
        prompt: str,
    ) -> None:
        if directory is None:
            return
        _save_json(
            directory / "resolved_scene_specification.json",
            self.last_resolved_specification,
        )
        _save_text(
            directory / "scene_descriptive_context.txt",
            self.prompt_engineer.last_scene_description,
        )
        _save_text(
            directory / "operation_description.txt",
            self.prompt_engineer.last_operation_description,
        )
        _save_text(
            directory / "previous_prompt_reference.txt",
            self.prompt_engineer.last_initial_prompt,
        )
        _save_text(
            directory / "system_prompt.txt",
            self.prompt_engineer.last_system_prompt,
        )
        _save_text(
            directory / "user_prompt.txt",
            self.prompt_engineer.last_user_prompt,
        )
        _save_text(directory / "output_prompt.txt", prompt)
        _save_json(
            directory / "prompt_precheck.json",
            self.prompt_engineer.last_prompt_token_info,
        )

    def _save_tool_outputs(
        self,
        directory: Optional[Path],
        candidate: Dict[str, Any],
    ) -> None:
        if directory is None:
            return
        _save_text(
            directory / "system_prompt.txt",
            self.tool_adapter.last_system_prompt,
        )
        _save_text(
            directory / "user_prompt.txt",
            self.tool_adapter.last_user_prompt,
        )
        _save_json(
            directory / "tool_decision.json",
            self.tool_adapter.last_tool_decision,
        )
        _save_json(
            directory / "adapted_inputs.json",
            self.tool_adapter.last_adapted_inputs,
        )
        _save_json(
            directory / "input_length_info.json",
            self.tool_adapter.last_prompt_token_info,
        )
        _save_json(
            directory / "tool_result.json",
            self.tool_adapter.last_tool_result,
        )
        _save_json(directory / "candidate.json", candidate)

    def _save_verifier_outputs(
        self,
        directory: Optional[Path],
        report: VerificationReport,
    ) -> None:
        if directory is None:
            return
        _save_text(
            directory / "system_prompt.txt",
            self.scene_verifier.last_system_prompt,
        )
        _save_text(
            directory / "user_prompt.txt",
            self.scene_verifier.last_user_prompt,
        )
        _save_json(
            directory / "raw_response.json",
            self.scene_verifier.last_response,
        )
        _save_json(directory / "verification.json", report.to_dict())

    @staticmethod
    def _round_dir(
        base_dir: Optional[Path],
        component: str,
        scene_key: str,
        round_id: int,
    ) -> Optional[Path]:
        if base_dir is None:
            return None
        return base_dir / component / scene_key / f"round_{round_id:02d}"

    @classmethod
    def _step_dir(
        cls,
        base_dir: Optional[Path],
        component: str,
        scene_key: str,
        round_id: int,
        operation: PlannedOperation,
    ) -> Optional[Path]:
        root = cls._round_dir(base_dir, component, scene_key, round_id)
        if root is None:
            return None
        return (
            root
            / f"step_{operation.step:02d}_{_safe_name(operation.action)}"
        )

    @staticmethod
    def _input_image_paths(user_input: UserInput) -> List[str]:
        paths = [
            path
            for path in (
                user_input.image_path,
                user_input.reference_image_path,
            )
            if path
        ]
        paths.extend(
            str(item["path"])
            for item in user_input.reference_images
            if isinstance(item, dict) and item.get("path")
        )
        return paths
