from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


ALLOWED_EDIT_ACTIONS = {"add", "remove", "modify", "replace", "regenerate"}


@dataclass
class AspectResult:
    name: str
    passed: bool
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "message": self.message,
        }


@dataclass
class EditingOperation:
    """Unordered operation proposed by the Entity Consistency Verifier."""

    operation_id: str
    action: str
    target: str
    reason: str
    instruction: str
    target_location: str = "unknown"
    preserve: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "action": self.action,
            "target": self.target,
            "reason": self.reason,
            "instruction": self.instruction,
            "target_location": self.target_location,
            "preserve": self.preserve,
        }


@dataclass
class EditingSuggestion:
    required: bool
    operations: List[EditingOperation] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "required": self.required,
            "operations": [item.to_dict() for item in self.operations],
        }


@dataclass
class VerificationReport:
    passed: bool
    aspects: Dict[str, AspectResult] = field(default_factory=dict)
    summary: str = ""
    editing_suggestion: EditingSuggestion = field(
        default_factory=lambda: EditingSuggestion(required=False, operations=[])
    )
    feedback: List[str] = field(default_factory=list)
    raw_response: Any = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "summary": self.summary,
            "aspects": {key: value.to_dict() for key, value in self.aspects.items()},
            "editing_suggestion": self.editing_suggestion.to_dict(),
            "feedback": self.feedback,
            "raw_response": self.raw_response,
        }


@dataclass
class PlannedOperation:
    """Ordered operation produced by the Orchestrator."""

    operation_id: str
    step: int
    priority: int
    action: str
    target: str
    instruction: str
    target_location: str = "unknown"
    preserve: List[str] = field(default_factory=list)
    reason_for_order: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "step": self.step,
            "priority": self.priority,
            "action": self.action,
            "target": self.target,
            "instruction": self.instruction,
            "target_location": self.target_location,
            "preserve": self.preserve,
            "reason_for_order": self.reason_for_order,
        }


@dataclass
class OperationPlan:
    goal: str
    ordered_operations: List[PlannedOperation] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "goal": self.goal,
            "ordered_operations": [item.to_dict() for item in self.ordered_operations],
        }
