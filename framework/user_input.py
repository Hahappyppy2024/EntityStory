from __future__ import annotations

# Shared multimodal input container used by the orchestrator and tool adapter.
# The DS-500 experiment runner leaves the optional override fields empty.

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class UserInput:
    text: str = ""
    image_path: Optional[str] = None
    reference_image_path: Optional[str] = None
    layout_path: Optional[str] = None
    reference_images: List[Dict[str, Any]] = field(default_factory=list)
    spatial_constraints: Dict[str, Any] = field(default_factory=dict)
    generation_constraints: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    refinement_note: str = ""

    def with_refinement_note(self, note: str) -> "UserInput":
        # Keep the original scene request unchanged for later logging.
        return UserInput(
            text=self.text,
            image_path=self.image_path,
            reference_image_path=self.reference_image_path,
            layout_path=self.layout_path,
            reference_images=[dict(item) for item in self.reference_images],
            spatial_constraints=dict(self.spatial_constraints),
            generation_constraints=dict(self.generation_constraints),
            metadata=dict(self.metadata),
            refinement_note=note,
        )

    def pretty(self) -> str:
        parts = [f"text={self.text}"]
        if self.image_path:
            parts.append(f"image_path={self.image_path}")
        if self.reference_image_path:
            parts.append(f"reference_image_path={self.reference_image_path}")
        if self.layout_path:
            parts.append(f"layout_path={self.layout_path}")
        if self.reference_images:
            parts.append(f"reference_images={self.reference_images}")
        if self.spatial_constraints:
            parts.append(f"spatial_constraints={self.spatial_constraints}")
        if self.generation_constraints:
            parts.append(f"generation_constraints={self.generation_constraints}")
        if self.refinement_note:
            parts.append(f"refinement_note={self.refinement_note}")
        return " | ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "image_path": self.image_path,
            "reference_image_path": self.reference_image_path,
            "layout_path": self.layout_path,
            "reference_images": self.reference_images,
            "spatial_constraints": self.spatial_constraints,
            "generation_constraints": self.generation_constraints,
            "metadata": self.metadata,
            "refinement_note": self.refinement_note,
        }
