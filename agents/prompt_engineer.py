from __future__ import annotations

"""Generation, editing, and regeneration prompt construction.

Paper mapping: this module implements the Prompt Engineer. The natural-language
scene description produced by the orchestrator remains authoritative; this
agent converts it into the input language required by generation or refinement.
"""

from typing import Any, Dict

from agents.prompts.prompt_loader import load_prompt
from framework.base import BaseAgent
from models.llm_client import LLMClient


class PromptEngineer(BaseAgent):
    """Convert descriptive scene context into generation or editing language."""

    def __init__(self, name: str, llm_client: LLMClient):
        super().__init__(name)
        self.llm_client = llm_client
        self.last_system_prompt = ""
        self.last_user_prompt = ""
        self.last_output_prompt = ""
        self.last_scene_description = ""
        self.last_operation_description = ""
        self.last_initial_prompt = ""
        self.last_prompt_token_info: Dict[str, Any] = {}

    def run_generation(
        self,
        scene_description: str,
        user_constraints_description: str,
        style_description: str,
    ) -> str:
        print(f"[{self.name}] Generating initial scene prompt...")
        self.last_scene_description = scene_description.strip()
        self.last_operation_description = "Generate the complete target scene."
        self.last_initial_prompt = ""

        self.last_system_prompt = load_prompt("prompt_engineer", "system")
        self.last_user_prompt = load_prompt(
            "prompt_engineer",
            "generation_user",
            scene_description=self.last_scene_description,
            user_constraints=user_constraints_description.strip() or "No additional user constraints.",
            style_description=style_description.strip() or "No additional style specification.",
        )
        return self._call_llm()

    def run_edit(
        self,
        scene_description: str,
        initial_prompt: str,
        operation_description: str,
        verification_feedback: str,
        user_constraints_description: str,
        style_description: str,
    ) -> str:
        print(f"[{self.name}] Generating editing instruction...")
        self.last_scene_description = scene_description.strip()
        self.last_operation_description = operation_description.strip()
        self.last_initial_prompt = initial_prompt.strip()

        self.last_system_prompt = load_prompt("prompt_engineer", "system")
        self.last_user_prompt = load_prompt(
            "prompt_engineer",
            "editing_user",
            scene_description=self.last_scene_description,
            initial_prompt=self.last_initial_prompt,
            operation_description=self.last_operation_description,
            verification_feedback=verification_feedback.strip() or "No additional verifier explanation.",
            user_constraints=user_constraints_description.strip() or "No additional user constraints.",
            style_description=style_description.strip() or "Preserve the existing visual style.",
        )
        return self._call_llm()

    def run_regeneration(
        self,
        resolved_scene_description: str,
        previous_prompt: str,
        verification_feedback: str,
        correction_requirements: str,
        user_constraints_description: str,
        style_description: str,
    ) -> str:
        """Rewrite the complete prompt for text-to-image regeneration."""
        print(f"[{self.name}] Revising complete scene prompt...")
        self.last_scene_description = resolved_scene_description.strip()
        self.last_operation_description = correction_requirements.strip()
        self.last_initial_prompt = previous_prompt.strip()
        self.last_system_prompt = load_prompt("prompt_engineer", "system")
        self.last_user_prompt = load_prompt(
            "prompt_engineer",
            "regeneration_user",
            scene_description=self.last_scene_description,
            previous_prompt=self.last_initial_prompt,
            verification_feedback=verification_feedback.strip(),
            correction_requirements=self.last_operation_description,
            user_constraints=user_constraints_description.strip()
            or "No additional user constraints.",
            style_description=style_description.strip()
            or "No additional style specification.",
        )
        return self._call_llm()

    # Backward-compatible entry point for older callers.
    def run(
        self,
        scene_context: Dict[str, Any] | None = None,
        operation: Dict[str, Any] | None = None,
        user_constraints: Dict[str, Any] | None = None,
        style_config: Dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> str:
        scene_description = str(kwargs.get("scene_description", "")).strip()
        if not scene_description:
            scene_description = str(scene_context or {})
        action = str((operation or {}).get("action", "generate")).lower()
        if action in {"generate", "regenerate"}:
            return self.run_generation(
                scene_description=scene_description,
                user_constraints_description=str(user_constraints or {}),
                style_description=str(style_config or {}),
            )
        return self.run_edit(
            scene_description=scene_description,
            initial_prompt=str(kwargs.get("initial_prompt", "")),
            operation_description=str(operation or {}),
            verification_feedback=str(kwargs.get("verification_feedback", "")),
            user_constraints_description=str(user_constraints or {}),
            style_description=str(style_config or {}),
        )

    def _call_llm(self) -> str:
        prompt = str(
            self.llm_client.chat(
                self.last_system_prompt,
                self.last_user_prompt,
                temperature=0.2,
            )
        ).strip()
        if not prompt:
            raise ValueError("PromptEngineer returned an empty prompt.")

        self.last_output_prompt = prompt
        self.last_prompt_token_info = {
            "tokenizer_checked": False,
            "word_count_estimate": len(prompt.split()),
            "note": (
                "Prompt Engineer writes natural-language instructions only. "
                "Tool-specific length validation is performed by Tool Adapter."
            ),
        }
        return prompt
