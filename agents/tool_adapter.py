from __future__ import annotations

"""Tool selection and model-specific input adaptation.

Paper mapping: this module implements the Tool Adapter. It routes generation
and refinement operations, enforces input constraints, and prepares the exact
payload consumed by Playground v2.5 or Qwen Image Edit Plus.
"""

import json
import os
import re
from pathlib import Path
from typing import Any, Dict

from agents.prompts.prompt_loader import load_prompt
from framework.base import BaseAgent
from framework.message import PlannedOperation
from framework.user_input import UserInput
from models.llm_client import LLMClient
from tools.tool_pool import ToolPool


class ToolAdapter(BaseAgent):
    """Select a concrete tool and build every tool-specific input payload."""

    # Only CLIP-style text-to-image tools use the LLM prompt compressor.
    # qwen_image_edit_plus and analysis tools must never enter this path.
    PROMPT_COMPRESSOR_TOOLS = {
        "sd15_text_to_image",
        "playground_text_to_image",
    }

    def __init__(self, name: str, llm_client: LLMClient, tool_pool: ToolPool):
        super().__init__(name)
        self.llm_client = llm_client
        self.tool_pool = tool_pool
        self.last_system_prompt = ""
        self.last_user_prompt = ""
        self.last_tool_decision: Dict[str, Any] = {}
        self.last_tool_result: Dict[str, Any] = {}
        self.last_prompt_token_info: Dict[str, Any] = {}
        self.last_adapted_inputs: Dict[str, Any] = {}

    def run_generation(
        self,
        prompt: str,
        user_input: UserInput,
        style_config: Dict[str, Any] | None = None,
    ) -> dict:
        tool_name = self.tool_pool.default_text_to_image_tool
        adapted_inputs, length_info = self._adapt_inputs(
            tool_name=tool_name,
            prompt=prompt,
            initial_prompt="",
            user_input=user_input,
            style_config=style_config or {},
            candidate=None,
            operation=None,
        )
        result = self.tool_pool.execute_with_inputs(tool_name, adapted_inputs)
        self.last_system_prompt = "Configured initial text-to-image tool selection."
        self.last_user_prompt = prompt
        self.last_prompt_token_info = length_info
        self.last_adapted_inputs = self._serializable_inputs(adapted_inputs)
        self.last_tool_decision = {
            "tool_name": tool_name,
            "reason": "Initial scene generation requires a text-to-image tool.",
            "length_policy": length_info,
        }
        self.last_tool_result = result
        return self._candidate(tool_name, result, None)

    def supports_editing(self) -> bool:
        return self.tool_pool.supports_editing()

    # Backward-compatible alias.
    def run(self, prompt: str, user_input: UserInput, style_config=None) -> dict:
        return self.run_generation(prompt, user_input, style_config)

    def run_operation(
        self,
        candidate: dict,
        operation: PlannedOperation,
        prompt: str,
        initial_prompt: str,
        user_input: UserInput,
        style_config: Dict[str, Any] | None = None,
    ) -> dict:
        """Execute one ordered operation without changing its meaning or order."""
        self.last_system_prompt = (
            "Deterministic capability-to-tool routing in the Tool Adapter."
        )
        self.last_user_prompt = json.dumps(
            operation.to_dict(),
            ensure_ascii=False,
            indent=2,
        )
        tool_name = self._fallback_tool(operation)
        uses_generation = self.tool_pool.is_generation_tool(tool_name)
        decision = {
            "tool_name": tool_name,
            "required_capability": (
                "text_to_image" if uses_generation else "image_editing"
            ),
            "reason": (
                "No image editor is available, so the operation falls back to text-to-image regeneration."
                if uses_generation
                else "An image editor is available, so verifier corrections are applied as image editing."
            ),
        }

        adapted_inputs, length_info = self._adapt_inputs(
            tool_name=tool_name,
            prompt=prompt,
            initial_prompt=initial_prompt,
            user_input=user_input,
            style_config=style_config or {},
            candidate=candidate,
            operation=operation,
        )
        result = self.tool_pool.execute_with_inputs(tool_name, adapted_inputs)

        decision["tool_name"] = tool_name
        decision["length_policy"] = length_info
        self.last_tool_decision = decision
        self.last_prompt_token_info = length_info
        self.last_adapted_inputs = self._serializable_inputs(adapted_inputs)
        self.last_tool_result = result
        return self._candidate(tool_name, result, operation)

    def _adapt_inputs(
        self,
        tool_name: str,
        prompt: str,
        initial_prompt: str,
        user_input: UserInput,
        style_config: Dict[str, Any],
        candidate: dict | None,
        operation: PlannedOperation | None,
    ) -> tuple[Dict[str, Any], Dict[str, Any]]:
        """Single authority for tool schemas, length limits, and prompt policies."""
        if self.tool_pool.is_generation_tool(tool_name):
            if tool_name in self.PROMPT_COMPRESSOR_TOOLS:
                final_prompt, length_info = self._prepare_generation_prompt(
                    tool_name,
                    prompt,
                    required_terms=[
                        str(value)
                        for value in (user_input.metadata or {}).get(
                            "required_entity_names",
                            [],
                        )
                        if str(value).strip()
                    ],
                )
            else:
                final_prompt = prompt.strip()
                if not final_prompt:
                    raise ValueError(
                        f"Generation prompt cannot be empty for tool: {tool_name}"
                    )
                length_info = {
                    "tool_name": tool_name,
                    "tokenizer_checked": False,
                    "compressed": False,
                    "compression_policy": "not_enabled_for_this_tool",
                    "note": (
                        "The Tool Adapter applies LLM prompt compression only to "
                        "SD1.5 and Playground text-to-image tools."
                    ),
                }
            inputs = {
                "prompt": final_prompt,
                "negative_prompt": str(style_config.get("negative_prompt", "")).strip(),
                "user_input": user_input,
            }
            for key in ("width", "height", "seed"):
                value = (user_input.generation_constraints or {}).get(key)
                if value is not None:
                    inputs[key] = value
            return inputs, length_info

        if self.tool_pool.is_editing_tool(tool_name):
            image_path = self._candidate_image_path(candidate or {}) or user_input.image_path
            if not image_path:
                raise ValueError(f"Editing tool '{tool_name}' requires the current candidate image.")
            instruction = self._build_edit_tool_instruction(
                initial_prompt=initial_prompt,
                editing_prompt=prompt,
                operation=operation,
                style_config=style_config,
            )
            length_info = self._inspect_edit_instruction(tool_name, instruction)
            save_dir = self._edit_save_dir(user_input)
            inputs = {
                "instruction": instruction,
                "image_paths": [image_path],
                "image_urls": [],
                "save_dir": save_dir,
                "save_stem": self._edit_save_stem(user_input),
            }
            # A user reference is passed as a second image only when explicitly provided.
            if user_input.reference_image_path:
                inputs["image_paths"].append(user_input.reference_image_path)
            if len(inputs["image_paths"]) > 3:
                raise ValueError("qwen_image_edit_plus accepts at most three input images.")
            return inputs, length_info

        if tool_name in self.tool_pool.analysis_tools:
            return {"user_input": user_input}, {
                "tool_name": tool_name,
                "length_checked": False,
                "reason": "This analysis tool does not consume a free-form prompt.",
            }

        raise ValueError(f"No input adapter is implemented for tool: {tool_name}")

    def _prepare_generation_prompt(
        self,
        tool_name: str,
        prompt: str,
        required_terms: list[str] | None = None,
    ) -> tuple[str, Dict[str, Any]]:
        if tool_name not in self.PROMPT_COMPRESSOR_TOOLS:
            raise ValueError(
                "_prepare_generation_prompt() is reserved for SD1.5 and "
                f"Playground tools, received: {tool_name}"
            )
        original_prompt = prompt.strip()
        if not original_prompt:
            raise ValueError("Text-to-image prompt cannot be empty.")
        required_terms = required_terms or []
        current_prompt = original_prompt
        attempts = []
        for attempt in range(1, 4):
            info = self.tool_pool.inspect_generation_prompt(tool_name, current_prompt)
            attempts.append({"attempt": attempt, "prompt": current_prompt, "token_info": info})
            if not info.get("exceeds_safe_limit", False):
                current_prompt, info = self._restore_required_terms(
                    tool_name,
                    current_prompt,
                    required_terms,
                    info,
                )
                self._require_terms(current_prompt, required_terms)
                final = dict(info)
                final.update({
                    "tokenizer_checked": True,
                    "compression_policy": "selected_t2i_tokenizer",
                    "compressed": current_prompt != original_prompt,
                    "attempts": attempts,
                    "original_prompt": original_prompt,
                    "final_prompt": current_prompt,
                })
                return current_prompt, final
            compressed_prompt = self._compress_prompt(
                tool_name,
                current_prompt,
                info,
                required_terms=required_terms,
            )
            # The compressor is an optimization, not a runtime dependency.
            # If it fails or returns no shorter usable text, fall back to a
            # deterministic tokenizer-aware trim inside the Tool Adapter.
            if not compressed_prompt or compressed_prompt.strip() == current_prompt.strip():
                current_prompt, info = self._hard_trim_generation_prompt(
                    tool_name, current_prompt
                )
                current_prompt, info = self._restore_required_terms(
                    tool_name,
                    current_prompt,
                    required_terms,
                    info,
                )
                self._require_terms(current_prompt, required_terms)
                info.update({
                    "tokenizer_checked": True,
                    "compression_policy": "selected_t2i_tokenizer",
                    "compressed": current_prompt != original_prompt,
                    "compressor_fallback": True,
                    "hard_trimmed": True,
                    "attempts": attempts,
                    "original_prompt": original_prompt,
                    "final_prompt": current_prompt,
                })
                return current_prompt, info
            current_prompt = compressed_prompt

        current_prompt, info = self._hard_trim_generation_prompt(tool_name, current_prompt)
        current_prompt, info = self._restore_required_terms(
            tool_name,
            current_prompt,
            required_terms,
            info,
        )
        self._require_terms(current_prompt, required_terms)
        info.update({
            "tokenizer_checked": True,
            "compression_policy": "selected_t2i_tokenizer",
            "compressed": current_prompt != original_prompt,
            "hard_trimmed": True,
            "attempts": attempts,
            "original_prompt": original_prompt,
            "final_prompt": current_prompt,
        })
        return current_prompt, info

    @staticmethod
    def _require_terms(prompt: str, required_terms: list[str]) -> None:
        lowered = prompt.lower()
        missing = [
            term
            for term in required_terms
            if term.lower() not in lowered
        ]
        if missing:
            raise ValueError(
                "Prompt compression removed required entity names: "
                + ", ".join(missing)
                + ". Refusing to generate a semantically incomplete scene."
            )

    def _restore_required_terms(
        self,
        tool_name: str,
        prompt: str,
        required_terms: list[str],
        token_info: Dict[str, Any] | None = None,
    ) -> tuple[str, Dict[str, Any]]:
        """Append dropped entity names while staying inside the tokenizer limit."""
        clean_terms = [term.strip() for term in required_terms if str(term).strip()]
        if not clean_terms:
            return prompt, dict(token_info or {})

        lowered = prompt.lower()
        missing = [term for term in clean_terms if term.lower() not in lowered]
        info = dict(token_info or self.tool_pool.inspect_generation_prompt(tool_name, prompt))
        if not missing:
            return prompt, info

        suffix = " Required visible entities: " + ", ".join(missing) + "."
        candidate = (prompt.rstrip(" ,;:-") + suffix).strip()
        info = self.tool_pool.inspect_generation_prompt(tool_name, candidate)
        if not info.get("exceeds_safe_limit", False):
            info = dict(info)
            info["required_terms_restored"] = missing
            return candidate, info

        words = prompt.strip().split()
        while words:
            base = " ".join(words).rstrip(" ,;:-")
            candidate = (base + suffix).strip()
            info = self.tool_pool.inspect_generation_prompt(tool_name, candidate)
            if not info.get("exceeds_safe_limit", False):
                info = dict(info)
                info["required_terms_restored"] = missing
                info["trimmed_to_restore_required_terms"] = True
                return candidate, info
            words.pop()

        suffix_only = suffix.strip()
        info = self.tool_pool.inspect_generation_prompt(tool_name, suffix_only)
        if not info.get("exceeds_safe_limit", False):
            info = dict(info)
            info["required_terms_restored"] = missing
            info["trimmed_to_required_terms_only"] = True
            return suffix_only, info

        return prompt, dict(info)

    def _inspect_edit_instruction(self, tool_name: str, instruction: str) -> Dict[str, Any]:
        """Engineering guard for edit APIs whose tokenizer is not locally exposed."""
        text = instruction.strip()
        if not text:
            raise ValueError("Image-editing instruction cannot be empty.")
        max_chars = int(os.getenv("QWEN_EDIT_HARD_MAX_CHARS", "6000"))
        recommended_words = int(os.getenv("QWEN_EDIT_RECOMMENDED_MAX_WORDS", "180"))
        char_count = len(text)
        word_count = len(text.split())
        if char_count > max_chars:
            raise ValueError(
                f"Editing instruction exceeds Tool Adapter hard guard: "
                f"{char_count} > {max_chars} characters."
            )
        return {
            "tool_name": tool_name,
            "tokenizer_checked": False,
            "character_count": char_count,
            "word_count": word_count,
            "hard_max_characters": max_chars,
            "recommended_max_words": recommended_words,
            "exceeds_recommended_length": word_count > recommended_words,
            "note": (
                "The edit API tokenizer is not locally exposed; Tool Adapter applies "
                "an explicit engineering guard rather than pretending word count is token count."
            ),
        }

    def _compress_prompt(
        self,
        tool_name: str,
        prompt: str,
        token_info: Dict[str, Any],
        required_terms: list[str] | None = None,
    ) -> str:
        """Compress a generation prompt without making the pipeline fragile.

        Prompt length control belongs to the Tool Adapter, but an auxiliary LLM
        compressor must never be a single point of failure.  Empty responses,
        code fences, API errors, or non-text responses therefore return an empty
        string and let ``_prepare_generation_prompt`` use deterministic trimming.
        """
        try:
            system_prompt = load_prompt("tool_adapter", "prompt_compression_system")
            tool_policy = self._tool_specific_compression_policy(tool_name)
            required_block = ""
            clean_terms = [
                str(term).strip()
                for term in (required_terms or [])
                if str(term).strip()
            ]
            if clean_terms:
                required_block = (
                    "\n\nRequired entity names that must appear verbatim in the "
                    "compressed prompt:\n"
                    + ", ".join(clean_terms)
                )
            user_prompt = load_prompt(
                "tool_adapter",
                "prompt_compression_user",
                safe_max_tokens=token_info.get("safe_max_tokens", 70),
                recommended_min_tokens=token_info.get("recommended_min_tokens", 45),
                recommended_max_tokens=token_info.get("recommended_max_tokens", 65),
                current_token_count=token_info.get("max_count", "unknown"),
                tool_name=tool_name,
                tool_policy=tool_policy,
                required_entity_names=", ".join(clean_terms) if clean_terms else "None",
                prompt=prompt + required_block,
            )
            raw_value = self.llm_client.chat(
                system_prompt, user_prompt, temperature=0.1
            )
        except Exception as exc:
            print(
                "[Tool Adapter] Prompt compressor failed; "
                f"using deterministic token fallback: {exc}"
            )
            return ""

        value = "" if raw_value is None else str(raw_value).strip()
        if value.startswith("```") and value.endswith("```"):
            lines = value.splitlines()
            if len(lines) >= 2:
                lines = lines[1:-1]
                value = "\n".join(lines).strip()
        value = value.strip().strip('"').strip("'").strip()

        if not value:
            print(
                "[Tool Adapter] Prompt compressor returned an empty response; "
                "using deterministic token fallback."
            )
            return ""
        return value

    @staticmethod
    def _tool_specific_compression_policy(tool_name: str) -> str:
        policies = {
            "sd15_text_to_image": (
                "Stable Diffusion 1.5 has a tight CLIP prompt budget. Use compact "
                "comma-separated visual phrases. Keep concrete nouns, entity names, "
                "appearance cues, actions, spatial relations, and setting. Remove "
                "sentence-level story explanation, weak adjectives, duplicated style "
                "phrases, and abstract intent. Prefer one concise prompt over prose."
            ),
            "playground_text_to_image": (
                "Playground v2.5 can benefit from slightly richer aesthetic and "
                "composition cues, but the tokenizer budget is still strict. Preserve "
                "entity identity, visible attributes, interaction, composition, camera "
                "view, lighting, and image style. Remove backstory, non-visual logic, "
                "redundant quality tags, and repeated entity descriptions."
            ),
        }
        return policies.get(
            tool_name,
            "Preserve visual semantics required by the selected tool while reducing token count.",
        )

    def _hard_trim_generation_prompt(self, tool_name: str, prompt: str) -> tuple[str, Dict[str, Any]]:
        words = prompt.strip().split()
        if not words:
            raise ValueError("Cannot trim an empty generation prompt.")
        info = self.tool_pool.inspect_generation_prompt(tool_name, " ".join(words))
        removed = []
        while info.get("exceeds_safe_limit", False) and len(words) > 1:
            removed.append(words.pop())
            info = self.tool_pool.inspect_generation_prompt(tool_name, " ".join(words))
        if info.get("exceeds_safe_limit", False):
            raise ValueError("Generation prompt could not be reduced below the tool limit.")
        info = dict(info)
        info["hard_trim_removed_word_count"] = len(removed)
        return " ".join(words).rstrip(" ,;:-"), info

    @classmethod
    def _build_edit_tool_instruction(
        cls,
        initial_prompt: str,
        editing_prompt: str,
        operation: PlannedOperation | None,
        style_config: Dict[str, Any],
    ) -> str:
        """Build the edit API input without compressing or truncating it.

        The initial generation prompt is included as the global scene reference.
        The Prompt Engineer output remains the current local editing instruction.
        Tool Adapter only adds missing tool-level guards and avoids duplicated text.
        """
        edit_text = editing_prompt.strip()
        if not edit_text:
            raise ValueError("Editing instruction cannot be empty.")

        parts = []
        initial = initial_prompt.strip()
        if initial:
            parts.append("Original scene specification: " + initial)
        parts.append("Current editing instruction: " + edit_text)

        combined_lower = " ".join(parts).lower()
        preserve_items = []
        if operation and operation.preserve:
            preserve_items = [str(item).strip() for item in operation.preserve if str(item).strip()]
        missing_preserve = [item for item in preserve_items if item.lower() not in combined_lower]
        if missing_preserve:
            parts.append("Keep unchanged: " + ", ".join(missing_preserve) + ".")

        style = str(style_config.get("preserve_during_edit", "")).strip()
        if style and style.lower() not in " ".join(parts).lower():
            parts.append("Maintain the visual style: " + style + ".")

        if cls._needs_anatomy_guard(operation, edit_text):
            parts.append(
                "Preserve anatomically correct human structure. Use the existing left or right "
                "hand and arm specified by the instruction. Each normally depicted person must "
                "have exactly two arms and two hands. Do not create duplicated hands, arms, "
                "fingers, faces, heads, or disconnected body parts."
            )

        return "\n\n".join(part.strip() for part in parts if part.strip())

    @staticmethod
    def _needs_anatomy_guard(
        operation: PlannedOperation | None,
        instruction: str,
    ) -> bool:
        keywords = {
            "person", "character", "body", "pose", "hand", "arm", "finger",
            "face", "head", "holding", "hold", "pipe", "weapon", "revolver",
            "bag", "clothing", "sleeve", "wrist",
        }
        values = [instruction]
        if operation is not None:
            values.extend([operation.target, operation.instruction, operation.target_location])
        text = " ".join(str(value) for value in values).lower()
        return any(keyword in text for keyword in keywords)

    def _fallback_tool(self, operation: PlannedOperation) -> str:
        if self.tool_pool.editing_tools:
            return next(iter(self.tool_pool.editing_tools))
        if operation.action == "regenerate":
            return self.tool_pool.default_text_to_image_tool
        raise RuntimeError(
            f"No image editor is available for '{operation.action}'. "
            "The Orchestrator must convert local failures into regeneration."
        )

    @staticmethod
    def _candidate_image_path(candidate: dict) -> str:
        result = candidate.get("tool_result", {}) if isinstance(candidate, dict) else {}
        if isinstance(result, dict) and result.get("image_path"):
            return str(result["image_path"])
        if isinstance(candidate, dict) and candidate.get("image_path"):
            return str(candidate["image_path"])
        return ""

    @staticmethod
    def _edit_save_dir(user_input: UserInput) -> str | None:
        root = (user_input.metadata or {}).get("image_output_dir")
        if not root:
            return None
        story_name = ToolAdapter._safe_name(
            (user_input.metadata or {}).get(
                "story_folder",
                (user_input.metadata or {}).get("story_id", "story"),
            )
        )
        scene_id = ToolAdapter._safe_name(
            (user_input.metadata or {}).get("scene_id", "scene")
        )
        return str(Path(root) / story_name / scene_id / "edits")

    @staticmethod
    def _edit_save_stem(user_input: UserInput) -> str:
        metadata = user_input.metadata or {}
        story_name = ToolAdapter._safe_name(
            metadata.get("story_folder", metadata.get("story_id", "story"))
        )
        scene_id = ToolAdapter._safe_name(metadata.get("scene_id", "scene"))
        return f"{story_name}__{scene_id}__qwen_edit"

    @staticmethod
    def _safe_name(value: Any) -> str:
        text = re.sub(r'[\\/:*?"<>|]', "_", str(value or "unknown").strip())
        return re.sub(r"\s+", "_", text)[:100]

    @staticmethod
    def _serializable_inputs(inputs: Dict[str, Any]) -> Dict[str, Any]:
        result = {}
        for key, value in inputs.items():
            result[key] = value.to_dict() if isinstance(value, UserInput) else value
        return result

    @staticmethod
    def _candidate(tool_name: str, result: dict, operation: PlannedOperation | None) -> dict:
        data = {"tool_name": tool_name, "tool_result": result}
        if operation is not None:
            data["operation"] = operation.to_dict()
        return data
