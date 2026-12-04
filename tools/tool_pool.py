from __future__ import annotations

# Central registry for generation, editing, and analysis backends. Agents use
# this registry instead of constructing tool-specific model objects directly.

import os
from typing import Any, Dict

from tools.analysis_tools.layout_parser_tool import LayoutParserTool


class ToolPool:
    """Registry and thin executor. Input construction remains in Tool Adapter."""

    def __init__(self):
        generator_alias = os.getenv("IMAGE_GENERATOR", "").strip().lower()
        configured_generator = os.getenv(
            "DEFAULT_TEXT_TO_IMAGE_TOOL",
            "playground_text_to_image",
        ).strip()
        aliases = {
            "": configured_generator,
            "sd": "sd15_text_to_image",
            "sd15": "sd15_text_to_image",
            "sd1.5": "sd15_text_to_image",
            "playground": "playground_text_to_image",
            "playground_v2.5": "playground_text_to_image",
            "playground-v2.5": "playground_text_to_image",
            "playground_v25": "playground_text_to_image",
            "playground_text_to_image": "playground_text_to_image",
            "playground_v25_text_to_image": "playground_text_to_image",
        }
        self.default_text_to_image_tool = aliases.get(
            generator_alias,
            generator_alias,
        )

        # Instantiate only the selected backend. Playground runs must not
        # require an SD model path, and SD smoke tests must not load Playground.
        if self.default_text_to_image_tool == "playground_text_to_image":
            from tools.generation_tools.text_to_image.playground_text_to_image_tool import (
                PlaygroundTextToImageTool,
            )

            selected_tool = PlaygroundTextToImageTool()
        elif self.default_text_to_image_tool == "sd15_text_to_image":
            from tools.generation_tools.text_to_image.sd15_text_to_image_tool import (
                SD15TextToImageTool,
            )

            selected_tool = SD15TextToImageTool()
        else:
            raise ValueError(
                "Configured image generator is unavailable: "
                f"{self.default_text_to_image_tool}. "
                "Supported values are playground and sd."
            )
        self.generation_tools = {
            self.default_text_to_image_tool: selected_tool
        }

        self.editing_tools: Dict[str, Any] = {}
        editor_name = os.getenv("IMAGE_EDITOR", "none").strip().lower()
        if editor_name not in {"", "none", "disabled"}:
            if editor_name in {"qwen", "qwen_image_edit_plus"}:
                from tools.editing_tools.qwen_image_edit_plus_tool import (
                    QwenImageEditPlusTool,
                )

                self.editing_tools["qwen_image_edit_plus"] = (
                    QwenImageEditPlusTool()
                )
            else:
                raise ValueError(f"Unknown IMAGE_EDITOR: {editor_name}")
        self.analysis_tools = {"layout_parser": LayoutParserTool()}

    def list_tool_descriptions(self):
        descriptions = [
            f"{name}: text-to-image generation"
            for name in self.generation_tools
        ]
        descriptions.extend(
            f"{name}: image editing" for name in self.editing_tools
        )
        descriptions.extend(
            f"{name}: input analysis" for name in self.analysis_tools
        )
        return descriptions

    def supports_editing(self) -> bool:
        return bool(self.editing_tools)

    def all_tool_names(self) -> set[str]:
        return set(self.generation_tools) | set(self.editing_tools) | set(self.analysis_tools)

    def is_generation_tool(self, tool_name: str) -> bool:
        return tool_name in self.generation_tools

    def is_editing_tool(self, tool_name: str) -> bool:
        return tool_name in self.editing_tools

    def inspect_generation_prompt(self, tool_name: str, prompt: str) -> dict:
        if tool_name not in self.generation_tools:
            raise ValueError(f"Tool is not a generation tool: {tool_name}")
        inspect_prompt = getattr(self.generation_tools[tool_name], "inspect_prompt", None)
        if not callable(inspect_prompt):
            raise NotImplementedError(
                f"Generation tool '{tool_name}' does not implement inspect_prompt()."
            )
        return inspect_prompt(prompt)

    def execute_with_inputs(self, tool_name: str, inputs: Dict[str, Any]) -> dict:
        """Execute one tool with inputs already adapted by Tool Adapter."""
        if tool_name in self.generation_tools:
            required = {"prompt", "user_input"}
            self._require_inputs(tool_name, inputs, required)
            return self.generation_tools[tool_name].generate(**inputs)

        if tool_name in self.editing_tools:
            required = {"instruction"}
            self._require_inputs(tool_name, inputs, required)
            if not inputs.get("image_paths") and not inputs.get("image_urls"):
                raise ValueError(f"Editing tool '{tool_name}' requires an input image.")
            return self.editing_tools[tool_name].edit(**inputs)

        if tool_name in self.analysis_tools:
            self._require_inputs(tool_name, inputs, {"user_input"})
            return self.analysis_tools[tool_name].analyze(**inputs)

        raise ValueError(f"Unknown tool: {tool_name}")

    @staticmethod
    def _require_inputs(tool_name: str, inputs: Dict[str, Any], required: set[str]) -> None:
        missing = [key for key in sorted(required) if key not in inputs]
        if missing:
            raise ValueError(f"Missing adapted inputs for '{tool_name}': {missing}")
