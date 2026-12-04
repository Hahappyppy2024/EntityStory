from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from framework.user_input import UserInput


class BaseTextToImageTool(ABC):
    def __init__(self, tool_name: str, output_dir: str):
        self.tool_name = tool_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def generate(
        self,
        prompt: str,
        user_input: UserInput,
        negative_prompt: str = "",
        width: int | None = None,
        height: int | None = None,
        seed: int | None = None,
    ) -> dict:
        raise NotImplementedError
