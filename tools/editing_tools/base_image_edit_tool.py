from __future__ import annotations

from abc import ABC, abstractmethod


class BaseImageEditTool(ABC):
    @abstractmethod
    def edit(
        self,
        instruction: str,
        image_paths=None,
        image_urls=None,
        save_dir=None,
        save_stem=None,
    ):
        raise NotImplementedError
