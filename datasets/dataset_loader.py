from __future__ import annotations

# Deterministic raw-story loader. Sorting filenames fixes the dataset order
# before the experiment applies its --max-stories limit.

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class StoryExample:
    story_id: str
    title: str
    story_text: str
    file_name: str
    path: str


class DatasetLoader:
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)

    def load(self) -> List[StoryExample]:
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Dataset path does not exist: {self.data_dir}")
        txt_files = sorted(self.data_dir.rglob('*.txt'))
        stories: List[StoryExample] = []
        for path in txt_files:
            text = self._read_text(path).strip()
            if not text:
                continue
            story_id = self._safe_id(path.stem)
            stories.append(
                StoryExample(
                    story_id=story_id,
                    title=path.stem,
                    story_text=text,
                    file_name=path.name,
                    path=str(path),
                )
            )
        return stories

    def _read_text(self, p: Path) -> str:
        for enc in ['utf-8', 'utf-8-sig', 'gbk', 'latin-1']:
            try:
                return p.read_text(encoding=enc)
            except UnicodeDecodeError:
                continue
        return p.read_text(errors='ignore')

    def _safe_id(self, value: str) -> str:
        return re.sub(r'[^a-zA-Z0-9_-]+', '_', value).strip('_') or 'story'
