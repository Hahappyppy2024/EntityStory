from __future__ import annotations

from pathlib import Path

PROMPT_ROOT = Path(__file__).parent


def load_prompt(agent_name: str, prompt_type: str = 'system', **kwargs) -> str:
    path = PROMPT_ROOT / agent_name / f'{prompt_type}.txt'
    if not path.exists():
        raise FileNotFoundError(f'Prompt not found: {path}')
    text = path.read_text(encoding='utf-8')
    if kwargs:
        text = text.format(**kwargs)
    return text
