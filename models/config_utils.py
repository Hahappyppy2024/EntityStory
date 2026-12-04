from __future__ import annotations

import os


def resolve_env_value(key: str, default: str | None = None, max_depth: int = 3) -> str | None:
    value = os.getenv(key, default)
    depth = 0
    while isinstance(value, str) and depth < max_depth:
        candidate = value.strip()
        if candidate in os.environ and candidate != key:
            value = os.environ.get(candidate)
            depth += 1
            continue
        break
    return value
