from __future__ import annotations

# Token-budget helpers shared by prompt construction and generation tools.
# Both Playground text encoders are checked before submitting a prompt.

import os
from typing import Any, Dict, Iterable


DEFAULT_SAFE_MAX_TOKENS = int(os.getenv("PROMPT_SAFE_MAX_TOKENS", "70"))
DEFAULT_RECOMMENDED_MIN_TOKENS = int(os.getenv("PROMPT_RECOMMENDED_MIN_TOKENS", "45"))
DEFAULT_RECOMMENDED_MAX_TOKENS = int(os.getenv("PROMPT_RECOMMENDED_MAX_TOKENS", "65"))


def build_prompt_policy(model_max_tokens: int | None) -> Dict[str, Any]:
    """Build a conservative prompt policy from the model tokenizer limit."""
    normalized_max = _normalize_model_max_length(model_max_tokens)
    safe_max = DEFAULT_SAFE_MAX_TOKENS
    if normalized_max is not None:
        # Leave room for tokenizer-specific special tokens.
        safe_max = min(safe_max, max(1, normalized_max - 7))

    return {
        "model_max_tokens": normalized_max,
        "safe_max_tokens": safe_max,
        "recommended_min_tokens": min(DEFAULT_RECOMMENDED_MIN_TOKENS, safe_max),
        "recommended_max_tokens": min(DEFAULT_RECOMMENDED_MAX_TOKENS, safe_max),
    }


def count_tokenizers(tokenizers: Iterable[tuple[str, Any]], prompt: str) -> Dict[str, Any]:
    """Count prompt tokens with every tokenizer and use the largest count."""
    counts: Dict[str, int] = {}
    model_limits: Dict[str, int | None] = {}

    for name, tokenizer in tokenizers:
        if tokenizer is None:
            continue
        encoded = tokenizer(
            prompt,
            add_special_tokens=True,
            truncation=False,
        )
        input_ids = encoded.get("input_ids", [])
        counts[name] = len(input_ids)
        model_limits[name] = _normalize_model_max_length(
            getattr(tokenizer, "model_max_length", None)
        )

    max_count = max(counts.values(), default=0)
    valid_limits = [value for value in model_limits.values() if value is not None]
    model_max = min(valid_limits) if valid_limits else None
    policy = build_prompt_policy(model_max)

    return {
        **policy,
        "counts": counts,
        "max_count": max_count,
        "exceeds_safe_limit": max_count > policy["safe_max_tokens"],
        "within_recommended_range": (
            policy["recommended_min_tokens"]
            <= max_count
            <= policy["recommended_max_tokens"]
        ),
    }


def _normalize_model_max_length(value: Any) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    # Hugging Face sometimes uses extremely large sentinel values for unlimited.
    if parsed <= 0 or parsed > 100_000:
        return None
    return parsed
