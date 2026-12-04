from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class SessionState:
    story_id: str
    story: str
    entity_memory: Optional[Any] = None
    style_config: Dict[str, Any] = field(default_factory=dict)
    current_prompt: str = ""
    current_candidate: Optional[Dict[str, Any]] = None
    current_resolved_specification: Dict[str, Any] = field(default_factory=dict)
    verified_sequence: List[Dict[str, Any]] = field(default_factory=list)
    failed_sequence: List[Dict[str, Any]] = field(default_factory=list)
    logs: List[Dict[str, Any]] = field(default_factory=list)

    def log(self, event: str, payload: Any) -> None:
        self.logs.append({
            "event": event,
            "payload": payload if isinstance(payload, dict) else str(payload),
        })
