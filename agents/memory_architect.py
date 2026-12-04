from __future__ import annotations

"""Structured Entity Memory construction.

Paper mapping: this module implements the Entity Memory Architect described in
the Methodology section. It converts a complete story into scene structure,
entity cards, entity relations, and the scene-entity matrix used downstream.
"""

from typing import Any, Dict, Iterable

from agents.prompts.prompt_loader import load_prompt
from framework.base import BaseAgent
from framework.state import SessionState
from memory.components import (
    EntityRelation,
    MainCharacterCard,
    ObjectCard,
    SceneEntityEntry,
    SceneStructure,
    SupportingCharacterCard,
)
from memory.entity_memory import EntityMemory
from models.llm_client import LLMClient


def _string(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, (list, tuple, set)):
        return [_string(item) for item in value if _string(item)]
    return [_string(value)] if _string(value) else []


def _string_dict(value: Any, fallback_key: str = "description") -> Dict[str, str]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return {_string(key): _string(item) for key, item in value.items()}
    text = "; ".join(_string_list(value))
    return {fallback_key: text} if text else {}


def _items(value: Any) -> Iterable[Dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return (item for item in value if isinstance(item, dict))


class EntityMemoryArchitect(BaseAgent):
    """Build the Structured Entity Memory from the complete story."""

    def __init__(self, name: str, llm_client: LLMClient):
        super().__init__(name)
        self.llm_client = llm_client
        self.last_raw_output = ""
        self.last_json_output: Dict[str, Any] = {}
        self.last_system_prompt = ""
        self.last_user_prompt = ""

    def run(self, state: SessionState) -> EntityMemory:
        print(f"[{self.name}] Constructing Structured Entity Memory...")
        self.last_system_prompt = load_prompt("memory_architect", "system")
        self.last_user_prompt = load_prompt(
            "memory_architect",
            "user",
            story_text=state.story,
        )

        # The Memory Architect prompt already requests valid JSON. Parsing that
        # response directly avoids a second LLM conversion that previously
        # changed the schema and discarded entity cards.
        data = self.llm_client.chat_json(
            self.last_system_prompt,
            self.last_user_prompt,
            temperature=0.2,
        )
        if not isinstance(data, dict):
            raise TypeError("Entity Memory Architect expected a JSON object.")

        self.last_json_output = data
        self.last_raw_output = self._json_text(data)
        memory = self._parse_memory(data, self.last_raw_output)
        self._validate_memory(memory)
        state.log("entity_memory_constructed", memory.to_dict())
        return memory

    @staticmethod
    def _json_text(data: Dict[str, Any]) -> str:
        import json

        return json.dumps(data, ensure_ascii=False, indent=2)

    def _parse_memory(self, data: Dict[str, Any], raw_memory: str) -> EntityMemory:
        memory = EntityMemory(raw_memory=raw_memory)

        for item in _items(data.get("scene_structure")):
            memory.scene_structure.items.append(
                SceneStructure(
                    scene_id=_string(item.get("scene_id")),
                    title=_string(item.get("title")),
                    description=_string(item.get("description")),
                    location=_string(item.get("location")),
                    time=_string(item.get("time")),
                    main_event=_string(item.get("main_event")),
                    visual_focus=_string(item.get("visual_focus")),
                )
            )

        cards = data.get("entity_cards", {})
        if not isinstance(cards, dict):
            cards = {}

        # Backward-compatible fallbacks allow older saved memories to run, but
        # the canonical schema is entity_cards.{main,supporting,objects}.
        main_items = cards.get("main_characters", data.get("main_character_cards", []))
        supporting_items = cards.get(
            "supporting_characters",
            data.get("supporting_character_cards", []),
        )
        object_items = cards.get("objects", data.get("object_cards", []))

        for item in _items(main_items):
            description = _string(
                item.get("description", item.get("semantic_description"))
            )
            memory.main_character_cards.items.append(
                MainCharacterCard(
                    name=_string(item.get("name")),
                    role=_string(item.get("role")),
                    semantic_description=description,
                    appearance=_string_dict(item.get("appearance")),
                    clothing=_string_dict(item.get("clothing")),
                    personality_traits=_string_list(item.get("personality_traits")),
                    identity_cues=_string_list(item.get("identity_cues")),
                    typical_actions=_string_list(item.get("typical_actions")),
                    scene_presence=_string_dict(item.get("scene_presence")),
                )
            )

        for item in _items(supporting_items):
            description = _string(
                item.get("description", item.get("semantic_description"))
            )
            memory.supporting_character_cards.items.append(
                SupportingCharacterCard(
                    name=_string(item.get("name")),
                    role=_string(item.get("role")),
                    semantic_description=description,
                    relationship_to_main=_string_dict(
                        item.get("relationship_to_main")
                    ),
                    appearance=_string_dict(item.get("appearance")),
                    clothing=_string_dict(item.get("clothing")),
                    identity_cues=_string_list(item.get("identity_cues")),
                    scene_presence=_string_dict(item.get("scene_presence")),
                )
            )

        for item in _items(object_items):
            description = _string(
                item.get("description", item.get("semantic_description"))
            )
            memory.object_cards.items.append(
                ObjectCard(
                    name=_string(item.get("name")),
                    category=_string(item.get("category")),
                    semantic_description=description,
                    appearance=_string_dict(item.get("appearance")),
                    identity_cues=_string_list(item.get("identity_cues")),
                    owner=_string(item.get("owner")),
                    interaction_patterns=_string_list(
                        item.get("interaction_patterns")
                    ),
                    typical_locations=_string_list(item.get("typical_locations")),
                )
            )

        relations = data.get("entity_relations", [])
        if isinstance(relations, list):
            for item in relations:
                if isinstance(item, str):
                    memory.entity_relations.items.append(
                        EntityRelation(description=item.strip())
                    )
                elif isinstance(item, dict):
                    memory.entity_relations.items.append(
                        EntityRelation(
                            source=_string(item.get("source")),
                            target=_string(item.get("target")),
                            relation=_string(item.get("relation")),
                            description=_string(item.get("description")),
                        )
                    )

        matrix = data.get("scene_entity_matrix", {})
        if not isinstance(matrix, dict):
            matrix = {}
        for scene_id, item in matrix.items():
            if not isinstance(item, dict):
                continue
            environment = item.get(
                "scene_environment",
                {
                    "spatial_layout": item.get("spatial_layout", ""),
                },
            )
            memory.scene_entity_matrix.entries[_string(scene_id)] = SceneEntityEntry(
                scene_id=_string(scene_id),
                main_characters=_string_list(item.get("main_characters")),
                supporting_characters=_string_list(
                    item.get("supporting_characters")
                ),
                objects=_string_list(item.get("objects")),
                entity_actions=_string_dict(
                    item.get("entity_actions"),
                    fallback_key="scene_action",
                ),
                scene_environment=_string_dict(environment),
                spatial_layout=_string(item.get("spatial_layout")),
                must_keep_consistent=_string_list(
                    item.get("must_keep_consistent")
                ),
            )

        return memory

    @staticmethod
    def _validate_memory(memory: EntityMemory) -> None:
        if not memory.scene_structure.items:
            raise ValueError("Structured Entity Memory contains no scenes.")
        if not memory.scene_entity_matrix.entries:
            raise ValueError("Structured Entity Memory contains no scene-entity matrix.")

        scene_ids = {
            memory._canonical_scene_id(scene.scene_id)
            for scene in memory.scene_structure.items
        }
        matrix_ids = {
            memory._canonical_scene_id(scene_id)
            for scene_id in memory.scene_entity_matrix.entries
        }
        missing = sorted(scene_ids - matrix_ids)
        if missing:
            raise ValueError(
                "Scene-entity matrix is missing entries for scene IDs: "
                + ", ".join(missing)
            )

        def normalized(values: Iterable[str]) -> set[str]:
            return {
                " ".join(str(value).strip().lower().split())
                for value in values
                if str(value).strip()
            }

        known = {
            "main_characters": normalized(
                card.name for card in memory.main_character_cards.items
            ),
            "supporting_characters": normalized(
                card.name for card in memory.supporting_character_cards.items
            ),
            "objects": normalized(
                card.name for card in memory.object_cards.items
            ),
        }
        unknown = []
        for scene_id, entry in memory.scene_entity_matrix.entries.items():
            for group in known:
                listed = normalized(getattr(entry, group))
                for name in sorted(listed - known[group]):
                    unknown.append(f"{scene_id}:{group}:{name}")
        if unknown:
            raise ValueError(
                "Scene-entity matrix references entities with no canonical card: "
                + ", ".join(unknown)
            )
