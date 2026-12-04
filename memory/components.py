from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List


@dataclass
class MainCharacterCard:
    name: str
    role: str = ""
    semantic_description: str = ""
    appearance: Dict[str, str] = field(default_factory=dict)
    clothing: Dict[str, str] = field(default_factory=dict)
    personality_traits: List[str] = field(default_factory=list)
    identity_cues: List[str] = field(default_factory=list)
    typical_actions: List[str] = field(default_factory=list)
    scene_presence: Dict[str, str] = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


@dataclass
class SupportingCharacterCard:
    name: str
    role: str = ""
    semantic_description: str = ""
    relationship_to_main: Dict[str, str] = field(default_factory=dict)
    appearance: Dict[str, str] = field(default_factory=dict)
    clothing: Dict[str, str] = field(default_factory=dict)
    identity_cues: List[str] = field(default_factory=list)
    scene_presence: Dict[str, str] = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


@dataclass
class ObjectCard:
    name: str
    category: str = ""
    semantic_description: str = ""
    appearance: Dict[str, str] = field(default_factory=dict)
    identity_cues: List[str] = field(default_factory=list)
    owner: str = ""
    interaction_patterns: List[str] = field(default_factory=list)
    typical_locations: List[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


@dataclass
class EntityRelation:
    source: str = ""
    target: str = ""
    relation: str = ""
    description: str = ""

    def to_dict(self):
        return asdict(self)


@dataclass
class SceneStructure:
    scene_id: str
    title: str = ""
    description: str = ""
    location: str = ""
    time: str = ""
    main_event: str = ""
    visual_focus: str = ""

    def to_dict(self):
        return asdict(self)


@dataclass
class SceneEntityEntry:
    scene_id: str
    main_characters: List[str] = field(default_factory=list)
    supporting_characters: List[str] = field(default_factory=list)
    objects: List[str] = field(default_factory=list)
    entity_actions: Dict[str, str] = field(default_factory=dict)
    scene_environment: Dict[str, str] = field(default_factory=dict)
    spatial_layout: str = ""
    must_keep_consistent: List[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)
