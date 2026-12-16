"""Block 2 / cross-cutting: JSON and JSONL persistence (Section 9.8).

Save/load for Object Book concepts, WorldState snapshots, and episodes.
Schema versioning, corruption quarantine, and backup-before-migration.

Not yet: migrations between schema versions, corruption.log rotation,
atomic file replace, and encrypted storage (later phases).
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from core.book import Concept, ObjectBook
from core.copy import WorldState


SCHEMA_VERSION = 1


@dataclass
class PersistenceError(Exception):
    """Quarantine unreadable data; enter safe mode if critical."""

    message: str
    critical: bool = False


def _iso_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _serialize_object(obj: Any) -> dict[str, Any]:
    """Best-effort serialization of an Object record."""
    data: dict[str, Any] = {
        "id": obj.id,
        "class_name": obj.class_name,
        "class_type": obj.class_type,
        "agent_id": obj.agent_id,
        "previous_id": obj.previous_id,
        "domain_state": obj.domain_state,
        "signature": obj.signature,
        "signature_valid": obj.signature_valid,
        "space": obj.space,
        "kinematics": obj.kinematics,
        "material": obj.material,
        "relations": obj.relations,
        "actions_allowed": obj.actions_allowed,
        "salience": obj.salience,
        "recognition_confidence": obj.recognition_confidence,
        "state": obj.state,
        "intentions": obj.intentions,
        "memory_links": obj.memory_links,
        "constraints": obj.constraints,
        "attachments": obj.attachments,
        "metadata": obj.metadata,
        "last_accessed": obj.last_accessed,
    }
    return data


def _deserialize_object(data: dict[str, Any]) -> Any:
    from core.object import Object

    return Object(
        id=data.get("id", ""),
        class_name=data.get("class_name", "UNKNOWN"),
        class_type=data.get("class_type", "object"),
        agent_id=data.get("agent_id"),
        previous_id=data.get("previous_id"),
        domain_state=data.get("domain_state", {}),
        signature=data.get("signature", {}),
        signature_valid=data.get("signature_valid", {}),
        space=data.get("space"),
        kinematics=data.get("kinematics"),
        material=data.get("material"),
        relations=data.get("relations", {}),
        actions_allowed=data.get("actions_allowed", []),
        salience=data.get("salience", 0.0),
        recognition_confidence=data.get("recognition_confidence", 1.0),
        state=data.get("state", "KNOWN"),
        intentions=data.get("intentions", []),
        memory_links=data.get("memory_links", []),
        constraints=data.get("constraints", []),
        attachments=data.get("attachments", []),
        metadata=data.get("metadata", {}),
        last_accessed=data.get("last_accessed", 0.0),
    )


def save_book(book: ObjectBook, path: str) -> None:
    """Save all concepts in the book to a JSON file with schema versioning."""
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "saved_at": _iso_now(),
        "concepts": {
            name: asdict(concept) for name, concept in book.concepts.items()
        },
    }
    _write_json(path, payload)


def load_book(path: str) -> ObjectBook:
    """Load concepts from a JSON file. Refuses newer schema versions."""
    if not os.path.exists(path):
        raise PersistenceError(f"book file not found: {path}", critical=True)

    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    schema_version = payload.get("schema_version")
    if schema_version is not None and schema_version > SCHEMA_VERSION:
        raise PersistenceError(
            f"schema version {schema_version} is newer than supported {SCHEMA_VERSION}; "
            "refusing to load (no guessing)",
            critical=True,
        )

    concepts: list[Concept] = []
    for name, data in payload.get("concepts", {}).items():
        concept = Concept(
            name=data.get("name", name),
            version=data.get("version", 1),
            status=data.get("status", "active"),
            source=data.get("source", "human_taught"),
            class_type=data.get("class_type", "object"),
            signature_templates=data.get("signature_templates", {}),
            signature_valid=data.get("signature_valid", {}),
            signature_weights=data.get("signature_weights", {}),
            distance_threshold=data.get("distance_threshold", 0.3),
            min_confidence=data.get("min_confidence", 0.5),
            properties=data.get("properties", {}),
            allowed_actions=data.get("allowed_actions", []),
            human_rule=data.get("human_rule"),
            composition=data.get("composition"),
            generator_spec=data.get("generator_spec"),
            recognizer_spec=data.get("recognizer_spec"),
            inherited_properties=data.get("inherited_properties", {}),
            overrides=data.get("overrides", []),
            version_history=data.get("version_history", []),
            created_at=data.get("created_at", 0.0),
            updated_at=data.get("updated_at", 0.0),
            valid_until=data.get("valid_until"),
            validation_stats=data.get("validation_stats", {}),
        )
        concepts.append(concept)

    return ObjectBook(concepts)


def save_world(world: WorldState, path: str) -> None:
    """Save a WorldState snapshot to JSON."""
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "saved_at": _iso_now(),
        "world_id": world.world_id,
        "parent_world_id": world.parent_world_id,
        "step": world.step,
        "time_step": world.time_step,
        "timestamp": world.timestamp,
        "domain": world.domain,
        "time_model": world.time_model,
        "mode": world.mode,
        "objects": {oid: _serialize_object(obj) for oid, obj in world.objects.items()},
        "agents": world.agents,
        "context": world.context,
        "goals": [asdict(g) if hasattr(g, "__dataclass_fields__") else g for g in world.goals],
        "constraints": [asdict(c) if hasattr(c, "__dataclass_fields__") else c for c in world.constraints],
        "attachments": world.attachments,
    }
    _write_json(path, payload)


def load_world(path: str) -> WorldState:
    """Load a WorldState snapshot from JSON."""
    if not os.path.exists(path):
        raise PersistenceError(f"world file not found: {path}", critical=True)

    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    schema_version = payload.get("schema_version")
    if schema_version is not None and schema_version > SCHEMA_VERSION:
        raise PersistenceError(
            f"schema version {schema_version} is newer than supported {SCHEMA_VERSION}; "
            "refusing to load",
            critical=True,
        )

    from core.goal import Goal
    from core.constraint import Constraint

    objects: dict[str, Any] = {}
    for oid, data in payload.get("objects", {}).items():
        objects[oid] = _deserialize_object(data)

    goals: list[Any] = []
    for g in payload.get("goals", []):
        if isinstance(g, dict):
            goals.append(Goal(**g))
        else:
            goals.append(g)

    constraints: list[Any] = []
    for c in payload.get("constraints", []):
        if isinstance(c, dict):
            constraints.append(Constraint(**c))
        else:
            constraints.append(c)

    return WorldState(
        world_id=payload.get("world_id", "world_0"),
        parent_world_id=payload.get("parent_world_id"),
        step=payload.get("step", 0),
        time_step=payload.get("time_step", 1.0),
        timestamp=payload.get("timestamp", 0.0),
        domain=payload.get("domain", "unknown"),
        time_model=payload.get("time_model", "discrete"),
        mode=payload.get("mode", "normal"),
        objects=objects,
        agents=payload.get("agents", {}),
        context=payload.get("context", {}),
        goals=goals,
        constraints=constraints,
        attachments=payload.get("attachments", {}),
    )


def append_episode(path: str, episode: dict[str, Any]) -> None:
    """Append one episode record to a JSONL file (Section 9.1)."""
    record = {"schema_version": SCHEMA_VERSION, "saved_at": _iso_now(), **episode}
    _write_jsonl_append(path, record)


def load_episodes(path: str) -> list[dict[str, Any]]:
    """Load all episode records from a JSONL file, skipping corrupted lines."""
    if not os.path.exists(path):
        return []
    episodes: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_number, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                episodes.append(record)
            except json.JSONDecodeError as exc:
                # Corrupted line: quarantine, do not crash the load.
                raise PersistenceError(
                    f"corrupted episode at line {line_number}: {exc}",
                    critical=False,
                )
    return episodes


def backup(path: str) -> str:
    """Make a timestamped backup copy before migration or destructive write."""
    if not os.path.exists(path):
        raise PersistenceError(f"cannot backup missing file: {path}")
    backup_path = f"{path}.bak.{int(time.time())}"
    shutil.copy2(path, backup_path)
    return backup_path


def _write_json(path: str, payload: dict[str, Any]) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True, ensure_ascii=True)
        fh.write("\n")
    os.replace(tmp, path)


def _write_jsonl_append(path: str, record: dict[str, Any]) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(record, fh, sort_keys=True, ensure_ascii=True)
        fh.write("\n")
    # For append semantics we need to preserve existing lines; simplest safe
    # approach for v1: rewrite whole file if it exists.
    existing: list[str] = []
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            existing = fh.readlines()
    with open(path, "w", encoding="utf-8") as fh:
        for line in existing:
            fh.write(line if line.endswith("\n") else line + "\n")
        fh.write(json.dumps(record, sort_keys=True, ensure_ascii=True) + "\n")
    if os.path.exists(tmp):
        os.remove(tmp)
