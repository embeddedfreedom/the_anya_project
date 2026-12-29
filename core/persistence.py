# Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""Block 2 / cross-cutting: JSON and JSONL persistence (Section 9.8).

File formats
------------
* JSON files are one envelope object::

      {"schema_version": 1, "record_type": "...", "updated_at": ..., "records": [...]}

* JSONL files start with a header line::

      {"schema_version": 1, "record_type": "..."}

  followed by one JSON record per line.

Writes are atomic (temp file in the same directory, ``fsync``, ``os.replace``)
and JSONL appends are flushed and ``fsync``ed.  Malformed JSONL lines are
skipped, appended to ``corruption.log``, and counted.  Newer schema versions
are refused rather than guessed.  Python callables are persisted only as
registry descriptors (``{registry_name, version, parameters}``); no code is
ever stored or loaded from data files.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import tempfile
import time
from dataclasses import asdict
from typing import Any, Callable

from core.book import Concept, ObjectBook
from core.copy import WorldState
from core.errors import PersistenceError

SCHEMA_VERSION = 1

BOOK_RECORD_TYPE = "concept"
WORLD_RECORD_TYPE = "world"
EPISODE_RECORD_TYPE = "episode"
TRACE_RECORD_TYPE = "decision_trace"
AGENT_RECORD_TYPE = "agent_model"
UNKNOWN_RECORD_TYPE = "unknown_bucket"
GOAL_RECORD_TYPE = "goal"
CONSTRAINT_RECORD_TYPE = "constraint"
MODE_RECORD_TYPE = "mode"
DISCREPANCY_RECORD_TYPE = "discrepancy"

# Critical files (Section 9.8): failing to load these means SAFE_MODE.
CRITICAL_FILES = frozenset({"concepts.json", "constraints.json", "modes.json"})

# Universal hardening bounds.
MAX_RECORDS_PER_FILE = 100000
MAX_RECORD_SIZE_BYTES = 1048576  # 1 MiB per record
MAX_JSONL_LINES = 1000000
MAX_CORRUPTION_LOG_LINES = 100000

SAFE_MODE = False
SAFE_MODE_REASON = ""

# Corruption log hardening counter.
_quarantine_count = 0


def enter_safe_mode(reason: str) -> None:
    global SAFE_MODE, SAFE_MODE_REASON
    SAFE_MODE = True
    SAFE_MODE_REASON = str(reason)


def acknowledge_safe_mode() -> None:
    """Human acknowledgement returns the system to normal operation."""
    global SAFE_MODE, SAFE_MODE_REASON
    SAFE_MODE = False
    SAFE_MODE_REASON = ""


def is_safe_mode() -> bool:
    return SAFE_MODE


def _iso_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _fsync_directory(path: str) -> None:
    directory = os.path.dirname(os.path.abspath(path)) or "."
    try:
        fd = os.open(directory, getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic_write_text(path: str, text: str) -> None:
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=os.path.basename(path) + ".", suffix=".tmp", dir=directory
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        _fsync_directory(path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _write_json(path: str, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    _atomic_write_text(path, text)


def _json_envelope(
    record_type: str, records: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "record_type": record_type,
        "updated_at": time.time(),
        "records": records,
    }


def _corruption_log_path(for_path: str, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    directory = os.path.dirname(os.path.abspath(for_path)) or "."
    return os.path.join(directory, "corruption.log")


def _quarantine(
    path: str,
    error: str,
    line: int | None = None,
    raw: Any = None,
    corruption_log: str | None = None,
) -> None:
    """Append one quarantined record description to corruption.log."""
    global _quarantine_count
    # Hardening: cap quarantine writes.
    if _quarantine_count >= MAX_CORRUPTION_LOG_LINES:
        return
    log_path = _corruption_log_path(path, corruption_log)
    entry = {
        "path": path,
        "line": line,
        "error": error,
        "raw": raw if isinstance(raw, str) else repr(raw),
        "quarantined_at": time.time(),
    }
    try:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True, ensure_ascii=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        _quarantine_count += 1
    except OSError:
        # Corruption logging must never crash the load; the original
        # PersistenceError/record skip still carries the reason.
        return


# ---------------------------------------------------------------------------
# Callable persistence (never store code)
# ---------------------------------------------------------------------------


def serialize_callable(
    value: Any,
    registry_name: str | None = None,
    version: int = 1,
    parameters: dict[str, Any] | None = None,
) -> Any:
    """Serialize a runtime callable as a registry descriptor (Section 9.8)."""
    if not callable(value):
        return value
    name = registry_name or getattr(value, "__name__", "callable")
    return {
        "registry_name": name,
        "version": int(version),
        "parameters": dict(parameters or {}),
    }


def is_registry_descriptor(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and "registry_name" in value
        and "version" in value
        and "parameters" in value
    )


# ---------------------------------------------------------------------------
# Object serialization
# ---------------------------------------------------------------------------


def _serialize_object(obj: Any) -> dict[str, Any]:
    return {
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
        "metadata": getattr(obj, "metadata", {}),
        "last_accessed": getattr(obj, "last_accessed", 0.0),
    }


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


def _serialize_goal(goal: Any) -> dict[str, Any]:
    if isinstance(goal, dict):
        data = dict(goal)
    elif hasattr(goal, "__dataclass_fields__"):
        data = asdict(goal)
    else:
        return {"description": str(goal)}
    predicate = data.get("predicate")
    if callable(predicate):
        data["predicate"] = serialize_callable(predicate)
    return data


def _serialize_constraint(constraint: Any) -> dict[str, Any]:
    if isinstance(constraint, dict):
        data = dict(constraint)
    elif hasattr(constraint, "__dataclass_fields__"):
        data = asdict(constraint)
    else:
        return {"description": str(constraint)}
    predicate = data.get("predicate")
    if callable(predicate):
        data["predicate"] = serialize_callable(predicate)
    return data


def _deserialize_goal(data: Any) -> Any:
    from core.goal import Goal

    if not isinstance(data, dict):
        return data
    fields = set(getattr(Goal, "__dataclass_fields__", {}))
    kwargs = {key: value for key, value in data.items() if key in fields}
    if "predicate" in kwargs and isinstance(kwargs["predicate"], dict):
        # Leave the registry descriptor as JSON data; domain registry resolves.
        pass
    return Goal(**kwargs)


def _deserialize_constraint(data: Any) -> Any:
    from core.constraint import Constraint

    if not isinstance(data, dict):
        return data
    fields = set(getattr(Constraint, "__dataclass_fields__", {}))
    kwargs = {key: value for key, value in data.items() if key in fields}
    return Constraint(**kwargs)


# ---------------------------------------------------------------------------
# Schema validation helpers
# ---------------------------------------------------------------------------


def _validate_version(
    payload: dict[str, Any], path: str, critical: bool = True
) -> int:
    version = payload.get("schema_version")
    if not isinstance(version, int) or version < 1:
        message = f"{path}: missing or invalid schema_version {version!r}"
        if critical:
            enter_safe_mode(message)
        raise PersistenceError(message, critical=critical, path=path)
    if version > SCHEMA_VERSION:
        message = (
            f"{path}: schema version {version} is newer than supported "
            f"{SCHEMA_VERSION}; refusing to load (no guessing)"
        )
        if critical:
            enter_safe_mode(message)
        raise PersistenceError(message, critical=critical, path=path)
    return version


def _load_json_object(path: str, critical: bool = True) -> dict[str, Any]:
    if not os.path.exists(path):
        message = f"file not found: {path}"
        if critical:
            enter_safe_mode(message)
        raise PersistenceError(message, critical=critical, path=path)
    try:
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        message = f"cannot parse JSON file {path}: {exc}"
        _quarantine(path, f"{type(exc).__name__}: {exc}")
        if critical:
            enter_safe_mode(message)
        raise PersistenceError(
            message,
            critical=critical,
            path=path,
        ) from exc
    if not isinstance(payload, dict):
        message = f"{path}: top-level JSON value must be an object"
        _quarantine(path, "top-level JSON value is not an object")
        if critical:
            enter_safe_mode(message)
        raise PersistenceError(
            message,
            critical=critical,
            path=path,
        )
    return payload


def _extract_envelope_records(
    payload: dict[str, Any],
    path: str,
    expected_record_type: str,
    legacy_key: str | None = None,
    critical: bool = True,
) -> list[dict[str, Any]]:
    """Validate the envelope and return records (supports legacy layout)."""
    _validate_version(payload, path, critical=critical)
    if "records" in payload or "record_type" in payload:
        record_type = payload.get("record_type")
        if record_type != expected_record_type:
            message = (
                f"{path}: record_type {record_type!r} != expected "
                f"{expected_record_type!r}"
            )
            if critical:
                enter_safe_mode(message)
            raise PersistenceError(
                message,
                critical=critical,
                path=path,
                record_type=str(record_type),
            )
        records = payload.get("records")
        if not isinstance(records, list):
            message = f"{path}: 'records' must be a list"
            if critical:
                enter_safe_mode(message)
            raise PersistenceError(
                message, critical=critical, path=path
            )
        if len(records) > MAX_RECORDS_PER_FILE:
            _quarantine(
                path,
                f"records exceed {MAX_RECORDS_PER_FILE}; truncated",
            )
            records = records[:MAX_RECORDS_PER_FILE]
        return records
    # Legacy v1 layout (pre-envelope) accepted for migration-free loading.
    if legacy_key is not None:
        legacy = payload.get(legacy_key)
        if isinstance(legacy, dict):
            records = [
                {"name": name, **data} if isinstance(data, dict) else data
                for name, data in legacy.items()
            ]
            if len(records) > MAX_RECORDS_PER_FILE:
                _quarantine(
                    path,
                    f"records exceed {MAX_RECORDS_PER_FILE}; truncated",
                )
                records = records[:MAX_RECORDS_PER_FILE]
            return records
        if isinstance(legacy, list):
            records = list(legacy)
            if len(records) > MAX_RECORDS_PER_FILE:
                _quarantine(
                    path,
                    f"records exceed {MAX_RECORDS_PER_FILE}; truncated",
                )
                records = records[:MAX_RECORDS_PER_FILE]
            return records
    if legacy_key is None:
        return [payload]
    return []


# ---------------------------------------------------------------------------
# Object Book persistence (concepts.json)
# ---------------------------------------------------------------------------


def _validate_concept_record(data: Any) -> str | None:
    if not isinstance(data, dict):
        return "concept record is not an object"
    name = data.get("name")
    if not isinstance(name, str) or not name:
        return "concept record missing non-empty 'name'"
    status = data.get("status", "active")
    if status not in ("active", "provisional", "disputed", "retired"):
        return f"invalid concept status {status!r}"
    source = data.get("source", "human_taught")
    if source not in ("human_taught", "composed"):
        return f"invalid concept source {source!r}"
    class_type = data.get("class_type", "object")
    if class_type not in ("object", "agent", "context_fact", "hazard"):
        return f"invalid class_type {class_type!r}"
    version = data.get("version", 1)
    if not isinstance(version, int) or version < 1:
        return f"invalid concept version {version!r}"
    threshold = data.get("distance_threshold", 0.3)
    if not isinstance(threshold, (int, float)) or not (0.0 <= float(threshold) <= 1.0):
        return f"invalid distance_threshold {threshold!r}"
    min_conf = data.get("min_confidence", 0.5)
    if not isinstance(min_conf, (int, float)) or not (0.0 <= float(min_conf) <= 1.0):
        return f"invalid min_confidence {min_conf!r}"
    return None


def _concept_from_record(data: dict[str, Any]) -> Concept:
    return Concept(
        name=data.get("name", ""),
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


def save_book(book: ObjectBook, path: str) -> None:
    """Save all concepts in the book to a JSON envelope (Section 9.8)."""
    records: list[dict[str, Any]] = []
    for name in sorted(book.concepts):
        record = asdict(book.concepts[name])
        record["name"] = name
        records.append(record)
    _write_json(path, _json_envelope(BOOK_RECORD_TYPE, records))


def load_book(path: str) -> ObjectBook:
    """Load concepts from a JSON file. Refuses newer schema versions."""
    payload = _load_json_object(path, critical=True)
    records = _extract_envelope_records(
        payload, path, BOOK_RECORD_TYPE, legacy_key="concepts"
    )
    concepts: list[Concept] = []
    for index, record in enumerate(records):
        error = _validate_concept_record(record)
        if error is not None:
            _quarantine(path, error, line=index + 1, raw=record)
            continue
        concepts.append(_concept_from_record(record))
    return ObjectBook(concepts)


# ---------------------------------------------------------------------------
# World snapshots
# ---------------------------------------------------------------------------


def _world_payload(world: WorldState) -> dict[str, Any]:
    return {
        "world_id": world.world_id,
        "parent_world_id": world.parent_world_id,
        "step": world.step,
        "time_step": world.time_step,
        "timestamp": world.timestamp,
        "domain": world.domain,
        "time_model": world.time_model,
        "mode": world.mode,
        "objects": {
            oid: _serialize_object(world.objects[oid])
            for oid in sorted(world.objects)
        },
        "agents": world.agents,
        "context": world.context,
        "goals": [_serialize_goal(goal) for goal in world.goals],
        "constraints": [
            _serialize_constraint(constraint) for constraint in world.constraints
        ],
        "attachments": world.attachments,
        "deductions": copy.deepcopy(list(world.deductions)),
    }


def _world_from_payload(payload: dict[str, Any]) -> WorldState:
    objects: dict[str, Any] = {}
    raw_objects = payload.get("objects", {})
    if isinstance(raw_objects, dict):
        for oid in sorted(raw_objects):
            data = raw_objects[oid]
            if isinstance(data, dict):
                objects[oid] = _deserialize_object(data)
    goals = [
        _deserialize_goal(goal) for goal in payload.get("goals", []) or []
    ]
    constraints = [
        _deserialize_constraint(item)
        for item in payload.get("constraints", []) or []
    ]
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
        deductions=copy.deepcopy(
            [
                item
                for item in (payload.get("deductions", []) or [])
                if isinstance(item, dict)
            ]
        ),
    )


def save_world(world: WorldState, path: str) -> None:
    """Save a WorldState snapshot to a JSON envelope."""
    _write_json(
        path, _json_envelope(WORLD_RECORD_TYPE, [_world_payload(world)])
    )


def load_world(path: str) -> WorldState:
    """Load a WorldState snapshot from JSON."""
    payload = _load_json_object(path, critical=False)
    records = _extract_envelope_records(
        payload, path, WORLD_RECORD_TYPE, legacy_key=None, critical=False
    )
    if not records:
        raise PersistenceError(f"{path}: no world record found", path=path)
    record = records[0] if isinstance(records[0], dict) else {}
    if not record.get("domain"):
        raise PersistenceError(
            f"{path}: world record missing required 'domain'", path=path
        )
    if "records" not in payload and "record_type" not in payload:
        # Legacy layout stored world fields at top level; _extract returned
        # [payload], which already has the fields.
        record = payload
    return _world_from_payload(record)


# ---------------------------------------------------------------------------
# JSONL: episodes and traces
# ---------------------------------------------------------------------------


def _jsonl_header(record_type: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "record_type": record_type,
    }


def _ensure_jsonl_header(path: str, record_type: str) -> None:
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return
    _write_jsonl_file(path, record_type, [])


def _write_jsonl_file(
    path: str, record_type: str, records: list[dict[str, Any]]
) -> None:
    lines = [
        json.dumps(_jsonl_header(record_type), sort_keys=True, ensure_ascii=True)
    ]
    for record in records:
        lines.append(
            json.dumps(record, sort_keys=True, ensure_ascii=True, default=str)
        )
    _atomic_write_text(path, "\n".join(lines) + "\n")


def _append_jsonl_record(
    path: str, record_type: str, record: dict[str, Any]
) -> None:
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        _write_jsonl_file(path, record_type, [record])
        return
    line = json.dumps(record, sort_keys=True, ensure_ascii=True, default=str)
    with open(path, "ab+") as fh:
        fh.seek(0, os.SEEK_END)
        if fh.tell() > 0:
            fh.seek(-1, os.SEEK_END)
            last = fh.read(1)
            if last != b"\n":
                line = "\n" + line
        fh.write((line + "\n").encode("utf-8"))
        fh.flush()
        os.fsync(fh.fileno())
    _fsync_directory(path)


def _load_jsonl_records(
    path: str,
    expected_record_type: str,
    required_fields: tuple[str, ...] = (),
    corruption_log: str | None = None,
    stats: dict[str, Any] | None = None,
    validator: Callable[[dict[str, Any]], str | None] | None = None,
) -> list[dict[str, Any]]:
    if not os.path.exists(path):
        if stats is not None:
            stats.setdefault("loaded", 0)
            stats.setdefault("corrupted", 0)
        return []

    records: list[dict[str, Any]] = []
    corrupted = 0
    header_seen = False
    try:
        fh = open(path, "r", encoding="utf-8")
    except OSError as exc:
        _quarantine(path, f"{type(exc).__name__}: {exc}", corruption_log=corruption_log)
        raise PersistenceError(
            f"cannot read JSONL file {path}: {exc}", path=path
        ) from exc

    with fh:
        for line_number, raw_line in enumerate(fh, start=1):
            # Hardening: stop scanning once caps are reached.
            if line_number > MAX_JSONL_LINES:
                corrupted += 1
                _quarantine(
                    path,
                    f"line {line_number}: file exceeds {MAX_JSONL_LINES} lines",
                    line=line_number,
                    corruption_log=corruption_log,
                )
                break
            if len(raw_line.encode("utf-8", errors="replace")) > MAX_RECORD_SIZE_BYTES:
                corrupted += 1
                _quarantine(
                    path,
                    f"line {line_number}: record exceeds {MAX_RECORD_SIZE_BYTES} bytes",
                    line=line_number,
                    corruption_log=corruption_log,
                )
                continue
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                corrupted += 1
                _quarantine(
                    path,
                    f"line {line_number}: {exc}",
                    line=line_number,
                    raw=line,
                    corruption_log=corruption_log,
                )
                continue
            if not isinstance(record, dict):
                corrupted += 1
                _quarantine(
                    path,
                    f"line {line_number}: record is not an object",
                    line=line_number,
                    raw=line,
                    corruption_log=corruption_log,
                )
                continue
            version = record.get("schema_version")
            if isinstance(version, int) and version > SCHEMA_VERSION:
                raise PersistenceError(
                    f"{path}: schema version {version} is newer than supported "
                    f"{SCHEMA_VERSION}; refusing to load",
                    critical=True,
                    path=path,
                    line=line_number,
                )
            if not header_seen and "record_type" in record and "schema_version" in record:
                header_seen = True
                if record.get("record_type") != expected_record_type:
                    raise PersistenceError(
                        f"{path}: JSONL record_type {record.get('record_type')!r} "
                        f"!= expected {expected_record_type!r}",
                        critical=True,
                        path=path,
                        line=line_number,
                        record_type=str(record.get("record_type")),
                    )
                continue
            missing = [
                field
                for field in required_fields
                if field not in record
            ]
            if missing:
                corrupted += 1
                _quarantine(
                    path,
                    f"line {line_number}: missing required field(s) {missing}",
                    line=line_number,
                    raw=line,
                    corruption_log=corruption_log,
                )
                continue
            if validator is not None:
                validation_error = validator(record)
                if validation_error:
                    corrupted += 1
                    _quarantine(
                        path,
                        f"line {line_number}: {validation_error}",
                        line=line_number,
                        raw=line,
                        corruption_log=corruption_log,
                    )
                    continue
            if len(records) >= MAX_RECORDS_PER_FILE:
                corrupted += 1
                _quarantine(
                    path,
                    f"line {line_number}: file exceeds {MAX_RECORDS_PER_FILE} records",
                    line=line_number,
                    corruption_log=corruption_log,
                )
                break
            records.append(record)

    if stats is not None:
        stats["loaded"] = len(records)
        stats["corrupted"] = corrupted
    return records


def append_episode(path: str, episode: dict[str, Any]) -> None:
    """Append one episode record to a JSONL file (Section 9.1)."""
    if not isinstance(episode, dict):
        raise PersistenceError("episode record must be a JSON object", path=path)
    if "id" not in episode and "episode_id" not in episode:
        raise PersistenceError(
            "episode record requires 'id' or 'episode_id'", path=path
        )
    record = dict(episode)
    record.setdefault("schema_version", SCHEMA_VERSION)
    _append_jsonl_record(path, EPISODE_RECORD_TYPE, record)


def load_episodes(
    path: str,
    corruption_log: str | None = None,
    stats: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Load episode records, skipping corrupt lines and quarantining them."""
    return _load_jsonl_records(
        path,
        EPISODE_RECORD_TYPE,
        required_fields=(),
        corruption_log=corruption_log,
        stats=stats,
    )


def append_trace(path: str, trace: dict[str, Any]) -> None:
    """Append one DecisionTrace record to traces.jsonl (Section 8.13)."""
    if not isinstance(trace, dict) or "trace_id" not in trace:
        raise PersistenceError("trace record requires 'trace_id'", path=path)
    record = dict(trace)
    record.setdefault("schema_version", SCHEMA_VERSION)
    _append_jsonl_record(path, TRACE_RECORD_TYPE, record)


def load_traces(
    path: str,
    corruption_log: str | None = None,
    stats: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    return _load_jsonl_records(
        path,
        TRACE_RECORD_TYPE,
        required_fields=("trace_id",),
        corruption_log=corruption_log,
        stats=stats,
    )


def _validate_discrepancy_record(data: Any) -> str | None:
    """Validate a discrepancy record's schema and enum values (Section 9.7)."""
    from core.memory import (
        DISCREPANCY_KINDS,
        DISCREPANCY_RESOLUTION_KINDS,
        DISCREPANCY_SEVERITIES,
        DISCREPANCY_STATUSES,
    )

    if not isinstance(data, dict):
        return "discrepancy record is not an object"
    discrepancy_id = data.get("id")
    if not isinstance(discrepancy_id, str) or not discrepancy_id:
        return "discrepancy record missing non-empty 'id'"
    domain = data.get("domain")
    if not isinstance(domain, str) or not domain:
        return "discrepancy record missing non-empty 'domain'"
    kind = data.get("kind")
    if kind not in DISCREPANCY_KINDS:
        return f"invalid discrepancy kind {kind!r}"
    severity = data.get("severity", "warning")
    if severity not in DISCREPANCY_SEVERITIES:
        return f"invalid discrepancy severity {severity!r}"
    status = data.get("status", "open")
    if status not in DISCREPANCY_STATUSES:
        return f"invalid discrepancy status {status!r}"
    version = data.get("schema_version", SCHEMA_VERSION)
    if not isinstance(version, int) or version < 1:
        return f"invalid discrepancy schema version {version!r}"
    if version > SCHEMA_VERSION:
        return (
            f"discrepancy schema version {version} is newer than "
            f"supported {SCHEMA_VERSION}"
        )
    for field_name in ("expected", "actual", "context"):
        value = data.get(field_name)
        if value is not None and not isinstance(value, dict):
            return f"discrepancy {field_name!r} must be an object or null"
    resolution = data.get("resolution")
    if resolution is not None:
        if not isinstance(resolution, dict):
            return "discrepancy 'resolution' must be an object or null"
        resolution_kind = resolution.get("kind")
        if resolution_kind not in DISCREPANCY_RESOLUTION_KINDS:
            return f"invalid discrepancy resolution kind {resolution_kind!r}"
    return None


def append_discrepancy(path: str, discrepancy: dict[str, Any]) -> None:
    """Append one discrepancy snapshot to a JSONL file (Section 9.7).

    The log is append-only. Status/resolution changes append a new full
    snapshot carrying the same ``id``; loaders fold by id (latest wins).
    """
    if not isinstance(discrepancy, dict):
        raise PersistenceError(
            "discrepancy record must be a JSON object", path=path
        )
    record = dict(discrepancy)
    record.setdefault("schema_version", SCHEMA_VERSION)
    record.setdefault("severity", "warning")
    record.setdefault("status", "open")
    validation_error = _validate_discrepancy_record(record)
    if validation_error:
        raise PersistenceError(validation_error, path=path)
    _append_jsonl_record(path, DISCREPANCY_RECORD_TYPE, record)


def load_discrepancies(
    path: str,
    corruption_log: str | None = None,
    stats: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Load discrepancies, folding repeated ids to the latest snapshot."""
    raw_records = _load_jsonl_records(
        path,
        DISCREPANCY_RECORD_TYPE,
        required_fields=("id", "domain", "kind"),
        corruption_log=corruption_log,
        stats=stats,
        validator=_validate_discrepancy_record,
    )
    latest: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for record in raw_records:
        record_id = str(record.get("id", ""))
        if record_id not in latest:
            order.append(record_id)
        latest[record_id] = record
    folded = [latest[record_id] for record_id in order]
    if stats is not None:
        stats["loaded"] = len(folded)
    return folded


# ---------------------------------------------------------------------------
# Agents / Unknown Bucket
# ---------------------------------------------------------------------------


def _agent_payload(model: Any) -> dict[str, Any]:
    observations = []
    for obs in getattr(model, "observations", []) or []:
        if hasattr(obs, "__dataclass_fields__"):
            observations.append(asdict(obs))
        elif isinstance(obs, dict):
            observations.append(dict(obs))
    shifts = []
    for shift in getattr(model, "strategy_shifts", []) or []:
        if hasattr(shift, "__dataclass_fields__"):
            shifts.append(asdict(shift))
        elif isinstance(shift, dict):
            shifts.append(dict(shift))
    return {
        "agent_id": model.agent_id,
        "kind": model.kind,
        "observations": observations,
        "pattern_counts": dict(model.pattern_counts),
        "outcome_counts": dict(model.outcome_counts),
        "prediction_accuracy": model.prediction_accuracy,
        "prediction_total": getattr(model, "prediction_total", 0),
        "prediction_correct": getattr(model, "prediction_correct", 0),
        "prediction_basis": getattr(model, "prediction_basis", "fallback"),
        "prediction_confidence": getattr(model, "prediction_confidence", 0.0),
        "exploration_until": getattr(model, "exploration_until", None),
        "pattern_table": getattr(model, "pattern_table", {}),
        "strategy_shifts": shifts,
        "last_updated": model.last_updated,
    }


def save_agents(models: Any, path: str) -> None:
    mapping = (
        models.agent_models
        if hasattr(models, "agent_models")
        else dict(models or {})
    )
    records = [
        _agent_payload(mapping[agent_id]) for agent_id in sorted(mapping)
    ]
    _write_json(path, _json_envelope(AGENT_RECORD_TYPE, records))


def load_agents(path: str) -> dict[str, Any]:
    from core.policy import AgentModel

    payload = _load_json_object(path, critical=False)
    records = _extract_envelope_records(
        payload, path, AGENT_RECORD_TYPE, critical=False
    )
    from core.policy import AgentModel, AgentObservation, StrategyShift

    models: dict[str, Any] = {}
    for index, record in enumerate(records):
        if not isinstance(record, dict) or not record.get("agent_id"):
            _quarantine(path, "agent record missing agent_id", line=index + 1, raw=record)
            continue
        model = AgentModel(
            agent_id=str(record["agent_id"]),
            kind=str(record.get("kind", "opponent")),
        )
        observations: list[AgentObservation] = []
        for obs in record.get("observations", []) or []:
            if isinstance(obs, AgentObservation):
                observations.append(obs)
            elif isinstance(obs, dict):
                observations.append(
                    AgentObservation(
                        state_hash=str(obs.get("state_hash", "")),
                        action=str(obs.get("action", "")),
                        outcome=str(obs.get("outcome", "")),
                        timestamp=float(obs.get("timestamp", 0.0) or 0.0),
                        pattern_key=(
                            str(obs["pattern_key"])
                            if obs.get("pattern_key") is not None
                            else None
                        ),
                    )
                )
        model.observations = observations
        model.pattern_counts = dict(record.get("pattern_counts", {}) or {})
        model.outcome_counts = dict(record.get("outcome_counts", {}) or {})
        model.prediction_accuracy = float(record.get("prediction_accuracy", 0.0))
        model.prediction_total = int(record.get("prediction_total", 0) or 0)
        model.prediction_correct = int(record.get("prediction_correct", 0) or 0)
        model.prediction_basis = str(record.get("prediction_basis", "fallback"))
        model.prediction_confidence = float(
            record.get("prediction_confidence", 0.0) or 0.0
        )
        model.exploration_until = record.get("exploration_until")
        model.pattern_table = dict(record.get("pattern_table", {}) or {})
        shifts: list[StrategyShift] = []
        for shift in record.get("strategy_shifts", []) or []:
            if isinstance(shift, StrategyShift):
                shifts.append(shift)
            elif isinstance(shift, dict):
                shifts.append(
                    StrategyShift(
                        old_pattern=str(
                            shift.get("old_pattern", shift.get("from_pattern", ""))
                        ),
                        new_pattern=str(
                            shift.get("new_pattern", shift.get("to_pattern", ""))
                        ),
                        episode_id=str(shift.get("episode_id", "")),
                        timestamp=float(shift.get("timestamp", 0.0) or 0.0),
                    )
                )
        model.strategy_shifts = shifts
        model.last_updated = float(record.get("last_updated", 0.0) or 0.0)
        models[model.agent_id] = model
    return models


def save_unknown_bucket(bucket: Any, path: str) -> None:
    clusters = []
    for cluster in getattr(bucket, "clusters", []) or []:
        if hasattr(cluster, "__dataclass_fields__"):
            clusters.append(asdict(cluster))
        elif isinstance(cluster, dict):
            clusters.append(dict(cluster))
    records = [
        {
            "clusters": clusters,
            "samples": dict(getattr(bucket, "_samples", {})),
            "item_cluster": dict(getattr(bucket, "_item_cluster", {})),
            "items": dict(getattr(bucket, "_items", {})),
        }
    ]
    _write_json(path, _json_envelope(UNKNOWN_RECORD_TYPE, records))


def load_unknown_bucket(path: str) -> Any:
    from core.memory import UnknownBucket, UnknownCluster

    payload = _load_json_object(path, critical=False)
    records = _extract_envelope_records(
        payload, path, UNKNOWN_RECORD_TYPE, critical=False
    )
    bucket = UnknownBucket()
    if not records:
        return bucket
    record = records[0] if isinstance(records[0], dict) else {}
    clusters: list[Any] = []
    max_counter = 0
    for data in record.get("clusters", []) or []:
        if not isinstance(data, dict):
            continue
        cluster = UnknownCluster(
            cluster_id=str(data.get("cluster_id", "")),
            count=int(data.get("count", 0) or 0),
            mean_signature=dict(data.get("mean_signature", {}) or {}),
            variance=float(data.get("variance", 0.0) or 0.0),
            first_seen=float(data.get("first_seen", 0.0) or 0.0),
            last_seen=float(data.get("last_seen", 0.0) or 0.0),
            sample_ids=list(data.get("sample_ids", []) or []),
            status=str(data.get("status", "collecting")),
            taught=bool(data.get("taught", False)),
        )
        clusters.append(cluster)
        cid = cluster.cluster_id
        if cid.startswith("cluster_"):
            try:
                max_counter = max(max_counter, int(cid.split("_", 1)[1]))
            except ValueError:
                pass
    bucket.clusters = clusters
    bucket._cluster_counter = max_counter
    bucket._samples = {
        str(k): dict(v)
        for k, v in (record.get("samples", {}) or {}).items()
    }
    bucket._item_cluster = {
        str(k): str(v)
        for k, v in (record.get("item_cluster", {}) or {}).items()
    }
    bucket._items = {
        str(k): dict(v)
        for k, v in (record.get("items", {}) or {}).items()
    }
    return bucket


# ---------------------------------------------------------------------------
# Backup and migration
# ---------------------------------------------------------------------------


def backup(path: str) -> str:
    """Copy a file to ``<name>.bak`` before migration (Section 9.8)."""
    if not os.path.exists(path):
        raise PersistenceError(f"cannot backup missing file: {path}", path=path)
    backup_path = f"{path}.bak"
    shutil.copy2(path, backup_path)
    try:
        with open(backup_path, "rb") as fh:
            os.fsync(fh.fileno())
    except OSError:
        pass
    return backup_path


def restore_backup(path: str) -> None:
    backup_path = f"{path}.bak"
    if not os.path.exists(backup_path):
        raise PersistenceError(
            f"no backup found for {path}: {backup_path}",
            critical=True,
            path=path,
        )
    tmp = f"{path}.restore.tmp"
    shutil.copy2(backup_path, tmp)
    with open(tmp, "rb") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    _fsync_directory(path)


def migrate_file(
    path: str,
    migration: Callable[[dict[str, Any]], dict[str, Any]],
    record_type: str | None = None,
) -> dict[str, Any]:
    """Backup, migrate a JSON envelope to ``SCHEMA_VERSION``, and write it."""
    payload = _load_json_object(path, critical=False)
    old_version = payload.get("schema_version", SCHEMA_VERSION)
    if isinstance(old_version, int) and old_version > SCHEMA_VERSION:
        raise PersistenceError(
            f"{path}: schema version {old_version} is newer than supported "
            f"{SCHEMA_VERSION}; refusing to guess",
            critical=True,
            path=path,
        )
    if old_version == SCHEMA_VERSION:
        return payload
    backup(path)
    try:
        migrated = migration(dict(payload))
        if not isinstance(migrated, dict):
            raise ValueError("migration did not return an object")
        migrated["schema_version"] = SCHEMA_VERSION
        if record_type and "record_type" not in migrated:
            migrated["record_type"] = record_type
        migrated.setdefault("updated_at", time.time())
        migrated.setdefault("records", [])
        _write_json(path, migrated)
        return migrated
    except Exception as exc:
        restore_backup(path)
        raise PersistenceError(
            f"migration failed for {path}: {type(exc).__name__}: {exc}",
            critical=True,
            path=path,
        ) from exc
