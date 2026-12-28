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
"""Block 5: One-shot teacher and rule AST interpreter (Sections 9.5-9.6).

The teacher accepts a structured rule language.  It never calls an LLM and
never parses free-form prose.  Parsing and validation report line/column
locations; the compiled rule is stored as JSON AST nodes and evaluated by a
deterministic interpreter (no eval/exec/dynamic imports).
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any

from core.errors import ConceptError

# Universal hardening bounds.
MAX_PREDICATES_PER_RULE = 256
MAX_RULE_CHARS = 65536
MAX_PREDICATE_ARGS = 64
MAX_RULES_PER_CONCEPT = 1024
MAX_ACTIONS_PER_RULE = 256


@dataclass
class Predicate:
    name: str
    args: list[Any]


@dataclass
class RuleAST:
    concept_name: str
    base: str | None
    when: list[Predicate] = field(default_factory=list)
    must_not: list[Predicate] = field(default_factory=list)
    properties: dict[str, Any] = field(default_factory=dict)
    actions: list[str] = field(default_factory=list)
    threshold: float = 0.3


class TeacherError(ConceptError):
    """Reject a teacher edit; keep previous version."""


PREDICATE_ARITY: dict[str, tuple[int, int | None]] = {
    "shape_similar_to": (2, 2),
    "has_part": (1, 2),
    "relation": (3, 3),
    "attacks": (1, 1),
    "in_zone": (1, 1),
    "has_property": (1, 2),
    "distance": (2, 2),
    "material": (1, 1),
    "material_of": (2, 2),
    "has_colors": (2, 2),
    "agent_is": (1, 2),
}


def _parse_scalar(text: str) -> Any:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        return text[1:-1]
    lowered = text.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in ("none", "null"):
        return None
    try:
        number = float(text)
        if number.is_integer() and "." not in text and "e" not in lowered:
            return int(number)
        return number
    except ValueError:
        return text


def _split_args(args_str: str, line_no: int, column: int) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    quote: str | None = None
    for char in args_str:
        if quote is not None:
            current.append(char)
            if char == quote:
                quote = None
        elif char in ("'", '"'):
            quote = char
            current.append(char)
        elif char == ",":
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    if quote is not None:
        raise TeacherError(
            f"line {line_no}, column {column}: unterminated string literal"
        )
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    elif args_str.strip():
        raise TeacherError(
            f"line {line_no}, column {column}: empty predicate argument"
        )
    return parts


def _parse_predicate(
    text: str,
    line_no: int = 1,
    column: int = 1,
) -> Predicate:
    """Parse and validate one predicate call such as ``attacks(target)``."""
    stripped = text.strip()
    m = re.match(r"^([A-Za-z_]\w*)\s*\((.*)\)$", stripped)
    if not m:
        raise TeacherError(
            f"line {line_no}, column {column}: invalid predicate {stripped!r}"
        )
    name = m.group(1)
    if name not in PREDICATE_ARITY:
        raise TeacherError(
            f"line {line_no}, column {column}: unknown predicate {name!r}"
        )
    args_str = m.group(2).strip()
    raw_args = _split_args(args_str, line_no, column) if args_str else []
    args = [_parse_scalar(arg) for arg in raw_args]
    min_arity, max_arity = PREDICATE_ARITY[name]
    if len(args) < min_arity or (max_arity is not None and len(args) > max_arity):
        raise TeacherError(
            f"line {line_no}, column {column}: predicate {name!r} expects "
            f"{min_arity}{'' if max_arity == min_arity else f'..{max_arity}'} "
            f"argument(s), got {len(args)}"
        )
    return Predicate(name=name, args=args)


def _split_conjunction(text: str, line_no: int, column: int) -> list[str]:
    parts = re.split(r"\s+AND\s+", text.strip())
    if any(not part.strip() for part in parts):
        raise TeacherError(
            f"line {line_no}, column {column}: empty predicate conjunction"
        )
    return parts


def parse_rule(text: str) -> RuleAST:
    """Parse a structured teaching rule into a RuleAST.

    Pure deterministic parsing.  Every syntax or validation error includes
    the 1-based line and column.
    """
    # Hardening: cap total rule length.
    if len(text) > MAX_RULE_CHARS:
        raise TeacherError(
            f"line 1, column 1: rule exceeds {MAX_RULE_CHARS} characters"
        )
    raw_lines = text.splitlines()
    lines: list[tuple[int, str]] = []
    for line_no, raw in enumerate(raw_lines, start=1):
        stripped = raw.strip()
        if stripped and not stripped.startswith("#"):
            lines.append((line_no, stripped))
    if not lines:
        raise TeacherError("line 1, column 1: empty rule")

    header_line, header = lines[0]
    m = re.match(r"^concept\s+([A-Za-z_]\w*)\s*:$", header)
    if not m:
        m = re.match(r"^concept\s+([A-Za-z_]\w*)$", header)
    if not m:
        raise TeacherError(
            f"line {header_line}, column 1: invalid rule header {header!r}; "
            "expected 'concept NAME:'"
        )
    concept_name = m.group(1)

    base: str | None = None
    when: list[Predicate] = []
    must_not: list[Predicate] = []
    properties: dict[str, Any] = {}
    actions: list[str] = []
    threshold = 0.3
    seen_sections: set[str] = set()

    for line_no, line in lines[1:]:
        keyword = line.split(None, 1)[0]
        if keyword not in (
            "matches", "when", "must_not", "properties", "actions", "threshold"
        ):
            raise TeacherError(
                f"line {line_no}, column 1: unknown clause {keyword!r}"
            )
        if keyword in seen_sections and keyword not in ("when", "must_not"):
            raise TeacherError(
                f"line {line_no}, column 1: duplicate {keyword!r} clause"
            )
        seen_sections.add(keyword)

        if keyword == "matches":
            m = re.match(r"^matches\s+([A-Za-z_]\w*)\??$", line)
            if not m:
                raise TeacherError(
                    f"line {line_no}, column 1: invalid matches clause {line!r}"
                )
            base = m.group(1)
        elif keyword == "when":
            rest = line[len("when"):].strip()
            if not rest:
                raise TeacherError(
                    f"line {line_no}, column 6: missing predicate after 'when'"
                )
            for part in _split_conjunction(rest, line_no, line.find(rest) + 1):
                # Hardening: cap predicates per rule.
                if len(when) + len(must_not) >= MAX_PREDICATES_PER_RULE:
                    raise TeacherError(
                        f"line {line_no}, column 1: rule exceeds "
                        f"{MAX_PREDICATES_PER_RULE} predicates total"
                    )
                when.append(_parse_predicate(part, line_no, line.find(rest) + 1))
        elif keyword == "must_not":
            rest = line[len("must_not"):].strip()
            if not rest:
                raise TeacherError(
                    f"line {line_no}, column 10: missing predicate after 'must_not'"
                )
            for part in _split_conjunction(rest, line_no, line.find(rest) + 1):
                # Hardening: cap predicates per rule.
                if len(when) + len(must_not) >= MAX_PREDICATES_PER_RULE:
                    raise TeacherError(
                        f"line {line_no}, column 1: rule exceeds "
                        f"{MAX_PREDICATES_PER_RULE} predicates total"
                    )
                must_not.append(_parse_predicate(part, line_no, line.find(rest) + 1))
        elif keyword == "properties":
            rest = line[len("properties"):].strip()
            if not rest:
                raise TeacherError(
                    f"line {line_no}, column 12: missing property list"
                )
            for part in rest.split(","):
                part = part.strip()
                if not part:
                    continue
                if ":" not in part:
                    raise TeacherError(
                        f"line {line_no}, column {line.find(part) + 1}: "
                        f"expected 'KEY: VALUE', got {part!r}"
                    )
                key, value = part.split(":", 1)
                key = key.strip()
                if not re.match(r"^[A-Za-z_]\w*$", key):
                    raise TeacherError(
                        f"line {line_no}, column {line.find(part) + 1}: "
                        f"invalid property name {key!r}"
                    )
                properties[key] = _parse_scalar(value)
        elif keyword == "actions":
            rest = line[len("actions"):].strip()
            if not rest.startswith("[") or not rest.endswith("]"):
                raise TeacherError(
                    f"line {line_no}, column 9: actions must be a [list]"
                )
            inner = rest[1:-1].strip()
            if inner:
                actions = [item.strip() for item in inner.split(",") if item.strip()]
                # Hardening: cap actions per rule.
                if len(actions) > MAX_ACTIONS_PER_RULE:
                    raise TeacherError(
                        f"line {line_no}, column 9: rule exceeds "
                        f"{MAX_ACTIONS_PER_RULE} actions"
                    )
                for action in actions:
                    if not re.match(r"^[A-Za-z_]\w*$", action):
                        raise TeacherError(
                            f"line {line_no}, column 9: invalid action {action!r}"
                        )
        elif keyword == "threshold":
            raw_value = line[len("threshold"):].strip()
            try:
                threshold = float(raw_value)
            except ValueError:
                raise TeacherError(
                    f"line {line_no}, column 11: invalid threshold {raw_value!r}"
                )
            if not math.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
                raise TeacherError(
                    f"line {line_no}, column 11: threshold must be in [0, 1]"
                )

    return RuleAST(
        concept_name=concept_name,
        base=base,
        when=when,
        must_not=must_not,
        properties=properties,
        actions=actions,
        threshold=threshold,
    )


def predicate_to_spec(predicate: Predicate) -> dict[str, Any]:
    """Serialize a predicate as a JSON AST node ``{op, args}`` (Section 9.8)."""
    return {"op": predicate.name, "args": list(predicate.args)}


def predicate_from_spec(spec: dict[str, Any] | Predicate) -> Predicate:
    if isinstance(spec, Predicate):
        return spec
    name = spec.get("op", spec.get("name", ""))
    return Predicate(name=str(name), args=list(spec.get("args", [])))


def rule_to_spec(ast: RuleAST) -> dict[str, Any]:
    """JSON-serializable AST node representation (Section 9.8)."""
    return {
        "op": "rule",
        "concept_name": ast.concept_name,
        "base": ast.base,
        "when": [predicate_to_spec(p) for p in ast.when],
        "must_not": [predicate_to_spec(p) for p in ast.must_not],
        "properties": dict(ast.properties),
        "actions": list(ast.actions),
        "threshold": ast.threshold,
    }


def rule_from_spec(spec: dict[str, Any] | RuleAST) -> RuleAST:
    if isinstance(spec, RuleAST):
        return spec
    return RuleAST(
        concept_name=str(spec.get("concept_name", "")),
        base=spec.get("base"),
        when=[predicate_from_spec(p) for p in spec.get("when", [])],
        must_not=[predicate_from_spec(p) for p in spec.get("must_not", [])],
        properties=dict(spec.get("properties", {}) or {}),
        actions=list(spec.get("actions", []) or []),
        threshold=float(spec.get("threshold", 0.3)),
    )


def _obj_value(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        return obj.get("domain_state", {}).get(key, default)
    if hasattr(obj, key):
        return getattr(obj, key)
    state = getattr(obj, "domain_state", {}) or {}
    if key in state:
        return state[key]
    metadata = getattr(obj, "metadata", {}) or {}
    return metadata.get(key, default)


def _lookup_property(obj: Any, prop: str) -> tuple[bool, Any]:
    """Resolve a simple or dotted property path (e.g. ``obj_1.material.rigid``)."""
    path = str(prop)
    if "." in path:
        head, rest = path.split(".", 1)
        obj_id = str(getattr(obj, "id", ""))
        if head in ("self", "this", "object") or head == obj_id or head.startswith("obj_"):
            path = rest
    current: Any = obj
    for part in path.split("."):
        if isinstance(current, dict):
            if part in current:
                current = current[part]
                continue
            state = current.get("domain_state")
            if isinstance(state, dict) and part in state:
                current = state[part]
                continue
            return False, None
        if part == "supertype":
            value = getattr(current, "supertype", None)
            current = value if value is not None else getattr(current, "class_name", None)
            if current is None:
                return False, None
            continue
        if hasattr(current, part):
            current = getattr(current, part)
            continue
        state = getattr(current, "domain_state", {}) or {}
        metadata = getattr(current, "metadata", {}) or {}
        if part in state:
            current = state[part]
            continue
        if part in metadata:
            current = metadata[part]
            continue
        return False, None
    return True, current


def _parts_of(obj: Any) -> list[Any]:
    for container in (
        getattr(obj, "domain_state", {}) or {},
        getattr(obj, "metadata", {}) or {},
    ):
        for key in ("parts", "components", "members"):
            value = container.get(key) if isinstance(container, dict) else None
            if isinstance(value, (list, tuple)):
                return list(value)
    relations = getattr(obj, "relations", {}) or {}
    for key in ("contains", "has_part"):
        value = relations.get(key)
        if isinstance(value, (list, tuple)):
            return list(value)
    return []


def _part_matches(part: Any, concept: str) -> bool:
    if concept in ("*", "any", "part"):
        return True
    if isinstance(part, str):
        return part == concept or part.split(":")[-1] == concept
    if isinstance(part, dict):
        return part.get("class_name") == concept or part.get("name") == concept or part.get("concept") == concept
    return getattr(part, "class_name", None) == concept or getattr(part, "id", None) == concept


def _evaluate_predicate(
    pred: Predicate,
    obj: Any,
    book: Any = None,
    world: Any = None,
) -> bool:
    """Evaluate a single predicate against an object (v1 registry)."""
    name = pred.name
    args = pred.args

    if name == "shape_similar_to":
        concept_name = str(args[0])
        tol = float(args[1])
        if book is not None and concept_name in getattr(book, "concepts", {}):
            base = book.concepts[concept_name]
            from core.signature import combined_confidence

            signature = _obj_value(obj, "signature", {}) or {}
            valid = _obj_value(obj, "signature_valid", {}) or {}
            score = combined_confidence(
                signature,
                valid,
                base.signature_templates,
                base.signature_valid,
                base.signature_weights,
                base.distance_threshold or 0.3,
            )
            return score > 0.0 and (1.0 - score) <= tol
        state = getattr(obj, "domain_state", {}) or {}
        metadata = getattr(obj, "metadata", {}) or {}
        tokens = set()
        for container in (state, metadata):
            for key in ("shape", "concept", "concepts", "class_name"):
                value = container.get(key)
                if isinstance(value, str):
                    tokens.add(value)
                elif isinstance(value, (list, tuple, set)):
                    tokens.update(str(item) for item in value)
        return concept_name in tokens or getattr(obj, "class_name", None) == concept_name

    if name == "has_part":
        concept = str(args[0])
        min_count = int(args[1]) if len(args) > 1 else 1
        parts = _parts_of(obj)
        return sum(1 for part in parts if _part_matches(part, concept)) >= min_count

    if name == "relation":
        a, rel, b = str(args[0]), str(args[1]), str(args[2])
        obj_id = getattr(obj, "id", None)
        if obj_id is not None and obj_id not in (a, "self", "this") and obj_id != a:
            # The object under evaluation must be one endpoint of the relation.
            if getattr(obj, "class_name", None) not in (a,):
                return False
        relations = getattr(obj, "relations", {}) or {}
        targets = relations.get(rel, [])
        if isinstance(targets, (list, tuple, set)):
            return b in [str(t) for t in targets]
        if isinstance(targets, bool):
            return targets
        state = getattr(obj, "domain_state", {}) or {}
        for container in (state, getattr(obj, "metadata", {}) or {}):
            value = container.get(rel)
            if isinstance(value, (list, tuple, set)) and b in [str(v) for v in value]:
                return True
            if value == b:
                return True
        return False

    if name == "attacks":
        target = str(args[0])
        state = getattr(obj, "domain_state", {}) or {}
        metadata = getattr(obj, "metadata", {}) or {}
        relations = getattr(obj, "relations", {}) or {}
        candidates: list[str] = []
        for rel_key in ("attacks", "attack_targets"):
            value = relations.get(rel_key)
            if isinstance(value, (list, tuple, set)):
                candidates.extend(str(item) for item in value)
        for container in (state, metadata):
            for key in ("attacks", "attack_targets", "targets"):
                value = container.get(key)
                if isinstance(value, str):
                    candidates.append(value)
                elif isinstance(value, (list, tuple, set)):
                    candidates.extend(str(item) for item in value)
                elif isinstance(value, dict):
                    candidates.extend(str(k) for k in value)
        return target in candidates or "*" in candidates

    if name == "in_zone":
        zone = str(args[0])
        state = getattr(obj, "domain_state", {}) or {}
        metadata = getattr(obj, "metadata", {}) or {}
        relations = getattr(obj, "relations", {}) or {}
        values: list[str] = []
        for container in (state, metadata):
            for key in ("zone", "zone_id", "zones"):
                value = container.get(key)
                if isinstance(value, str):
                    values.append(value)
                elif isinstance(value, (list, tuple, set)):
                    values.extend(str(item) for item in value)
        value = relations.get("in_zone")
        if isinstance(value, str):
            values.append(value)
        elif isinstance(value, (list, tuple, set)):
            values.extend(str(item) for item in value)
        return zone in values

    if name == "has_property":
        prop = str(args[0])
        found, value = _lookup_property(obj, prop)
        if not found:
            return False
        if len(args) > 1:
            expected = args[1]
            if isinstance(value, (list, tuple, set)):
                return any(
                    item == expected
                    or str(item).lower() == str(expected).lower()
                    for item in value
                )
            return value == expected or str(value).lower() == str(expected).lower()
        return value is not None and value is not False

    if name == "distance":
        # distance(a, b) is only evaluable with world/object positions; the
        # boolean result is "have comparable positions and are not identical".
        a, b = str(args[0]), str(args[1])
        world_obj = world
        if world_obj is None:
            return False
        objects = getattr(world_obj, "objects", {}) or {}
        left = objects.get(a)
        right = objects.get(b)
        if left is None or right is None or left is right:
            return False
        return True

    if name == "material":
        target = str(args[0]).lower()
        material = getattr(obj, "material", None) or {}
        state = getattr(obj, "domain_state", {}) or {}
        metadata = getattr(obj, "metadata", {}) or {}
        values: list[str] = []
        if isinstance(material, dict):
            values.extend(str(v).lower() for v in material.values())
            values.extend(str(k).lower() for k in material)
        elif material is not None:
            values.append(str(material).lower())
        for container in (state, metadata):
            value = container.get("material")
            if isinstance(value, str):
                values.append(value.lower())
            elif isinstance(value, (list, tuple, set)):
                values.extend(str(v).lower() for v in value)
        return target in values

    if name == "material_of":
        target_obj, target = str(args[0]), str(args[1]).lower()
        obj_id = getattr(obj, "id", None)
        if obj_id != target_obj and str(obj_id) != target_obj:
            return False
        return _evaluate_predicate(Predicate("material", [target]), obj, book, world)

    if name == "has_colors":
        first, second = str(args[0]).lower(), str(args[1]).lower()
        state = getattr(obj, "domain_state", {}) or {}
        metadata = getattr(obj, "metadata", {}) or {}
        colors: set[str] = set()
        for container in (state, metadata):
            value = container.get("colors")
            if isinstance(value, (list, tuple, set)):
                colors.update(str(v).lower() for v in value)
            single = container.get("color")
            if isinstance(single, str):
                colors.add(single.lower())
            for key, item in container.items():
                if "color" in str(key).lower() and isinstance(item, str):
                    colors.add(item.lower())
        return first in colors and second in colors

    if name == "agent_is":
        target_agent = str(args[-1])
        obj_agent = getattr(obj, "agent_id", None)
        if obj_agent is None:
            state = getattr(obj, "domain_state", {}) or {}
            obj_agent = state.get("agent_id")
        if len(args) == 2 and str(args[0]) not in ("self", "this", "object", getattr(obj, "id", "")):
            return False
        return obj_agent == target_agent

    return False


def match_rule_against_object(
    ast: RuleAST,
    obj: Any,
    book: Any = None,
    world: Any = None,
) -> bool:
    """Check if an object matches the rule's when/must_not predicates."""
    for pred in ast.when:
        if not _evaluate_predicate(pred, obj, book, world):
            return False
    for pred in ast.must_not:
        if _evaluate_predicate(pred, obj, book, world):
            return False
    return True


def match_rule_spec(
    spec: dict[str, Any] | RuleAST,
    obj: Any,
    book: Any = None,
    world: Any = None,
) -> bool:
    """Evaluate a persisted rule AST (JSON nodes) against an object.

    Generalised rules carry a ``roles`` list and dotted role property paths
    (e.g. ``obj_1.material.rigid``).  Single-role rules evaluate against
    ``obj`` directly; multi-role rules accept a ``{role: Object}`` mapping.
    """
    if isinstance(spec, dict) and "roles" in spec:
        roles = [str(role) for role in (spec.get("roles") or [])]
        from core.generalize import match_concept_against_objects

        if isinstance(obj, dict) and roles and all(role in obj for role in roles):
            return bool(match_concept_against_objects(spec, obj, book=book))
        if len(roles) == 1:
            return bool(
                match_concept_against_objects(
                    spec, {roles[0]: obj}, book=book
                )
            )
        return False
    ast = rule_from_spec(spec)
    return match_rule_against_object(ast, obj, book, world)


def _object_signature(obj: Any) -> dict[str, list[float]]:
    if isinstance(obj, dict):
        signature = obj.get("signature", {}) or {}
    else:
        signature = getattr(obj, "signature", {}) or {}
    return {
        name: list(value)
        for name, value in signature.items()
        if value is not None
    }


def _safe_log_teacher_discrepancy(memory: Any, **kwargs: Any) -> None:
    """Log a teacher discrepancy without ever masking the teacher result."""
    if memory is None:
        return
    try:
        memory.log_discrepancy(**kwargs)
    except Exception:
        pass


def _compile_rule(
    rule_text: str,
    book: Any,
    bucket_members: list[dict[str, Any]] | None = None,
    positive_example: Any = None,
    negative_examples: list[Any] | None = None,
    bucket: Any = None,
    cluster_id: str | None = None,
    memory: Any = None,
    domain: str = "teacher",
) -> Any:
    ast = parse_rule(rule_text)

    if book is not None and ast.concept_name in book.concepts:
        existing = book.concepts[ast.concept_name]
        if existing.status != "retired":
            raise TeacherError(
                f"line 1, column 1: concept {ast.concept_name!r} already "
                "exists and is active"
            )

    base_properties: dict[str, Any] = {}
    if ast.base and book is not None and ast.base not in ("object", ""):
        base_concept = book.concepts.get(ast.base)
        if base_concept is None:
            raise TeacherError(
                f"line 1, column 1: unknown base concept {ast.base!r}"
            )
        base_properties = dict(base_concept.properties)
        if base_concept.status == "retired":
            raise TeacherError(
                f"line 1, column 1: base concept {ast.base!r} is retired"
            )

    signature_templates: dict[str, list[float]] = {}
    signature_valid: dict[str, bool] = {}
    # One-shot flow (Section 9.5): when a selected positive example is
    # supplied its signature is the template; bucket members provide the
    # cluster template only when no selected example signature is available.
    if positive_example is not None:
        sig = _object_signature(positive_example)
        for ch, vec in sig.items():
            signature_templates[ch] = list(vec)
            signature_valid[ch] = True
    if not signature_templates and bucket_members:
        channel_names: set[str] = set()
        for m in bucket_members:
            channel_names.update((m.get("signature", {}) or {}).keys())
        for ch in sorted(channel_names):
            vecs = [
                m.get("signature", {}).get(ch)
                for m in bucket_members
                if m.get("signature", {}).get(ch) is not None
            ]
            if vecs:
                length = len(vecs[0])
                if any(len(v) != length for v in vecs):
                    continue
                signature_templates[ch] = [
                    sum(float(v[i]) for v in vecs) / len(vecs)
                    for i in range(length)
                ]
                signature_valid[ch] = True

    if positive_example is not None:
        probe = positive_example
        if isinstance(probe, dict):
            class _Probe:
                pass

            obj = _Probe()
            obj.id = probe.get("id", "positive")
            obj.class_name = probe.get("class_name", "UNKNOWN")
            obj.domain_state = dict(probe.get("domain_state", probe))
            obj.metadata = dict(probe.get("metadata", {}))
            obj.relations = dict(probe.get("relations", {}))
            obj.agent_id = probe.get("agent_id")
            obj.signature = dict(probe.get("signature", {}))
            obj.signature_valid = dict(probe.get("signature_valid", {}))
            obj.material = probe.get("material")
            probe = obj
        if not match_rule_against_object(ast, probe, book=book):
            raise TeacherError(
                "positive example does not match rule predicates"
            )

    if negative_examples:
        for index, negative in enumerate(negative_examples):
            probe = negative
            if isinstance(probe, dict):
                class _Probe:
                    pass

                obj = _Probe()
                obj.id = probe.get("id", f"negative_{index}")
                obj.class_name = probe.get("class_name", "UNKNOWN")
                obj.domain_state = dict(probe.get("domain_state", probe))
                obj.metadata = dict(probe.get("metadata", {}))
                obj.relations = dict(probe.get("relations", {}))
                obj.agent_id = probe.get("agent_id")
                obj.signature = dict(probe.get("signature", {}))
                obj.signature_valid = dict(probe.get("signature_valid", {}))
                obj.material = probe.get("material")
                probe = obj
            if match_rule_against_object(ast, probe, book=book):
                label = (
                    negative.get("id", index) if isinstance(negative, dict) else index
                )
                raise TeacherError(
                    f"negative example {label!r} matches rule; rule rejected"
                )

    from core.book import Concept

    now = time.time()
    properties = dict(base_properties)
    properties.update(ast.properties)
    concept = Concept(
        name=ast.concept_name,
        version=1,
        status="active",  # human_taught concepts default to active (Section 6.2)
        source="human_taught",
        class_type="object",
        signature_templates=signature_templates,
        signature_valid=signature_valid,
        signature_weights={},
        distance_threshold=ast.threshold,
        min_confidence=0.5,
        properties=properties,
        allowed_actions=list(ast.actions),
        human_rule=rule_text,
        recognizer_spec=rule_to_spec(ast),
        created_at=now,
        updated_at=now,
    )

    if book is not None:
        book.add(concept)

    if bucket is not None and cluster_id is not None and hasattr(bucket, "mark_taught"):
        bucket.mark_taught(cluster_id)

    if memory is not None:
        from core.memory import Episode

        teach_episode_id = f"teach_{ast.concept_name}"
        episode = Episode(
            id=teach_episode_id,
            timestamp=now,
            domain=domain or "teacher",
            mode="teacher",
            context_tags=[f"taught:{ast.concept_name}"],
            outcome="success",
            thought_chain=[{"rule_ast": rule_to_spec(ast)}],
        )
        memory.add_episode(episode)
        if bucket is not None and cluster_id is not None:
            _safe_log_teacher_discrepancy(
                memory,
                domain=domain or "teacher",
                kind="unknown_object",
                severity="info",
                episode_id=teach_episode_id,
                decision_trace_id=None,
                expected={"object_state": "known"},
                actual={
                    "taught_concept": concept.name,
                    "cluster_id": cluster_id,
                    "concept_version": concept.version,
                },
                context={
                    "concept_name": concept.name,
                    "cluster_id": cluster_id,
                    "bucket_member_count": len(bucket_members or []),
                    "rule": rule_text,
                },
            )

    return concept


def compile_rule(
    rule_text: str,
    book: Any,
    bucket_members: list[dict[str, Any]] | None = None,
    positive_example: Any = None,
    negative_examples: list[Any] | None = None,
    bucket: Any = None,
    cluster_id: str | None = None,
    memory: Any = None,
    domain: str = "teacher",
) -> Any:
    """Compile a teaching rule into an active Concept and add it to the Book.

    Syntax and predicate validation always runs.  Positive/negative examples
    are evaluated when supplied; a failed positive or a matching negative
    rejects the rule with ``TeacherError``.  Bucket members supply the
    signature template (their averaged signatures) or fall back to the
    positive example's signature.

    When ``memory`` is supplied, rejected rules log a ``teacher_rejection``
    discrepancy and teaching a bucket cluster logs an ``unknown_object``
    discrepancy.  Logging never changes the returned concept or raised error.
    """
    try:
        return _compile_rule(
            rule_text,
            book,
            bucket_members=bucket_members,
            positive_example=positive_example,
            negative_examples=negative_examples,
            bucket=bucket,
            cluster_id=cluster_id,
            memory=memory,
            domain=domain,
        )
    except TeacherError as exc:
        if memory is not None:
            _safe_log_teacher_discrepancy(
                memory,
                domain=domain or "teacher",
                kind="teacher_rejection",
                severity="warning",
                expected={"rule_accepted": True},
                actual={
                    "rule_accepted": False,
                    "error": str(exc),
                    "exception_type": type(exc).__name__,
                },
                context={
                    "rule": rule_text,
                    "has_positive_example": positive_example is not None,
                    "negative_example_count": len(negative_examples or []),
                    "has_bucket_members": bool(bucket_members),
                    "bucket": bucket is not None,
                    "cluster_id": cluster_id,
                },
            )
        raise


def teach_instance(
    objects: dict[str, Object],
    label: str,
    book: Any,
    steps: list[int] | None = None,
    min_confidence: float = 0.5,
    memory: Any = None,
    domain: str = "teacher",
) -> dict[str, Concept]:
    """Teach ANYA a concept from a taught instance of N objects over M steps.

    This is the human-in-the-loop induction entry point.  It creates the
    human rule layer (layer_index=0) and ANYA's first deduced layer
    (layer_index=1).  Further layers can be created with ``deduce_from``.

    Parameters
    ----------
    objects : dict[str, Object]
        The taught instance: object_id -> Object.  N may be any number >= 1.
    label : str
        The human-provided name for the concept (e.g. "COLLISION").
    book : Any
        The ObjectBook to add both concepts to.
    steps : list[int] | None
        The projection steps at which the pattern was observed (temporal).
        If None, the concept is static (temporal_horizon = 1).
    min_confidence : float
        Confidence threshold for the proposed concept.
    memory : Any | None
        Optional MemorySystem to log the teaching episode.
    domain : str
        Domain name for episode logging.

    Returns
    -------
    dict[str, Concept]
        {"human": Concept (layer 0), "deduced": Concept (layer 1)}.
    """
    import time as _time
    from core.generalize import generalise_instance

    obj_ids = list(objects.keys())
    if not obj_ids:
        raise TeacherError("teach_instance requires at least one object")
    first_obj = objects[obj_ids[0]]

    from core.book import Concept

    if book is not None and label in book.concepts:
        existing = book.concepts[label]
        raise TeacherError(
            f"concept {label!r} already exists and is "
            f"{existing.status}; choose a new label"
        )

    # ------------------------------------------------------------------
    # Layer 0: Human-created rule (specific instance).
    # ------------------------------------------------------------------
    human_rule_lines: list[str] = []
    target = obj_ids[1] if len(obj_ids) > 1 else "another object"
    human_rule_lines.append(f"when {obj_ids[0]} hits {target}")
    if steps:
        human_rule_lines.append(f"  over steps {steps}")
    human_rule_lines.append(f"then concept = {label}")

    human_concept = Concept(
        name=label,
        version=1,
        status="active",
        source="human_taught",
        class_type="object",
        supertype=first_obj.supertype or first_obj.class_name,
        subtypes=sorted({o.class_name for o in objects.values()}),
        object_slots=len(obj_ids),
        temporal_horizon=len(steps) if steps else 1,
        generalized_from=list(obj_ids),
        proposed_by="human",
        layer_index=0,
        parent_concept=None,
        concept_chain=[label],
        layer="human",
        human_rule="\n".join(human_rule_lines),
        recognizer_spec=None,
        allowed_actions=[],
        min_confidence=min_confidence,
        distance_threshold=0.3,
        created_at=_time.time(),
        updated_at=_time.time(),
    )

    # ------------------------------------------------------------------
    # Layer 1: ANYA's first deduced generalisation.
    # ------------------------------------------------------------------
    deduced_concept = generalise_instance(
        objects=objects,
        label=label,
        steps=steps,
        min_confidence=min_confidence,
    )
    deduced_concept.status = "provisional"
    deduced_concept.proposed_by = "induction"
    deduced_concept.layer_index = 1
    deduced_concept.parent_concept = label
    deduced_concept.concept_chain = [label, label]
    deduced_concept.layer = "deduced"
    # Unique name per layer so the book does not overwrite earlier layers.
    deduced_concept.name = f"{label}::L1"

    # Add both to the book.
    if book is not None:
        book.add(human_concept)
        book.add(deduced_concept)

    # Log the teaching episode for provenance.
    if memory is not None:
        from core.memory import Episode

        teach_episode_id = f"teach_induction_{label}"
        episode = Episode(
            id=teach_episode_id,
            timestamp=_time.time(),
            domain=domain or "teacher",
            mode="teacher",
            context_tags=[f"taught_induction:{label}"],
            outcome="success",
            thought_chain=[
                {
                    "label": label,
                    "layer_index": human_concept.layer_index,
                    "layer": human_concept.layer,
                    "object_slots": human_concept.object_slots,
                    "human_rule": human_concept.human_rule,
                },
                {
                    "label": label,
                    "layer_index": deduced_concept.layer_index,
                    "layer": deduced_concept.layer,
                    "object_slots": deduced_concept.object_slots,
                    "temporal_horizon": deduced_concept.temporal_horizon,
                    "generalized_from": deduced_concept.generalized_from,
                    "parent_concept": deduced_concept.parent_concept,
                    "concept_chain": deduced_concept.concept_chain,
                    "human_rule": deduced_concept.human_rule,
                }
            ],
        )
        try:
            memory.add_episode(episode)
        except Exception:
            pass

    return {"human": human_concept, "deduced": deduced_concept}


def deduce_from(
    parent_concept: Concept,
    objects: dict[str, Object],
    book: Any,
    label: str | None = None,
    steps: list[int] | None = None,
    min_confidence: float = 0.5,
    max_layers: int = 3,
) -> Concept:
    """Create the next deduction layer (layer_index = parent + 1) from an
    existing concept.

    This allows ANYA to chain deductions: human rule (layer 0) -> deduced
    (layer 1) -> deduced again (layer 2) -> ... up to ``max_layers``.

    Raises
    ------
    ValueError
        If the next layer would exceed ``max_layers``.
    """
    import time as _time
    from core.generalize import generalise_instance

    label = label or parent_concept.name
    try:
        parent_layer = int(parent_concept.layer_index or 0)
    except (TypeError, ValueError):
        parent_layer = 0
    next_index = parent_layer + 1
    if max_layers is not None and next_index > int(max_layers):
        raise ValueError(
            f"deduction layer {next_index} exceeds max_layers={int(max_layers)}"
        )

    deduced = generalise_instance(
        objects=objects,
        label=label,
        steps=steps,
        min_confidence=min_confidence,
    )

    deduced.status = "provisional"
    deduced.proposed_by = "induction"
    deduced.layer_index = next_index
    deduced.parent_concept = parent_concept.name
    deduced.layer = "deduced"
    # Unique name per layer so the book does not overwrite earlier layers.
    base_label = re.sub(r"::L\d+(?:::\d+)?$", "", str(label)) or str(label)
    deduced.concept_chain = list(parent_concept.concept_chain) + [base_label]
    candidate_name = f"{base_label}::L{next_index}"
    if book is not None:
        concepts = getattr(book, "concepts", {})
        existing = concepts.get(candidate_name)
        if existing is not None:
            try:
                existing_layer = int(getattr(existing, "layer_index", -1))
            except (TypeError, ValueError):
                existing_layer = -1
            same_lineage = (
                getattr(existing, "proposed_by", None) == "induction"
                and getattr(existing, "layer", None) == "deduced"
                and existing_layer == next_index
                and getattr(existing, "parent_concept", None) == parent_concept.name
            )
            if same_lineage:
                return existing
            suffix = 2
            base_candidate = candidate_name
            while candidate_name in concepts:
                candidate_name = f"{base_candidate}::{suffix}"
                suffix += 1
    deduced.name = candidate_name

    if book is not None:
        book.add(deduced)

    return deduced
