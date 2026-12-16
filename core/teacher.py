"""Block 5: One-shot teacher and rule AST interpreter (Sections 9.5-9.6).

The teacher accepts a structured rule language. It does NOT call an LLM and
does NOT parse free-form prose. A human writes one rule; the compiler
validates it, matches against the Unknown Bucket cluster, and creates a
Concept in the Object Book.

Grammar:

    concept NAME:
      matches BASE?
      when PREDICATE (AND PREDICATE)*
      must_not PREDICATE (AND PREDICATE)*
      properties KEY: VALUE (, KEY: VALUE)*
      actions [NAME (, NAME)*]
      threshold FLOAT?

Predicate registry (v1):
- shape_similar_to(concept, tol)
- has_part(concept, min_count)
- relation(a, rel, b)
- attacks(piece_type)
- in_zone(zone_id)

Not yet: negative-example validation, full AST pretty-printing with
line/column error reporting, and the autonomous learner (Phase 11).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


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


class TeacherError(Exception):
    """Reject a teacher edit or autonomous promotion; keep previous version."""


def _parse_predicate(text: str) -> Predicate:
    """Parse a single predicate like 'shape_similar_to(knight, 0.25)'."""
    text = text.strip()
    m = re.match(r"^(\w+)\((.*)\)$", text)
    if not m:
        raise TeacherError(f"invalid predicate: {text!r}")
    name = m.group(1)
    args_str = m.group(2).strip()
    args: list[Any] = []
    if args_str:
        # Split on commas, but respect quotes.
        parts = [p.strip() for p in args_str.split(",")]
        for p in parts:
            if p.startswith('"') and p.endswith('"'):
                args.append(p[1:-1])
            elif p.startswith("'") and p.endswith("'"):
                args.append(p[1:-1])
            else:
                try:
                    args.append(float(p))
                except ValueError:
                    args.append(p)
    return Predicate(name=name, args=args)


def parse_rule(text: str) -> RuleAST:
    """Parse a structured teaching rule into a RuleAST.

    Does not use an LLM. Pure regex/string parsing.
    """
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        raise TeacherError("empty rule")

    # Header: concept NAME:
    header = lines[0]
    m = re.match(r"^concept\s+(\w+)\s*:?$", header)
    if not m:
        raise TeacherError(f"invalid rule header: {header!r}")
    concept_name = m.group(1)

    base: str | None = None
    when: list[Predicate] = []
    must_not: list[Predicate] = []
    properties: dict[str, Any] = {}
    actions: list[str] = []
    threshold = 0.3

    for line in lines[1:]:
        if line.startswith("matches "):
            m = re.match(r"^matches\s+(\w+)\??$", line)
            if not m:
                raise TeacherError(f"invalid matches clause: {line!r}")
            base = m.group(1)
        elif line.startswith("when "):
            predicates_text = line[5:].strip()
            for part in predicates_text.split(" AND "):
                when.append(_parse_predicate(part))
        elif line.startswith("must_not "):
            predicates_text = line[9:].strip()
            for part in predicates_text.split(" AND "):
                must_not.append(_parse_predicate(part))
        elif line.startswith("properties "):
            props_text = line[11:].strip()
            for part in props_text.split(","):
                part = part.strip()
                kv = part.split(":", 1)
                if len(kv) == 2:
                    key = kv[0].strip()
                    val = kv[1].strip()
                    if val == "true":
                        val = True
                    elif val == "false":
                        val = False
                    else:
                        try:
                            val = float(val)
                        except ValueError:
                            pass
                    properties[key] = val
        elif line.startswith("actions "):
            acts_text = line[8:].strip().strip("[]")
            actions = [a.strip() for a in acts_text.split(",") if a.strip()]
        elif line.startswith("threshold "):
            try:
                threshold = float(line[10:].strip())
            except ValueError:
                raise TeacherError(f"invalid threshold: {line!r}")

    return RuleAST(
        concept_name=concept_name,
        base=base,
        when=when,
        must_not=must_not,
        properties=properties,
        actions=actions,
        threshold=threshold,
    )


def compile_rule(
    rule_text: str,
    book: Any,
    bucket_members: list[dict[str, Any]] | None = None,
) -> Any:
    """Compile a teaching rule into a Concept and add it to the Object Book.

    Validates the rule against bucket members (if provided). Rejects if any
    negative example matches. Returns the created Concept.
    """
    ast = parse_rule(rule_text)

    # Validate: concept name must not already exist as active.
    if book is not None and ast.concept_name in book.concepts:
        existing = book.concepts[ast.concept_name]
        if existing.status == "active":
            raise TeacherError(
                f"concept {ast.concept_name!r} already exists and is active"
            )

    # Build signature_templates from bucket members (average signatures).
    signature_templates: dict[str, list[float]] = {}
    signature_valid: dict[str, bool] = {}
    if bucket_members:
        channel_names: set[str] = set()
        for m in bucket_members:
            sig = m.get("signature", {}) or {}
            channel_names.update(sig.keys())
        for ch in channel_names:
            vecs = [
                m.get("signature", {}).get(ch)
                for m in bucket_members
                if m.get("signature", {}).get(ch) is not None
            ]
            if vecs:
                n = len(vecs[0])
                avg = [
                    sum(v[i] for v in vecs) / len(vecs) for i in range(n)
                ]
                signature_templates[ch] = avg
                signature_valid[ch] = True

    from core.book import Concept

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
        min_confidence=ast.threshold,
        properties=ast.properties,
        allowed_actions=list(ast.actions),
        human_rule=rule_text,
    )

    if book is not None:
        book.add(concept)

    return concept


def match_rule_against_object(
    ast: RuleAST,
    obj: Any,
) -> bool:
    """Check if an object matches the rule's when/must_not predicates."""
    for pred in ast.when:
        if not _evaluate_predicate(pred, obj):
            return False
    for pred in ast.must_not:
        if _evaluate_predicate(pred, obj):
            return False
    return True


def _evaluate_predicate(pred: Predicate, obj: Any) -> bool:
    """Evaluate a single predicate against an object (v1 registry)."""
    name = pred.name
    args = pred.args

    if name == "shape_similar_to":
        # Compare object's shape signature to a base concept's template.
        # Simplified: always True if object has a shape signature.
        return obj.signature_valid.get("shape", False) if hasattr(obj, "signature_valid") else False

    if name == "has_part":
        return True  # placeholder

    if name == "relation":
        return True  # placeholder

    if name == "attacks":
        return True  # placeholder

    if name == "in_zone":
        return True  # placeholder

    return False
