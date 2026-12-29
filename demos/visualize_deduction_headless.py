#!/usr/bin/env python3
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
"""Headless renderer for the deductive visualiser — saves frames as PNG images.

No GUI needed.  Renders the intersection scene, concept chain evaluation,
and predicate trace to PNG files so you can inspect the output.

Run:

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/visualize_deduction_headless.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pygame

from demos.visualize_concept_interaction import (
    CANVAS_W,
    SCENE_H,
    ConceptPipelineResult,
    ConceptSceneRenderer,
    build_attribute_flow_text,
)

OUT_DIR = REPO_ROOT / "demos" / "frames"
OUT_DIR.mkdir(exist_ok=True)


def _render_concept_tree_text(book, root_name: str, indent: str = "",
                               _is_last: bool = True) -> list[str]:
    """Build an ASCII tree of the concept layer chain (same as concept_interaction.py)."""
    lines: list[str] = []
    concept = book.concepts.get(root_name)
    if concept is None:
        return lines
    layer_tag = concept.layer
    status_tag = concept.status
    connector = "└── " if _is_last else "├── "
    lines.append(f"{indent}{connector}{concept.name}  [{layer_tag}]  status={status_tag}")

    if concept.composition:
        bases = concept.composition.get("bases", [])
        child_indent = indent + ("    " if _is_last else "│   ")
        lines.append(f"{child_indent}├─ composition {concept.composition.get('operator', 'AND')}")
        role_map = concept.composition.get("parameters", {}).get("role_map", {})
        for i, base in enumerate(bases):
            child = book.concepts.get(base)
            if child is None:
                base_conn = "└── " if i == len(bases) - 1 else "├── "
                lines.append(f"{child_indent}│   {base_conn}{base}  [missing]")
                continue
            is_last_child = i == len(bases) - 1
            base_conn = "└── " if is_last_child else "├── "
            lines.append(f"{child_indent}│   {base_conn}{base}  [{child.layer}]")
            mapping = role_map.get(base, role_map.get(child.name, {}))
            if mapping:
                map_str = ", ".join(f"{k}←{v}" for k, v in mapping.items())
                lines.append(f"{child_indent}│   {'    ' if is_last_child else '│   '}└─ role_map: {{{map_str}}}")
        return lines

    if concept.parent_concept:
        parent = book.concepts.get(concept.parent_concept)
        if parent:
            child_indent = indent + ("    " if _is_last else "│   ")
            lines.append(f"{child_indent}└─ parent: {parent.name}  [{parent.layer}]")
            if parent.parent_concept:
                lines.extend(_render_concept_tree_text(
                    book, parent.name, child_indent + "  ", True
                ))
    return lines


def _predicate_trace_text(data: ConceptPipelineResult, show_negative: bool) -> list[str]:
    """Build predicate-level trace as text lines."""
    lines: list[str] = []
    lines.append("── Predicate Evaluation ──")
    lines.append("")

    for cname in ["STOPS_AT", "APPROACHES::L1", "BLOCKS::L1"]:
        concept = data.book.concepts.get(cname)
        if concept is None:
            continue
        lines.append(f"▸ {cname}  [{concept.layer}]")

        if concept.composition:
            op = concept.composition.get("operator", "AND")
            bases = concept.composition.get("bases", [])
            lines.append(f"  Composition: {op}  bases={bases}")
            role_map = concept.composition.get("parameters", {}).get("role_map", {})
            for bn in bases:
                m = role_map.get(bn, {})
                if m:
                    lines.append(f"    {bn} role_map: {m}")
            lines.append("")

        spec = concept.recognizer_spec
        if spec and isinstance(spec, dict) and "roles" in spec:
            bound = data.neg_bound if show_negative else data.pos_bound
            for pred in spec.get("when", []):
                op = pred.get("op", "?")
                args = pred.get("args", [])
                # Quick eval
                from core.generalize import match_concept_against_objects
                mini_spec = {
                    "op": "rule", "roles": spec.get("roles", []),
                    "when": [pred], "must_not": [],
                    "properties": {}, "actions": [], "threshold": 0.3,
                }
                try:
                    ok = match_concept_against_objects(mini_spec, bound, book=data.book)
                except Exception:
                    ok = False
                icon = "✓" if ok else "✗"
                lines.append(f"  {icon} {op}({', '.join(str(a) for a in args)})")
            lines.append("")

    # Relation checks
    lines.append("── Relation Checks ──")
    bound = data.neg_bound if show_negative else data.pos_bound
    for role, obj in bound.items():
        if obj.relations:
            for rel, targets in obj.relations.items():
                if isinstance(targets, (list, tuple)):
                    for t in targets:
                        lines.append(f"  ✓ {role}.{rel} → {t}")
                else:
                    lines.append(f"  ✓ {role}.{rel} → {targets}")
        else:
            lines.append(f"  ✗ {role} has no relations")

    return lines


def main() -> None:
    pygame.init()
    data = ConceptPipelineResult()
    surface = pygame.Surface((CANVAS_W, SCENE_H))
    renderer = ConceptSceneRenderer(surface, data)

    # ── Positive case ──
    renderer.render(show_negative=False)
    pos_path = OUT_DIR / "positive_case.png"
    pygame.image.save(surface, str(pos_path))
    print(f"Saved: {pos_path}")

    # ── Negative case ──
    renderer.render(show_negative=True)
    neg_path = OUT_DIR / "negative_case.png"
    pygame.image.save(surface, str(neg_path))
    print(f"Saved: {neg_path}")

    # ── Print text report ──
    print()
    print("=" * 66)
    print("DEDUCTIVE REASONING — CONCEPT INTERACTION REPORT")
    print("=" * 66)
    print()

    # Positive case
    print("── POSITIVE CASE (pedestrian BLOCKS intersection) ──")
    print(f"  STOPS_AT matched:  {data.pos_matched}")
    print(f"  Chain trace:       {' → '.join(data.pos_trace)}")
    print()
    for role, obj in data.pos_bound.items():
        rels = "; ".join(f"{k}→{v}" for k, v in (obj.relations or {}).items())
        print(f"  {role}: {obj.id} ({obj.class_name})  rels: {rels}")
    print()

    # Negative case
    print("── NEGATIVE CASE (pedestrian does NOT block) ──")
    print(f"  STOPS_AT matched:  {data.neg_matched}")
    print(f"  Chain trace:       {' → '.join(data.neg_trace)}")
    print()
    for role, obj in data.neg_bound.items():
        rels = "; ".join(f"{k}→{v}" for k, v in (obj.relations or {}).items())
        print(f"  {role}: {obj.id} ({obj.class_name})  rels: {rels}")
    print()

    # Why negative fails
    print("── WHY NEGATIVE FAILS ──")
    print("  BLOCKS::L1 requires: obj_1.relations.blocks contains obj_2")
    print("  pedestrian_3 has no 'blocks' relation")
    print("  → BLOCKS::L1 fails → composition AND fails → STOPS_AT not matched")
    print()

    # Composition rule
    print("── COMPOSITION RULE ──")
    comp = data.composed.composition
    print(f"  STOPS_AT := {comp['operator']} of {comp['bases']}")
    role_map = comp["parameters"]["role_map"]
    for base_name, mapping in role_map.items():
        print(f"    {base_name}: {mapping}")
    print()

    # Concept layer tree
    print("── CONCEPT LAYER TREE ──")
    tree_lines = _render_concept_tree_text(data.book, "STOPS_AT")
    for line in tree_lines:
        print(f"  {line}")
    print()

    # Attribute flow: attributes → predicates → concepts
    print("── ATTRIBUTE FLOW ──")
    print("  How object attributes join into predicates and compose into concepts")
    print()
    bound = data.pos_bound
    for cname in ["APPROACHES::L1", "BLOCKS::L1", "STOPS_AT"]:
        flow_lines = build_attribute_flow_text(
            cname, data.book, bound, composed_concept=data.composed,
        )
        for line in flow_lines:
            print(f"  {line}")
        print()

    # All concepts in book
    print("── ALL CONCEPTS IN OBJECT BOOK ──")
    for cname in sorted(data.book.concepts):
        c = data.book.concepts[cname]
        print(f"  {cname:<20} layer={c.layer:<8} "
              f"layer_index={c.layer_index}  status={c.status}")
    print()

    print("=" * 66)
    print(f"Frames saved to {OUT_DIR}/")
    print("=" * 66)


if __name__ == "__main__":
    main()