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
"""Pure-pygame Deductive Reasoning Visualiser — no PySide6 needed.

Renders the road-intersection scene, concept layer tree, predicate trace
and the live concept chain evaluation all in one pygame window.

Controls:
  SPACE        — toggle positive/negative case
  LEFT/RIGHT   — move car (or A/D)
  UP/DOWN      — move pedestrian y position
  P            — save screenshot to demos/frames/
  R            — reset car position
  Q / ESC      — quit

Run:
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/visualize_deduction_pygame.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pygame

from core.generalize import evaluate_concept_chain
from demos.visualize_concept_interaction import (
    CANVAS_W,
    SCENE_H,
    COL_BG,
    COL_BAD,
    COL_BORDER,
    COL_COMPOSED,
    COL_DEDUCED,
    COL_GOOD,
    COL_HUD_DIM,
    COL_HUD_TEXT,
    COL_HUMAN,
    COL_PANEL_BG,
    COL_WARN,
    ConceptPipelineResult,
    ConceptSceneRenderer,
    build_attribute_flow_text,
    _qcol,
)

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
WIN_W = 1480
WIN_H = 820
HUD_X = CANVAS_W + 14
HUD_W = WIN_W - HUD_X - 14
FONT_NAME = "monospace"

OUT_DIR = REPO_ROOT / "demos" / "frames"
OUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def _render_concept_tree_lines(book, root_name: str, indent: str = "",
                                _is_last: bool = True) -> list[str]:
    """ASCII concept layer tree (same output as concept_interaction.py)."""
    lines: list[str] = []
    concept = book.concepts.get(root_name)
    if concept is None:
        return lines
    connector = "└── " if _is_last else "├── "
    lines.append(f"{indent}{connector}{concept.name}  [{concept.layer}]  {concept.status}")

    if concept.composition:
        bases = concept.composition.get("bases", [])
        child_indent = indent + ("    " if _is_last else "│   ")
        op = concept.composition.get("operator", "AND")
        lines.append(f"{child_indent}├─ composition {op}")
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
                sp = "    " if is_last_child else "│   "
                lines.append(f"{child_indent}│   {sp}└─ role_map: {{{map_str}}}")
        return lines

    if concept.parent_concept:
        parent = book.concepts.get(concept.parent_concept)
        if parent:
            child_indent = indent + ("    " if _is_last else "│   ")
            lines.append(f"{child_indent}└─ parent: {parent.name}  [{parent.layer}]")
            if parent.parent_concept:
                lines.extend(_render_concept_tree_lines(
                    book, parent.name, child_indent + "  ", True))
    return lines


def _build_predicate_lines(data: ConceptPipelineResult, show_negative: bool) -> list[str]:
    """Build predicate-level trace lines."""
    lines: list[str] = []
    bound = data.neg_bound if show_negative else data.pos_bound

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

        spec = concept.recognizer_spec
        if spec and isinstance(spec, dict) and "roles" in spec:
            from core.generalize import match_concept_against_objects
            for pred in spec.get("when", []):
                op = pred.get("op", "?")
                args = pred.get("args", [])
                mini = {"op": "rule", "roles": spec.get("roles", []),
                        "when": [pred], "must_not": [],
                        "properties": {}, "actions": [], "threshold": 0.3}
                try:
                    ok = match_concept_against_objects(mini, bound, book=data.book)
                except Exception:
                    ok = False
                icon = "✓" if ok else "✗"
                lines.append(f"  {icon} {op}({', '.join(str(a) for a in args)})")

        lines.append("")

    lines.append("── Relations ──")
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


# ---------------------------------------------------------------------------
# Main visualiser
# ---------------------------------------------------------------------------

def main() -> None:
    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("ANYA — Deductive Reasoning Visualiser (pygame)")
    clock = pygame.time.Clock()

    font_big = pygame.font.SysFont(FONT_NAME, 16)
    font = pygame.font.SysFont(FONT_NAME, 14)
    font_small = pygame.font.SysFont(FONT_NAME, 12)
    font_tiny = pygame.font.SysFont(FONT_NAME, 10)

    data = ConceptPipelineResult()
    scene_surf = pygame.Surface((CANVAS_W, SCENE_H))
    renderer = ConceptSceneRenderer(scene_surf, data)

    show_negative = False
    car_x_offset = 0.0  # metres offset from default car position
    ped_y_offset = 0.0
    running = True
    screenshot_counter = 0

    def render_all():
        nonlocal screenshot_counter

        # Scene
        renderer.render(show_negative=show_negative)
        screen.blit(scene_surf, (0, 0))

        # Right panel background
        pygame.draw.rect(screen, COL_PANEL_BG,
                         pygame.Rect(HUD_X - 6, 0, HUD_W + 6, WIN_H))
        pygame.draw.line(screen, COL_BORDER, (HUD_X - 6, 0), (HUD_X - 6, WIN_H), 2)

        matched = data.neg_matched if show_negative else data.pos_matched
        trace = data.neg_trace if show_negative else data.pos_trace
        bound = data.neg_bound if show_negative else data.pos_bound
        case_label = "NEGATIVE" if show_negative else "POSITIVE"
        case_col = COL_BAD if show_negative else COL_GOOD

        x = HUD_X + 6
        y = 10
        line_h = 20

        # ── Title ──
        t = font_big.render("Deductive Intersection", True, COL_HUD_TEXT)
        screen.blit(t, (x, y)); y += 28

        t = font_small.render("APPROACHES(obj_1, obj_2)", True, COL_HUD_DIM)
        screen.blit(t, (x, y)); y += 16
        t = font_small.render("  ∧ BLOCKS(obj_3, obj_2)", True, COL_HUD_DIM)
        screen.blit(t, (x, y)); y += 16
        t = font_small.render("  → STOPS_AT(obj_1, obj_2, obj_3)", True, COL_COMPOSED)
        screen.blit(t, (x, y)); y += 26

        # ── Case & result ──
        match_text = f"Case: {case_label}  {'✓ MATCH' if matched else '✗ NO MATCH'}"
        t = font.render(match_text, True, case_col)
        screen.blit(t, (x, y)); y += 24

        # ── Chain trace ──
        chain_text = f"Chain: {' → '.join(trace)}"
        t = font_small.render(chain_text, True, COL_HUD_TEXT)
        screen.blit(t, (x, y)); y += 22

        # ── Concept status ──
        t = font_small.render("Concept status:", True, COL_HUD_TEXT)
        screen.blit(t, (x, y)); y += 18

        concept_ok = {
            "APPROACHES": True,
            "APPROACHES::L1": True,
            "BLOCKS": True,
            "BLOCKS::L1": matched or not show_negative,
            "STOPS_AT": matched,
        }
        for cname in ["APPROACHES", "APPROACHES::L1", "BLOCKS", "BLOCKS::L1", "STOPS_AT"]:
            c = data.book.concepts.get(cname)
            layer = c.layer if c else "?"
            status = c.status if c else "?"
            ok = concept_ok.get(cname, False)
            icon = "✓" if ok else "✗"
            col = COL_GOOD if ok else COL_BAD
            t = font_small.render(f"  {icon} {cname:<16} [{layer:<8}] {status}", True, col)
            screen.blit(t, (x, y)); y += 16

        y += 4

        # ── Bound objects ──
        t = font_small.render("Bound objects:", True, COL_HUD_TEXT)
        screen.blit(t, (x, y)); y += 16
        for role, obj in bound.items():
            rels = "; ".join(f"{k}→{v}" for k, v in (obj.relations or {}).items())
            t = font_tiny.render(f"  {role} = {obj.id:<14} rels: {rels}", True, COL_HUD_DIM)
            screen.blit(t, (x, y)); y += 14

        y += 4

        # ── Why no match ──
        if not matched:
            t = font_small.render("Why no match:", True, COL_WARN)
            screen.blit(t, (x, y)); y += 16
            if not concept_ok.get("BLOCKS::L1", False):
                t = font_tiny.render("  BLOCKS::L1: no 'blocks' relation", True, COL_BAD)
                screen.blit(t, (x, y)); y += 14
            t = font_tiny.render("  Composition AND → STOPS_AT fails", True, COL_BAD)
            screen.blit(t, (x, y)); y += 16

        y += 4

        # ── Composition rule ──
        t = font_small.render("Composition rule:", True, COL_COMPOSED)
        screen.blit(t, (x, y)); y += 18
        comp = data.composed.composition
        t = font_tiny.render(f"  STOPS_AT := {comp['operator']} of {comp['bases']}", True, COL_HUD_TEXT)
        screen.blit(t, (x, y)); y += 14
        role_map = comp["parameters"]["role_map"]
        for base_name, mapping in role_map.items():
            map_str = ", ".join(f"{k}←{v}" for k, v in mapping.items())
            t = font_tiny.render(f"    {base_name}: {{{map_str}}}", True, COL_HUD_DIM)
            screen.blit(t, (x, y)); y += 12

        y += 8

        # ── Concept Layer Tree ──
        t = font_small.render("Concept Layer Tree:", True, COL_DEDUCED)
        screen.blit(t, (x, y)); y += 16
        tree_lines = _render_concept_tree_lines(data.book, "STOPS_AT")
        for line in tree_lines:
            t = font_tiny.render(f"  {line}", True, COL_HUD_DIM)
            screen.blit(t, (x, y)); y += 12
            if y > WIN_H - 120:
                break

        y += 8

        # ── Attribute flow: attributes → predicates → concepts ──
        sep_y = WIN_H - 210
        pygame.draw.line(screen, COL_BORDER, (x, sep_y), (HUD_X + HUD_W - 10, sep_y), 1)
        t = font_small.render("Attribute Flow (↓)", True, COL_DEDUCED)
        screen.blit(t, (x, sep_y + 6))

        bound = data.neg_bound if show_negative else data.pos_bound
        flow_lines: list[str] = []
        for cname in ["APPROACHES::L1", "BLOCKS::L1", "STOPS_AT"]:
            flow_lines.extend(build_attribute_flow_text(
                cname, data.book, bound, composed_concept=data.composed,
            ))
            flow_lines.append("")
        py = sep_y + 26
        for line in flow_lines[-18:]:  # show last 18 lines
            col = COL_HUD_TEXT
            if line.startswith("▸"):
                col = COL_DEDUCED
            elif "✓ MATCHED" in line:
                col = COL_GOOD
            elif "NOT MATCHED" in line:
                col = COL_BAD
            elif "✓" in line:
                col = COL_GOOD
            elif "✗" in line:
                col = COL_BAD
            t = font_tiny.render(f"  {line}", True, col)
            screen.blit(t, (x, py))
            py += 11

        # ── Controls hint ──
        hint_y = WIN_H - 20
        t = font_tiny.render(
            "SPACE: toggle  ←→: car  ↑↓: ped  P: screenshot  Q: quit",
            True, COL_HUD_DIM,
        )
        screen.blit(t, (x, hint_y))

        # ── Ego position label ──
        ego_pos = bound["obj_1"].space["position"] if bound["obj_1"].space else [0, 0]
        pos_text = f"car @ x={float(ego_pos[0]):.1f}m"
        t = font_tiny.render(pos_text, True, COL_HUD_TEXT)
        screen.blit(t, (HUD_X + HUD_W - t.get_width() - 6, 10))

        pygame.display.flip()

    # ── Main loop ──
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False

                elif event.key == pygame.K_SPACE:
                    show_negative = not show_negative
                    render_all()

                elif event.key in (pygame.K_LEFT, pygame.K_a):
                    car_x_offset -= 1.0
                    _update_position(data, car_x_offset, ped_y_offset)
                    render_all()

                elif event.key in (pygame.K_RIGHT, pygame.K_d):
                    car_x_offset += 1.0
                    _update_position(data, car_x_offset, ped_y_offset)
                    render_all()

                elif event.key in (pygame.K_UP, pygame.K_w):
                    ped_y_offset += 0.5
                    _update_position(data, car_x_offset, ped_y_offset)
                    render_all()

                elif event.key in (pygame.K_DOWN, pygame.K_s):
                    ped_y_offset -= 0.5
                    _update_position(data, car_x_offset, ped_y_offset)
                    render_all()

                elif event.key == pygame.K_r:
                    car_x_offset = 0.0
                    ped_y_offset = 0.0
                    _update_position(data, car_x_offset, ped_y_offset)
                    render_all()

                elif event.key == pygame.K_p:
                    screenshot_counter += 1
                    path = OUT_DIR / f"deduction_frame_{screenshot_counter:03d}.png"
                    pygame.image.save(screen, str(path))
                    print(f"Saved: {path}")

        clock.tick(30)

    pygame.quit()


def _update_position(data: ConceptPipelineResult, car_dx: float,
                     ped_dy: float) -> None:
    """Update car/ped positions and re-evaluate concept chain."""
    if data.pos_car.space:
        data.pos_car.space["position"][0] = car_dx
    if data.pos_ped.space:
        data.pos_ped.space["position"][1] = 4.0 + ped_dy
    if data.neg_ped.space:
        data.neg_ped.space["position"][1] = -4.0 + ped_dy

    # Re-evaluate
    d = data
    d.pos_matched, d.pos_trace = evaluate_concept_chain(
        d.composed, d.pos_bound, d.book, max_layers=3,
    )
    d.neg_matched, d.neg_trace = evaluate_concept_chain(
        d.composed, d.neg_bound, d.book, max_layers=3,
    )


if __name__ == "__main__":
    main()