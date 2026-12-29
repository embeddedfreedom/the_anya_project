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
"""Deductive Intersection Visualiser — PySide6 + pygame.

Renders a road-intersection scene and shows the deductive concept chain
(APPROACHES ∧ BLOCKS → STOPS_AT) being evaluated in real time.

The car approaches the intersection while a pedestrian blocks the crosswalk.
The concept chain evaluates whether STOPS_AT applies.  The HUD shows each
concept's match status and the chain trace.

Run:

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/visualize_concept_interaction.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pygame

try:  # Qt is optional so headless/pygame demos can import shared helpers
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QImage, QPixmap
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QFrame,
        QHBoxLayout,
        QLabel,
        QPushButton,
        QSlider,
        QTabWidget,
        QTextEdit,
        QTreeWidget,
        QTreeWidgetItem,
        QVBoxLayout,
        QWidget,
    )
    _QT_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without PySide6
    _QT_AVAILABLE = False
    Qt = QTimer = QImage = QPixmap = None

    class _MissingQt:  # stand-in base so the module still imports
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError(
                "PySide6 is required for the interactive Qt visualiser; "
                "use visualize_deduction_headless.py or "
                "visualize_deduction_pygame.py instead."
            )

    QApplication = QCheckBox = QFrame = QHBoxLayout = QLabel = QPushButton = (
        QSlider
    ) = QTabWidget = QTextEdit = QTreeWidget = QTreeWidgetItem = (
        QVBoxLayout
    ) = QWidget = _MissingQt

from core.book import Concept, ObjectBook
from core.generalize import evaluate_concept_chain
from core.object import Object
from core.teacher import teach_instance

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CANVAS_W = 820
SCENE_H = 420
HUD_W = 380
X_SCALE = 6.0
Y_SCALE = 12.0
ROAD_HALF = 28.0
ROAD_LEFT = 30
ROAD_RIGHT = CANVAS_W - 30
ROAD_TOP = int(SCENE_H / 2 - ROAD_HALF * Y_SCALE)
ROAD_BOT = int(SCENE_H / 2 + ROAD_HALF * Y_SCALE)
INTERSECTION_X = 36.0  # metres from left
CROSS_PX = int(ROAD_LEFT + INTERSECTION_X * X_SCALE)
CROSS_HALF = int(3.0 * X_SCALE)
CROSS_TOP = 10
CROSS_BOT = SCENE_H - 10
DEST_X = 60.0  # metres

# Colours (RGBA tuples for pygame)
COL_BG = (14, 22, 27)
COL_ROAD = (42, 45, 54)
COL_ROAD_CROSS = (50, 53, 62)
COL_ROAD_EDGE = (90, 94, 104)
COL_LANE = (60, 63, 72)
COL_DEST = (255, 215, 105)
COL_PATH = (100, 170, 255)
COL_PATH_DIM = (60, 90, 120)
COL_EGO = (64, 170, 255)
COL_PED = (255, 170, 64)
COL_CROSS = (170, 90, 220)
COL_GOOD = (140, 245, 155)
COL_BAD = (255, 112, 112)
COL_WARN = (255, 215, 105)
COL_HUD_TEXT = (224, 227, 245)
COL_HUD_DIM = (122, 125, 146)
COL_HUMAN = (138, 180, 248)
COL_DEDUCED = (197, 138, 249)
COL_COMPOSED = (249, 197, 138)
COL_SIGNAL_GREEN = (80, 220, 100)
COL_SIGNAL_RED = (255, 80, 80)
COL_SIGNAL_OFF = (50, 52, 60)
COL_RISK = (255, 120, 120)
COL_PANEL_BG = (23, 27, 40)
COL_BORDER = (48, 50, 60)
COL_ZONE_OVERLAY = (255, 80, 80, 50)

FONT_NAME = "monospace"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_obj(oid: str, class_name: str, velocity: float = 0.0,
              rigid: bool = True, affordances: list[str] | None = None,
              relations: dict | None = None,
              x: float = 0.0, y: float = 0.0) -> Object:
    return Object(
        id=oid,
        class_name=class_name,
        supertype="rigid_body",
        domain_state={"size": "medium"},
        space={"position": [x, y]},
        kinematics={"velocity": [velocity, 0.0]},
        material={"rigid": rigid, "deformable": False},
        affordances=affordances or (["can_move"] if rigid else ["can_block"]),
        relations=relations or {},
    )


# ---------------------------------------------------------------------------
# Concept pipeline (runs once, all state cached)
# ---------------------------------------------------------------------------

class ConceptPipelineResult:
    """Holds the complete state of the concept interaction pipeline."""

    def __init__(self) -> None:
        self.book = ObjectBook()

        # --- APPROACHES ---
        car = _make_obj(
            "car_1", "car", velocity=5.0, rigid=True,
            affordances=["can_move", "can_collide"],
            relations={"approaches": ["intersection_1"]},
            x=-8.0, y=0.0,
        )
        intersection = _make_obj(
            "intersection_1", "intersection",
            affordances=["can_block"],
            x=INTERSECTION_X, y=0.0,
        )
        taught_a = teach_instance(
            objects={"car_1": car, "intersection_1": intersection},
            label="APPROACHES", book=self.book, steps=[0, 1, 2],
        )

        # --- BLOCKS ---
        pedestrian = _make_obj(
            "pedestrian_1", "pedestrian", velocity=0.0, rigid=True,
            affordances=["can_move", "can_block"],
            relations={"blocks": ["intersection_1"]},
            x=INTERSECTION_X, y=4.0,
        )
        taught_b = teach_instance(
            objects={"pedestrian_1": pedestrian, "intersection_1": intersection},
            label="BLOCKS", book=self.book, steps=[0, 1, 2],
        )

        # --- STOPS_AT composition ---
        self.approach_human = taught_a["human"]
        self.approach_deduced = taught_a["deduced"]
        self.block_human = taught_b["human"]
        self.block_deduced = taught_b["deduced"]

        role_map = {
            self.approach_deduced.name: {"obj_1": "obj_1", "obj_2": "obj_2"},
            self.block_deduced.name: {"obj_1": "obj_3", "obj_2": "obj_2"},
        }
        composed = Concept(
            name="STOPS_AT", version=1, status="provisional",
            source="composed", class_type="object", supertype="rigid_body",
            subtypes=["car", "intersection", "pedestrian"],
            object_slots=3, temporal_horizon=3,
            generalized_from=["car_1", "pedestrian_1", "intersection_1"],
            proposed_by="composition", layer_index=0,
            parent_concept=None,
            concept_chain=[self.approach_deduced.name, self.block_deduced.name, "STOPS_AT"],
            layer="composed", human_rule=None, recognizer_spec=None,
            composition={
                "operator": "AND",
                "bases": [self.approach_deduced.name, self.block_deduced.name],
                "parameters": {
                    "shared_object": "obj_2",
                    "role_map": role_map,
                },
            },
            allowed_actions=[], min_confidence=0.5, distance_threshold=0.3,
        )
        self.book.add(composed)
        self.composed = composed

        # --- Positive evaluation ---
        self.pos_car = _make_obj(
            "car_2", "car", velocity=3.0, rigid=True,
            affordances=["can_move", "can_collide"],
            relations={"approaches": ["intersection_2"]},
            x=0.0, y=0.0,
        )
        self.pos_inter = _make_obj(
            "intersection_2", "intersection",
            affordances=["can_block"],
            x=INTERSECTION_X, y=0.0,
        )
        self.pos_ped = _make_obj(
            "pedestrian_2", "pedestrian", velocity=0.0, rigid=True,
            affordances=["can_move", "can_block"],
            relations={"blocks": ["intersection_2"]},
            x=INTERSECTION_X, y=4.0,
        )
        self.pos_bound = {
            "obj_1": self.pos_car,
            "obj_2": self.pos_inter,
            "obj_3": self.pos_ped,
        }
        self.pos_matched, self.pos_trace = evaluate_concept_chain(
            composed, self.pos_bound, self.book, max_layers=3,
        )

        # --- Negative evaluation ---
        self.neg_ped = _make_obj(
            "pedestrian_3", "pedestrian", velocity=0.0, rigid=True,
            affordances=["can_move", "can_block"],
            relations={},
            x=INTERSECTION_X, y=-4.0,
        )
        self.neg_bound = {
            "obj_1": self.pos_car,
            "obj_2": self.pos_inter,
            "obj_3": self.neg_ped,
        }
        self.neg_matched, self.neg_trace = evaluate_concept_chain(
            composed, self.neg_bound, self.book, max_layers=3,
        )

        # Promote
        self.book.promote(composed.name, author="human")


# ---------------------------------------------------------------------------
# Pygame canvas embedded in PySide6
# ---------------------------------------------------------------------------

class ConceptSceneRenderer:
    """Draws the road-intersection scene with concept overlays."""

    def __init__(self, surface: pygame.Surface, data: ConceptPipelineResult) -> None:
        self.surface = surface
        self.d = data
        self._init_fonts()

    def _init_fonts(self) -> None:
        pygame.font.init()
        self.font_big = pygame.font.SysFont(FONT_NAME, 14)
        self.font_small = pygame.font.SysFont(FONT_NAME, 12)
        self.font_tiny = pygame.font.SysFont(FONT_NAME, 10)

    def _px(self, x: float) -> int:
        return int(ROAD_LEFT + x * X_SCALE)

    def _py(self, y: float) -> int:
        return int(SCENE_H / 2 + y * Y_SCALE)

    def render(self, show_negative: bool = False) -> None:
        s = self.surface
        s.fill(COL_BG)

        # -- Cross street --
        pygame.draw.rect(s, COL_ROAD_CROSS, pygame.Rect(
            CROSS_PX - CROSS_HALF, CROSS_TOP, CROSS_HALF * 2, CROSS_BOT - CROSS_TOP,
        ))
        for edge_x in (CROSS_PX - CROSS_HALF, CROSS_PX + CROSS_HALF):
            pygame.draw.line(s, COL_ROAD_EDGE, (edge_x, CROSS_TOP), (edge_x, CROSS_BOT), 2)

        # Crosswalk stripes
        for stripe_y in (ROAD_TOP - 14, ROAD_BOT + 6):
            for sx in range(CROSS_PX - CROSS_HALF + 5, CROSS_PX + CROSS_HALF - 4, 9):
                pygame.draw.rect(s, (170, 174, 188), (sx, stripe_y, 5, 10))

        # Cross street centre dash
        for seg_top, seg_bot in ((CROSS_TOP, ROAD_TOP - 2), (ROAD_BOT + 2, CROSS_BOT)):
            y = seg_top
            while y < seg_bot:
                pygame.draw.line(s, COL_LANE, (CROSS_PX, y), (CROSS_PX, min(y + 8, seg_bot)), 2)
                y += 20

        # -- Main road --
        pygame.draw.rect(s, COL_ROAD, pygame.Rect(
            ROAD_LEFT, ROAD_TOP, ROAD_RIGHT - ROAD_LEFT, ROAD_BOT - ROAD_TOP,
        ))
        pygame.draw.line(s, COL_ROAD_EDGE, (ROAD_LEFT, ROAD_TOP), (ROAD_RIGHT, ROAD_TOP), 2)
        pygame.draw.line(s, COL_ROAD_EDGE, (ROAD_LEFT, ROAD_BOT), (ROAD_RIGHT, ROAD_BOT), 2)

        # Distance markers
        for metre in range(0, int(DEST_X) + 1, 10):
            px = self._px(float(metre))
            pygame.draw.line(s, (42, 45, 54), (px, ROAD_TOP), (px, ROAD_BOT), 1)
            label = self.font_tiny.render(f"{metre}m", True, COL_HUD_DIM)
            s.blit(label, (px - label.get_width() // 2, ROAD_BOT + 6))

        # Destination line
        dest_px = self._px(DEST_X)
        pygame.draw.line(s, COL_DEST, (dest_px, ROAD_TOP - 8), (dest_px, ROAD_BOT + 8), 3)
        dl = self.font_small.render("DESTINATION", True, COL_DEST)
        s.blit(dl, (dest_px - dl.get_width() + 10, ROAD_TOP - 26))

        # Lane centre dash
        x = ROAD_LEFT
        while x < ROAD_RIGHT:
            pygame.draw.line(s, COL_LANE, (x, SCENE_H // 2), (min(x + 6, ROAD_RIGHT), SCENE_H // 2), 2)
            x += 14

        # -- Intersection label --
        il = self.font_small.render(f"INTERSECTION x={INTERSECTION_X:.0f}m", True, COL_HUD_TEXT)
        s.blit(il, (CROSS_PX + CROSS_HALF + 10, ROAD_TOP - 44))

        # -- Object selection --
        if show_negative:
            bound = self.d.neg_bound
            matched = self.d.neg_matched
            trace = self.d.neg_trace
            ped = self.d.neg_ped
            eval_label = "NEGATIVE (pedestrian does NOT block)"
            eval_col = COL_BAD
        else:
            bound = self.d.pos_bound
            matched = self.d.pos_matched
            trace = self.d.pos_trace
            ped = self.d.pos_ped
            eval_label = "POSITIVE (pedestrian BLOCKS intersection)"
            eval_col = COL_GOOD

        car = bound["obj_1"]
        inter = bound["obj_2"]

        # -- Pedestrian --
        self._draw_pedestrian(s, ped)

        # -- Car --
        self._draw_car(s, car)

        # -- Intersection stop zone --
        stop_left = self._px(INTERSECTION_X - 6.0)
        stop_right = self._px(INTERSECTION_X + 6.0)
        zone = pygame.Surface((stop_right - stop_left, ROAD_BOT - ROAD_TOP), pygame.SRCALPHA)
        zone_col = (*COL_SIGNAL_RED, 38)
        zone.fill(zone_col)
        s.blit(zone, (stop_left, ROAD_TOP))
        pygame.draw.rect(s, (*COL_SIGNAL_RED, 150),
                         pygame.Rect(stop_left, ROAD_TOP, stop_right - stop_left, ROAD_BOT - ROAD_TOP), 1)
        zl = self.font_tiny.render("stop zone", True, COL_SIGNAL_RED)
        s.blit(zl, (stop_left, ROAD_BOT + 20))

        # -- Concept evaluation HUD on canvas --
        # Match result banner
        match_text = "✓ STOPS_AT MATCHED" if matched else "✗ STOPS_AT NOT MATCHED"
        match_col = COL_GOOD if matched else COL_BAD
        banner = self.font_big.render(match_text, True, match_col)
        s.blit(banner, (ROAD_LEFT + 10, 14))

        # Evaluation label
        ev_label = self.font_small.render(eval_label, True, eval_col)
        s.blit(ev_label, (ROAD_LEFT + 10, 34))

        # Chain trace
        chain_str = " → ".join(trace)
        ct = self.font_small.render(f"Chain: {chain_str}", True, COL_HUD_TEXT)
        s.blit(ct, (ROAD_LEFT + 10, 54))

        # Per-concept status
        y_off = 78
        concept_status = [
            ("APPROACHES", "human", True),  # always matches
            ("APPROACHES::L1", "deduced", True),
            ("BLOCKS", "human", True),
            ("BLOCKS::L1", "deduced", self.d.block_deduced.name in trace
             if matched else self.d.block_deduced.name in trace),
            ("STOPS_AT", "composed", matched),
        ]
        for cname, layer, ok in concept_status:
            col = COL_GOOD if ok else COL_BAD
            icon = "✓" if ok else "✗"
            lyr_col = {
                "human": COL_HUMAN, "deduced": COL_DEDUCED, "composed": COL_COMPOSED,
            }.get(layer, COL_HUD_TEXT)
            t = self.font_small.render(f"  {icon} {cname}  [{layer}]", True, col)
            s.blit(t, (ROAD_LEFT + 10, y_off))
            y_off += 18

        # Object relations display
        rel_y = y_off + 8
        for role, obj in bound.items():
            rels = "; ".join(f"{k}→{v}" for k, v in (obj.relations or {}).items())
            rt = self.font_tiny.render(
                f"  {role}: {obj.id} ({obj.class_name})  rels: {rels}", True, COL_HUD_DIM,
            )
            s.blit(rt, (ROAD_LEFT + 10, rel_y))
            rel_y += 14

        # -- Vehicle position labels --
        cx_px = self._px(float(car.space["position"][0]) if car.space else 0.0)
        cy_px = self._py(float(car.space["position"][1]) if car.space else 0.0)
        px_px = self._px(float(ped.space["position"][0]) if ped.space else INTERSECTION_X)
        py_px = self._py(float(ped.space["position"][1]) if ped.space else 4.0)

        self._draw_label(s, f"car {float(car.space['position'][0]):.1f}m",
                         cx_px, cy_px - 34, COL_EGO, self.font_tiny)
        self._draw_label(s, "pedestrian",
                         px_px, py_px - 22, COL_PED, self.font_tiny)

        # -- Composition rule text --
        rule_y = SCENE_H - 44
        rule_lines = [
            "STOPS_AT(obj_1, obj_2, obj_3) :=",
            "  APPROACHES(obj_1, obj_2) ∧ BLOCKS(obj_3, obj_2)",
        ]
        for line in rule_lines:
            rl = self.font_tiny.render(line, True, COL_COMPOSED)
            s.blit(rl, (ROAD_LEFT + 10, rule_y))
            rule_y += 14

        # Legend
        leg_y = SCENE_H - 18
        for name, col in (("human", COL_HUMAN), ("deduced", COL_DEDUCED), ("composed", COL_COMPOSED)):
            pygame.draw.circle(s, col, (ROAD_LEFT + 12, leg_y + 4), 4)
            lg = self.font_tiny.render(name, True, col)
            s.blit(lg, (ROAD_LEFT + 22, leg_y))
            leg_y += 0

    def _draw_car(self, s: pygame.Surface, car: Object) -> None:
        if car.space is None:
            return
        cx = float(car.space["position"][0])
        cy = float(car.space["position"][1])
        px = self._px(cx)
        py = self._py(cy)
        car_surf = pygame.Surface((54, 34), pygame.SRCALPHA)
        body = pygame.Rect(2, 3, 50, 28)
        pygame.draw.rect(car_surf, COL_EGO, body, border_radius=7)
        pygame.draw.rect(car_surf, (180, 210, 255, 190), body, 2, border_radius=7)
        # Windows
        pygame.draw.circle(car_surf, (25, 27, 34), (12, 30), 5)
        pygame.draw.circle(car_surf, (25, 27, 34), (42, 30), 5)
        # Direction arrow
        mid = (12, 17)
        pygame.draw.line(car_surf, (180, 210, 255), mid, (mid[0] + 14, mid[1]), 2)
        pygame.draw.polygon(car_surf, (180, 210, 255),
                            [(mid[0] + 14, mid[1]), (mid[0] + 10, mid[1] - 4),
                             (mid[0] + 10, mid[1] + 4)])
        s.blit(car_surf, (px - 27, py - 17))

    def _draw_pedestrian(self, s: pygame.Surface, ped: Object) -> None:
        if ped.space is None:
            return
        px = float(ped.space["position"][0])
        py = float(ped.space["position"][1])
        cx = self._px(px)
        cy = self._py(py)
        # Body
        pygame.draw.circle(s, COL_PED, (cx, cy - 8), 8)
        pygame.draw.circle(s, (200, 140, 50), (cx, cy - 8), 6)
        # Head
        pygame.draw.circle(s, COL_PED, (cx, cy - 20), 5)
        # Legs
        pygame.draw.line(s, COL_PED, (cx, cy), (cx - 5, cy + 10), 3)
        pygame.draw.line(s, COL_PED, (cx, cy), (cx + 5, cy + 10), 3)
        # "BLOCKING" label
        blk = self.font_tiny.render("BLOCKING", True, COL_WARN)
        s.blit(blk, (cx - blk.get_width() // 2, cy - 36))

    def _draw_label(self, s: pygame.Surface, text: str,
                    x: int, y: int, colour: tuple, font) -> None:
        label = font.render(text, True, colour)
        s.blit(label, (x - label.get_width() // 2, y))


# ---------------------------------------------------------------------------
# Attribute-flow helpers (shared by pygame and headless visualisers)
# ---------------------------------------------------------------------------

def _resolve_attr(obj: Any, attr_path: str) -> Any:
    """Resolve a dotted attribute path on an Object (e.g. 'material.rigid')."""
    if obj is None or not attr_path:
        return None
    parts = attr_path.split(".")
    current = obj
    for part in parts:
        if isinstance(current, dict):
            current = current.get(part)
        elif hasattr(current, part):
            current = getattr(current, part)
        else:
            return None
    return current


def build_attribute_flow_text(
    concept_name: str,
    book: Any,
    bound_objects: dict[str, Object],
    composed_concept: Any | None = None,
) -> list[str]:
    """Build text showing attribute→predicate flow for one concept.

    Groups predicates by the object role they reference so the reader can
    see how each object attribute maps to a predicate check and whether
    that predicate passed or failed.
    """
    from core.generalize import evaluate_concept_chain, match_concept_against_objects

    concept = book.concepts.get(concept_name)
    if concept is None:
        return [f"  [concept {concept_name} not found]"]

    lines: list[str] = []
    layer_tag = getattr(concept, "layer", "?")
    status_tag = getattr(concept, "status", "?")

    spec = concept.recognizer_spec

    # ── Composed concept (STOPS_AT) — show composition bases ──
    if concept.composition and not spec:
        lines.append(f"▸ {concept_name}  [{layer_tag}]  {status_tag}")
        op = concept.composition.get("operator", "AND")
        bases = concept.composition.get("bases", [])
        lines.append(f"  Composition: {op}")
        try:
            matched, chain_trace = evaluate_concept_chain(
                concept, bound_objects, book, max_layers=3,
            )
        except Exception:
            matched = False
            chain_trace = []
        for base_name in bases:
            base = book.concepts.get(base_name)
            base_ok = base_name in chain_trace if chain_trace else False
            icon = "✓" if base_ok else "✗"
            base_layer = getattr(base, "layer", "?") if base else "?"
            lines.append(f"  ├─ {icon} {base_name}  [{base_layer}]")
        total = len(bases)
        passed = sum(1 for b in bases if b in (chain_trace or []))
        lines.append(f"  └─ Result: {'✓ MATCHED' if matched else '✗ NOT MATCHED'}  ({passed}/{total} bases satisfied)")
        return lines

    # ── No recognizer_spec — nothing to trace ──
    if not spec or not isinstance(spec, dict) or "roles" not in spec:
        return [f"  {concept_name}  [{layer_tag}]  (no executable predicates)"]

    # ── Apply role_map for base concepts inside a composition ──
    raw_bound = bound_objects
    bound: dict[str, Object] = raw_bound
    if composed_concept and getattr(composed_concept, "composition", None):
        rm = composed_concept.composition.get("parameters", {}).get("role_map", {})
        bound = {}
        for base_name, mapping in rm.items():
            if base_name == concept_name:
                for base_role, global_role in mapping.items():
                    if global_role in raw_bound:
                        bound[str(base_role)] = raw_bound[global_role]
        if not bound:
            bound = raw_bound

    # ── Evaluate overall concept ──
    try:
        matched = match_concept_against_objects(spec, bound, book=book)
    except Exception:
        matched = False

    # ── Group predicates by role ──
    role_predicates: dict[str, list[tuple[str, Any, Any, str, bool]]] = {}
    for pred in spec.get("when", []):
        op = pred.get("op", "?")
        args = pred.get("args", [])

        if op == "has_property" and len(args) >= 2:
            first_arg = str(args[0])
            expected = args[1]
            if "." in first_arg:
                role, attr_path = first_arg.split(".", 1)
            else:
                role = first_arg
                attr_path = ""

            try:
                ok = match_concept_against_objects(
                    {"op": "rule", "roles": spec.get("roles", []),
                     "when": [pred], "must_not": [],
                     "properties": {}, "actions": [], "threshold": 0.3},
                    bound, book=book,
                ) if spec.get("roles") else True
            except Exception:
                ok = False

            actual = _resolve_attr(bound.get(role), attr_path)
            role_predicates.setdefault(role, []).append(
                (attr_path, actual, expected,
                 f"has_property({first_arg}, {expected})", ok)
            )

        elif op == "relation" and len(args) >= 3:
            role = str(args[0])
            rel_name = str(args[1])
            target = str(args[2])

            try:
                ok = match_concept_against_objects(
                    {"op": "rule", "roles": spec.get("roles", []),
                     "when": [pred], "must_not": [],
                     "properties": {}, "actions": [], "threshold": 0.3},
                    bound, book=book,
                ) if spec.get("roles") else True
            except Exception:
                ok = False

            obj = bound.get(role)
            actual_rels: list[str] = []
            if obj and obj.relations:
                actual_rels = list(obj.relations.get(rel_name, []))
            role_predicates.setdefault(role, []).append(
                (f"relations.{rel_name}", actual_rels, [target],
                 f"relation({role}, {rel_name}, {target})", ok)
            )

    total = sum(len(items) for items in role_predicates.values())
    passed = sum(1 for items in role_predicates.values()
                 for _, _, _, _, ok in items if ok)

    lines.append(
        f"▸ {concept_name}  [{layer_tag}]  {status_tag}  "
        f"→  {'✓ MATCHED' if matched else '✗ NOT MATCHED'}  ({passed}/{total})"
    )

    for role in sorted(role_predicates.keys()):
        obj = bound.get(role)
        class_name = obj.class_name if obj else "?"
        lines.append(f"  ├─ {role} ({class_name})")
        for attr_path, actual, expected, pred_text, ok in role_predicates[role]:
            icon = "✓" if ok else "✗"
            # Format actual value for display
            if attr_path.startswith("relations."):
                actual_str = str(actual) if actual else "[]"
            elif attr_path == "affordances":
                actual_str = f"contains {expected}"
            elif attr_path == "supertype":
                actual_str = repr(actual) if actual else "?"
            else:
                actual_str = repr(actual) if actual is not None else "?"
            lines.append(f"  │   {icon} {attr_path} = {actual_str}")
            lines.append(f"  │   └─ {pred_text}")
        lines.append("  │")

    lines.append(
        f"  └─ Result: {'✓ MATCHED' if matched else '✗ NOT MATCHED'}  "
        f"({passed}/{total} predicates)"
    )
    return lines


# ---------------------------------------------------------------------------
# PySide6 window
# ---------------------------------------------------------------------------

class ConceptLayerTreeBuilder:
    """Builds a QTreeWidget showing the concept layer hierarchy."""

    @staticmethod
    def build(tree: QTreeWidget, book: Any, root_name: str) -> None:
        tree.clear()
        root_concept = book.concepts.get(root_name)
        if root_concept is None:
            return
        root_item = QTreeWidgetItem([f"{root_concept.name}  [{root_concept.layer}]  {root_concept.status}"])
        root_item.setToolTip(0, root_concept.human_rule or "(composed)")
        tree.addTopLevelItem(root_item)
        ConceptLayerTreeBuilder._populate(tree, root_item, book, root_concept)

    @staticmethod
    def _populate(tree: QTreeWidget, parent_item: QTreeWidgetItem,
                  book: Any, concept: Any) -> None:
        # Show composition bases
        if concept.composition:
            bases = concept.composition.get("bases", [])
            op = concept.composition.get("operator", "AND")
            comp_item = QTreeWidgetItem([f"composition {op}"])
            comp_item.setForeground(0, _qcol(COL_COMPOSED))
            parent_item.addChild(comp_item)
            role_map = concept.composition.get("parameters", {}).get("role_map", {})
            for base_name in bases:
                base = book.concepts.get(base_name)
                if base is None:
                    missing_item = QTreeWidgetItem([f"✗ {base_name}  [missing]"])
                    missing_item.setForeground(0, _qcol(COL_BAD))
                    comp_item.addChild(missing_item)
                    continue
                base_item = QTreeWidgetItem([
                    f"{base.name}  [{base.layer}]  {base.status}"
                ])
                mapping = role_map.get(base.name, {})
                if mapping:
                    mapping_str = "  {" + ", ".join(
                        f"{k}←{v}" for k, v in mapping.items()
                    ) + "}"
                    map_item = QTreeWidgetItem([mapping_str])
                    map_item.setForeground(0, _qcol(COL_HUD_DIM))
                    base_item.addChild(map_item)
                parent_item.addChild(base_item)
                ConceptLayerTreeBuilder._populate(tree, base_item, book, base)
            return

        # Show parent chain for deduced layers
        if concept.parent_concept:
            parent = book.concepts.get(concept.parent_concept)
            if parent:
                parent_item_text = (
                    f"parent: {parent.name}  [{parent.layer}]  {parent.status}"
                )
                par_item = QTreeWidgetItem([parent_item_text])
                par_item.setForeground(0, _qcol(COL_DEDUCED))
                parent_item.addChild(par_item)
                if parent.parent_concept:
                    ConceptLayerTreeBuilder._populate(
                        tree, par_item, book, parent
                    )


def _qcol(colour: tuple) -> object:
    """Convert an RGB tuple to a QColor-compatible object."""
    from PySide6.QtGui import QColor
    return QColor(*colour[:3])


class DeductiveIntersectionVisualizer(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("ANYA — Deductive Intersection Concept Visualiser")
        self.setMinimumSize(CANVAS_W + HUD_W + 60, SCENE_H + 20)

        self.data = ConceptPipelineResult()
        self.show_negative = False

        # Pygame surface
        self.surface = pygame.Surface((CANVAS_W, SCENE_H))
        self.renderer = ConceptSceneRenderer(self.surface, self.data)

        self._build_ui()
        self._refresh_canvas()
        self._update_hud()

    def _build_ui(self) -> None:
        main = QHBoxLayout(self)
        main.setSpacing(8)
        main.setContentsMargins(8, 8, 8, 8)

        # -- Canvas frame --
        canvas_frame = QFrame()
        canvas_frame.setStyleSheet(
            f"background-color: rgb{COL_BG}; "
            f"border: 1px solid rgb{COL_BORDER}; border-radius: 6px;"
        )
        canvas_layout = QVBoxLayout(canvas_frame)
        canvas_layout.setContentsMargins(0, 0, 0, 0)

        self.lbl_canvas = QLabel()
        self.lbl_canvas.setFixedSize(CANVAS_W, SCENE_H)
        canvas_layout.addWidget(self.lbl_canvas)
        main.addWidget(canvas_frame, stretch=3)

        # -- Right panel with tabs --
        panel = QFrame()
        panel.setStyleSheet(
            f"background-color: rgb{COL_PANEL_BG}; "
            f"border: 1px solid rgb{COL_BORDER}; border-radius: 6px;"
        )
        panel_layout = QVBoxLayout(panel)
        panel_layout.setSpacing(6)
        panel_layout.setContentsMargins(6, 6, 6, 6)

        # Header
        title = QLabel("Deductive Intersection")
        title.setStyleSheet(
            "color: #e0e3f5; font-size: 16px; font-weight: bold;"
        )
        panel_layout.addWidget(title)

        subtitle = QLabel(
            "APPROACHES(obj_1, obj_2) ∧ BLOCKS(obj_3, obj_2)\n"
            "          → STOPS_AT(obj_1, obj_2, obj_3)"
        )
        subtitle.setStyleSheet("color: #7a7d92; font-size: 11px;")
        subtitle.setWordWrap(True)
        panel_layout.addWidget(subtitle)

        # Controls row
        ctrl_row = QHBoxLayout()
        self.btn_toggle = QPushButton("Switch to Negative Case")
        self.btn_toggle.setStyleSheet(
            "background-color: #64aaff; color: #0e161b; "
            "font-weight: bold; padding: 4px 8px; border-radius: 4px;"
        )
        self.btn_toggle.clicked.connect(self._toggle_case)
        ctrl_row.addWidget(self.btn_toggle)

        self.chk_animate = QCheckBox("Animate")
        self.chk_animate.setStyleSheet("color: #e0e3f5; font-size: 12px;")
        self.chk_animate.stateChanged.connect(self._on_animate_changed)
        ctrl_row.addWidget(self.chk_animate)
        panel_layout.addLayout(ctrl_row)

        # Speed slider for car position
        speed_row = QHBoxLayout()
        lbl_car_x = QLabel("Car x:")
        lbl_car_x.setStyleSheet("color: #e0e3f5; font-size: 11px;")
        speed_row.addWidget(lbl_car_x)
        self.slider_car_x = QSlider(Qt.Orientation.Horizontal)
        self.slider_car_x.setMinimum(-50)
        self.slider_car_x.setMaximum(55)
        self.slider_car_x.setValue(0)
        self.slider_car_x.valueChanged.connect(self._on_slider)
        speed_row.addWidget(self.slider_car_x)
        panel_layout.addLayout(speed_row)

        # -- Tab widget --
        self.tabs = QTabWidget()
        self.tabs.setStyleSheet(
            "QTabWidget::pane { border: 1px solid #30323c; border-radius: 4px; "
            "background: #0e161b; }"
            "QTabBar::tab { background: #1a1e30; color: #aab; "
            "padding: 4px 10px; border: 1px solid #30323c; "
            "border-bottom: none; border-radius: 4px 4px 0 0; }"
            "QTabBar::tab:selected { background: #0e161b; color: #64aaff; }"
        )

        # Tab 1: Concept Evaluation HUD
        hud_tab = QWidget()
        hud_layout = QVBoxLayout(hud_tab)
        hud_layout.setContentsMargins(4, 4, 4, 4)
        self.txt_hud = QTextEdit()
        self.txt_hud.setReadOnly(True)
        self.txt_hud.setMinimumHeight(240)
        self.txt_hud.setStyleSheet(
            "background-color: #0e161b; color: #e0e3f5; "
            "border: none; font-family: monospace; font-size: 12px;"
        )
        hud_layout.addWidget(self.txt_hud)
        self.tabs.addTab(hud_tab, "Evaluation")

        # Tab 2: Concept Layer Tree
        tree_tab = QWidget()
        tree_layout = QVBoxLayout(tree_tab)
        tree_layout.setContentsMargins(4, 4, 4, 4)
        self.tree_concepts = QTreeWidget()
        self.tree_concepts.setHeaderLabel("Concept Layer Hierarchy")
        self.tree_concepts.setStyleSheet(
            "background-color: #0e161b; color: #e0e3f5; "
            "border: none; font-family: monospace; font-size: 12px;"
        )
        tree_layout.addWidget(self.tree_concepts)
        self.tabs.addTab(tree_tab, "Layer Tree")

        # Tab 3: Predicate Trace
        trace_tab = QWidget()
        trace_layout = QVBoxLayout(trace_tab)
        trace_layout.setContentsMargins(4, 4, 4, 4)
        self.txt_predicate_trace = QTextEdit()
        self.txt_predicate_trace.setReadOnly(True)
        self.txt_predicate_trace.setMinimumHeight(240)
        self.txt_predicate_trace.setStyleSheet(
            "background-color: #0e161b; color: #e0e3f5; "
            "border: none; font-family: monospace; font-size: 12px;"
        )
        trace_layout.addWidget(self.txt_predicate_trace)
        self.tabs.addTab(trace_tab, "Predicate Trace")

        # Tab 4: Attribute Flow (attribute → predicate → concept)
        flow_tab = QWidget()
        flow_layout = QVBoxLayout(flow_tab)
        flow_layout.setContentsMargins(4, 4, 4, 4)
        self.txt_attribute_flow = QTextEdit()
        self.txt_attribute_flow.setReadOnly(True)
        self.txt_attribute_flow.setMinimumHeight(240)
        self.txt_attribute_flow.setStyleSheet(
            "background-color: #0e161b; color: #e0e3f5; "
            "border: none; font-family: monospace; font-size: 12px;"
        )
        flow_layout.addWidget(self.txt_attribute_flow)
        self.tabs.addTab(flow_tab, "Attribute Flow")

        panel_layout.addWidget(self.tabs, stretch=1)
        main.addWidget(panel, stretch=2)

        # Timer for animation
        self.timer = QTimer()
        self.timer.setInterval(500)  # 2 fps
        self.timer.timeout.connect(self._animate_step)
        self._anim_dir = 1

    def _refresh_canvas(self) -> None:
        self.renderer.render(show_negative=self.show_negative)
        raw = self.surface.get_buffer().raw
        image = QImage(raw, CANVAS_W, SCENE_H, QImage.Format.Format_RGBA8888)
        self.lbl_canvas.setPixmap(QPixmap.fromImage(image))

    def _build_predicate_trace(self) -> str:
        """Build a detailed predicate-level evaluation trace."""
        d = self.data
        lines = ["── Predicate Evaluation ──", ""]

        for concept_name in ["STOPS_AT", "APPROACHES::L1", "BLOCKS::L1"]:
            concept = d.book.concepts.get(concept_name)
            if concept is None:
                continue
            lines.append(f"▸ {concept_name}  [{concept.layer}]")

            if concept.composition:
                op = concept.composition.get("operator", "AND")
                bases = concept.composition.get("bases", [])
                lines.append(f"  Composition: {op}  bases={bases}")
                role_map = concept.composition.get(
                    "parameters", {}
                ).get("role_map", {})
                for base_name in bases:
                    mapping = role_map.get(base_name, {})
                    if mapping:
                        lines.append(f"    {base_name} role_map: {mapping}")
                lines.append("")

            spec = concept.recognizer_spec
            if spec and isinstance(spec, dict) and "roles" in spec:
                raw_bound = d.neg_bound if self.show_negative else d.pos_bound
                # Apply role_map from the parent composed concept so base
                # concept roles (e.g. BLOCKS's obj_1) map to the correct
                # global bound objects (e.g. obj_3 = pedestrian).
                from core.generalize import match_concept_against_objects
                role_map = d.composed.composition.get(
                    "parameters", {}
                ).get("role_map", {})
                bound = {}
                for base_name, mapping in role_map.items():
                    if base_name == concept.name:
                        for base_role, global_role in mapping.items():
                            if global_role in raw_bound:
                                bound[str(base_role)] = raw_bound[global_role]
                if not bound:
                    bound = raw_bound
                try:
                    matched = match_concept_against_objects(spec, bound, book=d.book)
                except Exception:
                    matched = False
                # Show each predicate
                for pred in spec.get("when", []):
                    op = pred.get("op", "?")
                    args = pred.get("args", [])
                    try:
                        from core.generalize import match_concept_against_objects as mcao
                        ok = mcao({"op": "rule", "roles": spec.get("roles", []),
                                    "when": [pred], "must_not": [],
                                    "properties": {}, "actions": [], "threshold": 0.3},
                                   bound, book=d.book) if spec.get("roles") else True
                    except Exception:
                        ok = False
                    icon = "✓" if ok else "✗"
                    lines.append(f"  {icon} {op}({', '.join(str(a) for a in args)})")
                for pred in spec.get("must_not", []):
                    op = pred.get("op", "?")
                    args = pred.get("args", [])
                    lines.append(f"  ⊘ must_not: {op}({', '.join(str(a) for a in args)})")
                lines.append(f"  ── result: {'✓ MATCH' if matched else '✗ NO MATCH'}")
                lines.append("")

            if concept.human_rule:
                lines.append(f"  Rule: {concept.human_rule.replace(chr(10), ' | ')}")
                lines.append("")

        # Show relation evaluation
        lines.append("── Relation Checks ──")
        bound = d.neg_bound if self.show_negative else d.pos_bound
        for role, obj in bound.items():
            for rel, targets in (obj.relations or {}).items():
                if isinstance(targets, (list, tuple)):
                    for t in targets:
                        lines.append(f"  {role}.{rel} → {t}  ✓")
                else:
                    lines.append(f"  {role}.{rel} → {targets}  ✓")
            if not obj.relations:
                lines.append(f"  {role} has no relations  ✗")
        lines.append("")

        return "\n".join(lines)

    def _update_hud(self) -> None:
        d = self.data
        if self.show_negative:
            matched = d.neg_matched
            trace = d.neg_trace
            bound = d.neg_bound
            label = "NEGATIVE — pedestrian does NOT block"
        else:
            matched = d.pos_matched
            trace = d.pos_trace
            bound = d.pos_bound
            label = "POSITIVE — pedestrian BLOCKS intersection"

        lines = [
            f"Case: {label}",
            f"Result: {'✓ MATCH' if matched else '✗ NO MATCH'}",
            f"Chain: {' → '.join(trace)}",
            "",
            "Concept status:",
        ]
        concept_ok = {
            "APPROACHES": True,
            "APPROACHES::L1": True,
            "BLOCKS": True,
            "BLOCKS::L1": matched or not self.show_negative,
            "STOPS_AT": matched,
        }
        for cname in ["APPROACHES", "APPROACHES::L1", "BLOCKS", "BLOCKS::L1", "STOPS_AT"]:
            concept = d.book.concepts.get(cname)
            layer = concept.layer if concept else "?"
            status = concept.status if concept else "?"
            ok = concept_ok.get(cname, False)
            lines.append(
                f"  {'✓' if ok else '✗'} {cname:<16} [{layer:<8}] {status}"
            )

        lines.append("")
        lines.append("Bound objects:")
        for role, obj in bound.items():
            rels = "; ".join(f"{k}→{v}" for k, v in (obj.relations or {}).items())
            lines.append(f"  {role} = {obj.id:<14} rels: {rels}")

        if not matched:
            lines.append("")
            lines.append("Why no match:")
            if not concept_ok.get("BLOCKS::L1", False):
                lines.append("  BLOCKS::L1 failed: pedestrian has no 'blocks' relation")
            lines.append("  Composition AND → STOPS_AT not satisfied")

        # Composition details
        lines.append("")
        lines.append("Composition rule:")
        lines.append("  STOPS_AT(obj_1, obj_2, obj_3) :=")
        lines.append("    APPROACHES(obj_1, obj_2) ∧ BLOCKS(obj_3, obj_2)")
        lines.append("  Role map:")
        for base_name, mapping in d.composed.composition.get(
            "parameters", {}
        ).get("role_map", {}).items():
            lines.append(f"    {base_name}: {mapping}")

        self.txt_hud.setPlainText("\n".join(lines))

        # Update concept tree
        ConceptLayerTreeBuilder.build(self.tree_concepts, d.book, "STOPS_AT")
        self.tree_concepts.expandAll()

        # Update predicate trace
        self.txt_predicate_trace.setPlainText(self._build_predicate_trace())

        # Update attribute flow
        d = self.data
        bound = d.neg_bound if self.show_negative else d.pos_bound
        flow_lines: list[str] = []
        for cname in ["APPROACHES::L1", "BLOCKS::L1", "STOPS_AT"]:
            flow_lines.extend(build_attribute_flow_text(
                cname, d.book, bound, composed_concept=d.composed,
            ))
            flow_lines.append("")
        self.txt_attribute_flow.setPlainText("\n".join(flow_lines))

    def _toggle_case(self) -> None:
        self.show_negative = not self.show_negative
        self.btn_toggle.setText(
            "Switch to Positive Case" if self.show_negative
            else "Switch to Negative Case"
        )
        self._refresh_canvas()
        self._update_hud()

    def _on_animate_changed(self) -> None:
        if self.chk_animate.isChecked():
            self.timer.start()
        else:
            self.timer.stop()

    def _animate_step(self) -> None:
        v = self.slider_car_x.value() + self._anim_dir * 3
        if v >= 55:
            self._anim_dir = -1
            v = 55
        elif v <= -50:
            self._anim_dir = 1
            v = -50
        self.slider_car_x.setValue(v)

    def _on_slider(self) -> None:
        x = self.slider_car_x.value() / 5.0  # -10.0 to 11.0
        # Update car position in both bound sets (same car object shared)
        if self.data.pos_car.space:
            self.data.pos_car.space["position"][0] = x
        # Re-evaluate
        d = self.data
        d.pos_matched, d.pos_trace = evaluate_concept_chain(
            d.composed, d.pos_bound, d.book, max_layers=3,
        )
        d.neg_matched, d.neg_trace = evaluate_concept_chain(
            d.composed, d.neg_bound, d.book, max_layers=3,
        )
        self._refresh_canvas()
        self._update_hud()


def main() -> None:
    if not _QT_AVAILABLE:
        raise SystemExit(
            "visualize_concept_interaction.py requires PySide6; "
            "try demos/visualize_deduction_pygame.py instead."
        )
    app = QApplication(sys.argv)
    window = DeductiveIntersectionVisualizer()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
