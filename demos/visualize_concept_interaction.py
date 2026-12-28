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
"""Concept Interaction Visualiser — PySide6.

Shows the deductive intersection concept layer tree, chain evaluation,
and positive/negative matching in a live GUI window.

Run:

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/visualize_concept_interaction.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.book import Concept, ObjectBook
from core.generalize import evaluate_concept_chain
from core.object import Object
from core.teacher import teach_instance

# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------
COL_BG = "#0e161b"
COL_PANEL = "#171b28"
COL_TEXT = "#e0e3f5"
COL_DIM = "#7a7d92"
COL_GOOD = "#8ff59a"
COL_BAD = "#ff7070"
COL_WARN = "#ffd769"
COL_ACCENT = "#64aaff"
COL_HUMAN = "#8ab4f8"
COL_DEDUCED = "#c58af9"
COL_COMPOSED = "#f9c58a"
COL_BORDER = "#30323c"

LAYER_COLORS = {
    "human": COL_HUMAN,
    "deduced": COL_DEDUCED,
    "composed": COL_COMPOSED,
}


def make_obj(oid: str, class_name: str, velocity: float = 0.0,
             rigid: bool = True, supertype: str = "rigid_body",
             affordances: list[str] | None = None,
             relations: dict | None = None) -> Object:
    return Object(
        id=oid,
        class_name=class_name,
        supertype=supertype,
        domain_state={"size": "medium"},
        space={"position": [0.0, 0.0]},
        kinematics={"velocity": [velocity, 0.0]},
        material={"rigid": rigid, "deformable": False},
        affordances=affordances or (["can_move"] if rigid else ["can_block"]),
        relations=relations or {},
    )


def _run_concept_pipeline() -> dict[str, Any]:
    """Run the full concept interaction pipeline and return all state."""
    book = ObjectBook()

    car = make_obj(
        "car_1", "car", velocity=5.0, rigid=True,
        affordances=["can_move", "can_collide"],
        relations={"approaches": ["intersection_1"]},
    )
    intersection = make_obj(
        "intersection_1", "intersection", velocity=0.0, rigid=True,
        affordances=["can_block"],
        relations={},
    )
    taught_a = teach_instance(
        objects={"car_1": car, "intersection_1": intersection},
        label="APPROACHES",
        book=book,
        steps=[0, 1, 2],
    )

    pedestrian = make_obj(
        "pedestrian_1", "pedestrian", velocity=1.0, rigid=True,
        affordances=["can_move", "can_block"],
        relations={"blocks": ["intersection_1"]},
    )
    taught_b = teach_instance(
        objects={"pedestrian_1": pedestrian, "intersection_1": intersection},
        label="BLOCKS",
        book=book,
        steps=[0, 1, 2],
    )

    role_map = {
        taught_a["deduced"].name: {"obj_1": "obj_1", "obj_2": "obj_2"},
        taught_b["deduced"].name: {"obj_1": "obj_3", "obj_2": "obj_2"},
    }
    composed = Concept(
        name="STOPS_AT",
        version=1,
        status="provisional",
        source="composed",
        class_type="object",
        supertype="rigid_body",
        subtypes=["car", "intersection", "pedestrian"],
        object_slots=3,
        temporal_horizon=3,
        generalized_from=["car_1", "pedestrian_1", "intersection_1"],
        proposed_by="composition",
        layer_index=0,
        parent_concept=None,
        concept_chain=[taught_a["deduced"].name, taught_b["deduced"].name, "STOPS_AT"],
        layer="composed",
        human_rule=None,
        recognizer_spec=None,
        composition={
            "operator": "AND",
            "bases": [taught_a["deduced"].name, taught_b["deduced"].name],
            "parameters": {
                "shared_object": "obj_2",
                "role_map": role_map,
            },
        },
        allowed_actions=[],
        min_confidence=0.5,
        distance_threshold=0.3,
    )
    book.add(composed)

    # Positive case: pedestrian blocks
    new_car = make_obj(
        "car_2", "car", velocity=3.0, rigid=True,
        affordances=["can_move", "can_collide"],
        relations={"approaches": ["intersection_2"]},
    )
    new_intersection = make_obj(
        "intersection_2", "intersection", velocity=0.0, rigid=True,
        affordances=["can_block"],
    )
    blocking_ped = make_obj(
        "pedestrian_2", "pedestrian", velocity=1.0, rigid=True,
        affordances=["can_move", "can_block"],
        relations={"blocks": ["intersection_2"]},
    )
    pos_bound = {
        "obj_1": new_car,
        "obj_2": new_intersection,
        "obj_3": blocking_ped,
    }
    pos_matched, pos_trace = evaluate_concept_chain(
        composed, pos_bound, book, max_layers=3,
    )

    # Negative case: pedestrian does NOT block
    non_blocking_ped = make_obj(
        "pedestrian_3", "pedestrian", velocity=1.0, rigid=True,
        affordances=["can_move", "can_block"],
        relations={},
    )
    neg_bound = {
        "obj_1": new_car,
        "obj_2": new_intersection,
        "obj_3": non_blocking_ped,
    }
    neg_matched, neg_trace = evaluate_concept_chain(
        composed, neg_bound, book, max_layers=3,
    )

    # Promote
    book.promote(composed.name, author="human")

    return {
        "book": book,
        "concepts": {
            "approach_human": taught_a["human"],
            "approach_deduced": taught_a["deduced"],
            "block_human": taught_b["human"],
            "block_deduced": taught_b["deduced"],
            "composed": composed,
        },
        "evaluations": {
            "positive": {"matched": pos_matched, "trace": pos_trace, "bound": pos_bound},
            "negative": {"matched": neg_matched, "trace": neg_trace, "bound": neg_bound},
        },
    }


# ---------------------------------------------------------------------------
# Concept tree widget
# ---------------------------------------------------------------------------

class ConceptNodeWidget(QWidget):
    """A single node in the concept layer tree."""

    def __init__(self, name: str, layer: str, status: str,
                 indent: int = 0, is_last: bool = True,
                 parent_concept: str | None = None,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4 + indent * 20, 2, 4, 2)
        layout.setSpacing(6)

        connector = "└── " if is_last else "├── "
        color = LAYER_COLORS.get(layer, COL_TEXT)
        label = QLabel(f"{connector}{name}")
        label.setStyleSheet(f"color: {color}; font-weight: bold; font-size: 13px;")
        layout.addWidget(label)

        tag = QLabel(f"[{layer}]")
        tag.setStyleSheet(f"color: {COL_DIM}; font-size: 11px;")
        layout.addWidget(tag)

        if parent_concept:
            ptag = QLabel(f"parent: {parent_concept}")
            ptag.setStyleSheet(f"color: {COL_DIM}; font-size: 11px; font-style: italic;")
            layout.addWidget(ptag)

        status_label = QLabel(status)
        if status == "active":
            status_label.setStyleSheet(f"color: {COL_GOOD}; font-size: 11px;")
        else:
            status_label.setStyleSheet(f"color: {COL_WARN}; font-size: 11px;")
        layout.addWidget(status_label)
        layout.addStretch()


def _build_concept_tree_widget(book: ObjectBook, root_name: str,
                                parent_widget: QWidget) -> QWidget:
    """Recursively build a vertical layout of concept tree nodes."""
    container = QWidget(parent_widget)
    layout = QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)

    _add_tree_nodes(book, root_name, layout, 0, True)
    return container


def _add_tree_nodes(book: ObjectBook, name: str, layout: QVBoxLayout,
                    indent: int, is_last: bool) -> None:
    concept = book.concepts.get(name)
    if concept is None:
        return
    node = ConceptNodeWidget(
        name=concept.name,
        layer=concept.layer,
        status=concept.status,
        indent=indent,
        is_last=is_last,
        parent_concept=concept.parent_concept,
    )
    layout.addWidget(node)

    if concept.composition:
        bases = concept.composition.get("bases", [])
        comp_label = QLabel("  " * (indent + 1) + "├─ composition AND")
        comp_label.setStyleSheet(f"color: {COL_ACCENT}; font-size: 12px;")
        layout.addWidget(comp_label)
        for i, base in enumerate(bases):
            child = book.concepts.get(base)
            if child is None:
                continue
            _add_tree_nodes(book, base, layout, indent + 2, i == len(bases) - 1)

    if concept.parent_concept:
        parent = book.concepts.get(concept.parent_concept)
        if parent and not concept.composition:
            _add_tree_nodes(book, parent.name, layout, indent + 1, True)


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class ConceptInteractionVisualizer(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("ANYA — Deductive Concept Interaction Visualiser")
        self.setMinimumSize(960, 700)
        self.setStyleSheet(f"background-color: {COL_BG};")

        self.data = _run_concept_pipeline()
        self._build_ui()
        self._populate()

    def _build_ui(self) -> None:
        main = QHBoxLayout(self)
        main.setSpacing(12)
        main.setContentsMargins(12, 12, 12, 12)

        # Left panel: concept tree
        left_panel = QFrame()
        left_panel.setStyleSheet(
            f"background-color: {COL_PANEL}; border: 1px solid {COL_BORDER}; "
            f"border-radius: 6px;"
        )
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(6)

        title = QLabel("Concept Layer Tree")
        title.setStyleSheet(f"color: {COL_TEXT}; font-size: 16px; font-weight: bold;")
        left_layout.addWidget(title)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet(f"border: none; background: transparent;")
        self.tree_container = QWidget()
        self.tree_layout = QVBoxLayout(self.tree_container)
        self.tree_layout.setSpacing(0)
        self.tree_layout.setContentsMargins(0, 0, 0, 0)
        scroll.setWidget(self.tree_container)
        left_layout.addWidget(scroll)

        # Summary
        self.lbl_summary = QLabel()
        self.lbl_summary.setStyleSheet(f"color: {COL_DIM}; font-size: 12px;")
        self.lbl_summary.setWordWrap(True)
        left_layout.addWidget(self.lbl_summary)

        main.addWidget(left_panel, stretch=3)

        # Right panel: evaluations
        right_panel = QFrame()
        right_panel.setStyleSheet(
            f"background-color: {COL_PANEL}; border: 1px solid {COL_BORDER}; "
            f"border-radius: 6px;"
        )
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(6)

        ev_title = QLabel("Chain Evaluation")
        ev_title.setStyleSheet(f"color: {COL_TEXT}; font-size: 16px; font-weight: bold;")
        right_layout.addWidget(ev_title)

        # Positive
        pos_frame = QFrame()
        pos_frame.setStyleSheet(f"border: 1px solid {COL_GOOD}; border-radius: 4px;")
        pos_layout = QVBoxLayout(pos_frame)
        pos_layout.setSpacing(4)

        self.lbl_pos_header = QLabel("Positive: pedestrian BLOCKS intersection")
        self.lbl_pos_header.setStyleSheet(f"color: {COL_GOOD}; font-size: 13px; font-weight: bold;")
        pos_layout.addWidget(self.lbl_pos_header)

        self.txt_pos_trace = QTextEdit()
        self.txt_pos_trace.setReadOnly(True)
        self.txt_pos_trace.setMaximumHeight(160)
        self.txt_pos_trace.setStyleSheet(
            f"background: {COL_BG}; color: {COL_TEXT}; border: none; "
            f"font-family: monospace; font-size: 12px;"
        )
        pos_layout.addWidget(self.txt_pos_trace)
        right_layout.addWidget(pos_frame)

        # Negative
        neg_frame = QFrame()
        neg_frame.setStyleSheet(f"border: 1px solid {COL_BAD}; border-radius: 4px;")
        neg_layout = QVBoxLayout(neg_frame)
        neg_layout.setSpacing(4)

        self.lbl_neg_header = QLabel("Negative: pedestrian does NOT block")
        self.lbl_neg_header.setStyleSheet(f"color: {COL_BAD}; font-size: 13px; font-weight: bold;")
        neg_layout.addWidget(self.lbl_neg_header)

        self.txt_neg_trace = QTextEdit()
        self.txt_neg_trace.setReadOnly(True)
        self.txt_neg_trace.setMaximumHeight(160)
        self.txt_neg_trace.setStyleSheet(
            f"background: {COL_BG}; color: {COL_TEXT}; border: none; "
            f"font-family: monospace; font-size: 12px;"
        )
        neg_layout.addWidget(self.txt_neg_trace)
        right_layout.addWidget(neg_frame)

        # Object binding details
        details_frame = QFrame()
        details_frame.setStyleSheet(f"border: 1px solid {COL_BORDER}; border-radius: 4px;")
        details_layout = QVBoxLayout(details_frame)
        details_layout.setSpacing(4)

        details_title = QLabel("Bound Object Roles")
        details_title.setStyleSheet(f"color: {COL_ACCENT}; font-size: 13px; font-weight: bold;")
        details_layout.addWidget(details_title)

        self.txt_details = QTextEdit()
        self.txt_details.setReadOnly(True)
        self.txt_details.setMaximumHeight(120)
        self.txt_details.setStyleSheet(
            f"background: {COL_BG}; color: {COL_TEXT}; border: none; "
            f"font-family: monospace; font-size: 12px;"
        )
        details_layout.addWidget(self.txt_details)
        right_layout.addWidget(details_frame)

        right_layout.addStretch()

        # Refresh button
        self.btn_refresh = QPushButton("Re-run Pipeline")
        self.btn_refresh.setStyleSheet(
            f"background-color: {COL_ACCENT}; color: {COL_BG}; "
            f"font-weight: bold; padding: 8px; border-radius: 4px;"
        )
        self.btn_refresh.clicked.connect(self._refresh)
        right_layout.addWidget(self.btn_refresh)

        main.addWidget(right_panel, stretch=2)

    def _populate(self) -> None:
        book = self.data["book"]
        concepts = self.data["concepts"]
        evals = self.data["evaluations"]

        # Rebuild tree
        self._clear_layout(self.tree_layout)
        tree_widget = _build_concept_tree_widget(book, "STOPS_AT", self.tree_container)
        self.tree_layout.addWidget(tree_widget)
        self.tree_layout.addStretch()

        # Summary
        composed = concepts["composed"]
        self.lbl_summary.setText(
            f"Concepts in ObjectBook: {len(book.concepts)}\n"
            f"Composed: {composed.name}  status={composed.status}\n"
            f"Composition: APPROACHES(obj_1, obj_2) AND BLOCKS(obj_3, obj_2)\n"
            f"Shared object: obj_2 (intersection)"
        )

        # Positive trace
        pos = evals["positive"]
        pos_trace_str = " → ".join(pos["trace"])
        pos_lines = [
            f"Match result: {'✓ MATCH' if pos['matched'] else '✗ NO MATCH'}",
            f"Chain: {pos_trace_str}",
            "",
            "Bound objects:",
            f"  obj_1 = {pos['bound']['obj_1'].id} ({pos['bound']['obj_1'].class_name})",
            f"  obj_2 = {pos['bound']['obj_2'].id} ({pos['bound']['obj_2'].class_name})",
            f"  obj_3 = {pos['bound']['obj_3'].id} ({pos['bound']['obj_3'].class_name})",
        ]
        if pos["matched"]:
            pos_lines.append("")
            pos_lines.append("→ APPROACHES::L1 matched: car.approaches → intersection")
            pos_lines.append("→ BLOCKS::L1 matched: pedestrian.blocks → intersection")
            pos_lines.append("→ Composition AND → STOPS_AT matched")
        self.txt_pos_trace.setPlainText("\n".join(pos_lines))

        # Negative trace
        neg = evals["negative"]
        neg_trace_str = " → ".join(neg["trace"])
        neg_lines = [
            f"Match result: {'✓ MATCH' if neg['matched'] else '✗ NO MATCH'}",
            f"Chain: {neg_trace_str}",
            "",
            "Bound objects:",
            f"  obj_1 = {neg['bound']['obj_1'].id} ({neg['bound']['obj_1'].class_name})",
            f"  obj_2 = {neg['bound']['obj_2'].id} ({neg['bound']['obj_2'].class_name})",
            f"  obj_3 = {neg['bound']['obj_3'].id} ({neg['bound']['obj_3'].class_name})",
        ]
        if not neg["matched"]:
            neg_lines.append("")
            neg_lines.append("→ APPROACHES::L1 matched: car.approaches → intersection")
            neg_lines.append("→ BLOCKS::L1 FAILED: no 'blocks' relation on pedestrian_3")
            neg_lines.append("→ Composition AND → STOPS_AT NOT matched (correct)")
        self.txt_neg_trace.setPlainText("\n".join(neg_lines))

        # Object details
        details_lines = ["Role map (composition):"]
        for base, mapping in concepts["composed"].composition["parameters"]["role_map"].items():
            details_lines.append(f"  {base}: {mapping}")
        details_lines.append("")
        details_lines.append("Positive bound:")
        for role, obj in pos["bound"].items():
            rels = "; ".join(f"{k}→{v}" for k, v in (obj.relations or {}).items())
            details_lines.append(f"  {role} = {obj.id} ({obj.class_name})  rels: {rels}")
        details_lines.append("")
        details_lines.append("Negative bound (obj_3 differs):")
        for role, obj in neg["bound"].items():
            rels = "; ".join(f"{k}→{v}" for k, v in (obj.relations or {}).items())
            details_lines.append(f"  {role} = {obj.id} ({obj.class_name})  rels: {rels}")
        self.txt_details.setPlainText("\n".join(details_lines))

    def _clear_layout(self, layout: QVBoxLayout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()

    def _refresh(self) -> None:
        self.data = _run_concept_pipeline()
        self._populate()


def main() -> None:
    app = QApplication(sys.argv)
    font = QFont("monospace", 10)
    app.setFont(font)
    window = ConceptInteractionVisualizer()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
