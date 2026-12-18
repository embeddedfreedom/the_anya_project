#!/usr/bin/env python3
# Copyright (C) 2026 Diptopal Basu (embeddedfreedom)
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
"""
ANYA Chess Visualizer — PySide6 + PyGame

Shows ANYA playing chess in slow motion with a heads-up display of her
thoughts (candidates, costs, violations, selected action, reasoning).

No core files are touched — this is purely a domain-layer visualization tool.
"""

import json
import sys
import time
from pathlib import Path

import pygame
from PySide6.QtCore import Qt, QTimer, QSize
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QSlider, QCheckBox, QGroupBox, QTextEdit,
)

# ---- ANYA core imports ----
from domains.chess import PROFILE, make_world
from domains.chess.actions import apply_candidate, piece_at, find_king, is_king_in_check
from domains.chess.objects import SQUARE_TO_INDEX, INDEX_TO_SQUARE
from core.engine import ThoughtEngine, EngineConfig
from core.memory import MemorySystem
from trace.log import candidate_action


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MAZE_FILE = Path("/tmp/complex_maze.json")  # kept for API parity, unused in chess
CELL_SIZE = 52          # pixels per board square
FPS = 30
STEP_DELAY_MS = 600     # ms between ANYA's decisions (slow animation)

# Colours (3D-styled palette, matches maze visualiser)
COL_LIGHT_SQUARE = (230, 230, 230)
COL_DARK_SQUARE  = (120, 140, 160)
COL_FLOOR        = (230, 230, 230)
COL_FLOOR_SHADE  = (200, 200, 210)
COL_AGENT        = (255, 100, 100)
COL_EXIT         = (100, 255, 100)
COL_EXIT_GLOW    = (150, 255, 150)
COL_PATH         = (255, 220, 120)
COL_PATH_DIM     = (200, 170, 90)
COL_HUD_BG       = (20, 20, 30, 220)
COL_HUD_TEXT     = (240, 240, 255)
COL_HUD_GOOD     = (120, 255, 120)
COL_HUD_BAD      = (255, 120, 120)
COL_HUD_WARN     = (255, 220, 100)
COL_LAST_MOVE    = (255, 255, 0, 120)
COL_CHECK        = (255, 60, 60, 140)

PIECE_SYMBOLS = {
    "white": {"K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙"},
    "black": {"K": "♚", "Q": "♛", "R": "♜", "B": "♝", "N": "♞", "P": "♟"},
}
PIECE_COLORS = {
    "white": (60, 120, 255),
    "black": (200, 60, 60),
}


class ChessVisualizer(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("ANYA — Chess Visualizer")
        self.resize(1400, 900)

        # ---- Load world ----
        self.world = make_world()
        self.board = self.world.context.get("board")
        self.rows = 8
        self.cols = 8
        self.board_w = self.cols * CELL_SIZE
        self.board_h = self.rows * CELL_SIZE

        # ---- ANYA engine ----
        self.memory = MemorySystem()
        self.engine = ThoughtEngine(
            PROFILE, self.memory,
            EngineConfig(horizon=2, max_projections=1000),
        )
        self.step = 0
        self.path = []          # list of (from_sq, to_sq) for move trail
        self.finished = False
        self.current_trace = None
        self.selected_candidate = None

        # ---- UI layout ----
        central = QWidget()
        self.setCentralWidget(central)
        main = QHBoxLayout(central)

        # Left: pygame canvas
        self.canvas = QLabel()
        self.canvas.setFixedSize(self.board_w + 40, self.board_h + 160)
        self.canvas.setStyleSheet("background-color: #101018; border: 2px solid #333;")
        main.addWidget(self.canvas, stretch=2)

        # Right: controls + HUD
        right = QVBoxLayout()
        main.addLayout(right, stretch=1)

        # Controls
        ctrl = QGroupBox("Controls")
        ctrl_layout = QVBoxLayout(ctrl)
        self.btn_step = QPushButton("Step Once")
        self.btn_step.setMaximumWidth(150)
        self.btn_step.clicked.connect(self._step_once)
        self.btn_play = QPushButton("Play / Pause")
        self.btn_play.setMaximumWidth(150)
        self.btn_play.clicked.connect(self._toggle_play)
        self.btn_reset = QPushButton("Reset")
        self.btn_reset.setMaximumWidth(150)
        self.btn_reset.clicked.connect(self._reset)
        self.chk_slow = QCheckBox("Slow motion")
        self.chk_slow.setMaximumWidth(150)
        self.chk_slow.setChecked(True)
        self.slider_speed = QSlider(Qt.Horizontal)
        self.slider_speed.setRange(50, 2000)
        self.slider_speed.setValue(STEP_DELAY_MS)
        self.slider_speed.valueChanged.connect(self._set_speed)
        ctrl_layout.addWidget(self.btn_step)
        ctrl_layout.addWidget(self.btn_play)
        ctrl_layout.addWidget(self.btn_reset)
        ctrl_layout.addWidget(self.chk_slow)
        ctrl_layout.addWidget(QLabel("Step delay (ms):"))
        ctrl_layout.addWidget(self.slider_speed)
        right.addWidget(ctrl)

        # HUD / thoughts
        hud = QGroupBox("ANYA's Thoughts (HUD)")
        hud_layout = QVBoxLayout(hud)
        self.lbl_pos = QLabel("Position: start")
        self.lbl_action = QLabel("Selected: —")
        self.lbl_reason = QLabel("Reason: —")
        self.lbl_cost = QLabel("Cost: —")
        self.lbl_viol = QLabel("Violation: —")
        self.lbl_step = QLabel("Step: 0")
        self.txt_candidates = QTextEdit()
        self.txt_candidates.setReadOnly(True)
        self.txt_candidates.setMaximumHeight(200)
        self.txt_candidates.setStyleSheet(
            "QTextEdit { background: #1a1a2e; color: #e0e0ff; font-family: monospace; font-size: 12px; }"
        )
        for w in (self.lbl_pos, self.lbl_action, self.lbl_reason, self.lbl_cost,
                  self.lbl_viol, self.lbl_step, self.txt_candidates):
            hud_layout.addWidget(w)
        right.addWidget(hud)

        # Status
        self.lbl_status = QLabel("Ready — press Play or Step")
        self.lbl_status.setStyleSheet("color: #aaa; font-style: italic;")
        right.addWidget(self.lbl_status)
        right.addStretch()

        # ---- PyGame surface (off-screen rendering) ----
        pygame.init()
        self.surface = pygame.Surface((self.board_w + 40, self.board_h + 160))
        self.font = pygame.font.SysFont("monospace", 16)
        self.font_big = pygame.font.SysFont("monospace", 24, bold=True)
        self.font_piece = pygame.font.SysFont("DejaVu Sans", 32, bold=True)

        # ---- Timer for animation ----
        self.timer = QTimer()
        self.timer.timeout.connect(self._tick)
        self._playing = False

        # Initial render
        self._render()
        self._update_hud(None)

    # ------------------------------------------------------------------
    # Control handlers
    # ------------------------------------------------------------------
    def _set_speed(self, value: int) -> None:
        if self._playing:
            self.timer.stop()
            self.timer.start(value)

    def _toggle_play(self) -> None:
        if self.finished:
            self._reset()
            return
        self._playing = not self._playing
        if self._playing:
            delay = self.slider_speed.value() if self.chk_slow.isChecked() else 50
            self.timer.start(delay)
            self.lbl_status.setText("Playing…")
        else:
            self.timer.stop()
            self.lbl_status.setText("Paused")

    def _step_once(self) -> None:
        if self.finished:
            return
        self._tick()

    def _reset(self) -> None:
        self.timer.stop()
        self._playing = False
        self.finished = False
        self.step = 0
        self.world = make_world()
        self.board = self.world.context.get("board")
        self.memory = MemorySystem()
        self.engine = ThoughtEngine(
            PROFILE, self.memory,
            EngineConfig(horizon=2, max_projections=1000),
        )
        self.path = []
        self.current_trace = None
        self.selected_candidate = None
        self.btn_play.setText("Play / Pause")
        self.lbl_status.setText("Reset — press Play or Step")
        self._render()
        self._update_hud(None)

    # ------------------------------------------------------------------
    # Simulation tick
    # ------------------------------------------------------------------
    def _tick(self) -> None:
        if self.finished:
            self.timer.stop()
            return

        trace = self.engine.decide(self.world, PROFILE, trace_id=f"viz_{self.step}")
        sel_id = trace.get("selected")

        if sel_id is None:
            self.finished = True
            self.timer.stop()
            self.lbl_status.setText(
                f"FAIL-SAFE: {trace['fail_safe'].get('message', 'no feasible action')}"
            )
            self._render()
            self._update_hud(trace)
            return

        sel = next(c for c in trace["candidates"] if c.get("action_id") == sel_id)
        self.current_trace = trace
        self.selected_candidate = sel

        # Apply to real world
        apply_candidate(self.world, candidate_action(sel))
        self.board = self.world.context.get("board")
        last_move = self.world.context.get("last_move")
        if last_move:
            self.path.append((last_move["from_square"], last_move["to_square"]))
        self.step += 1

        ctx = self.world.context or {}
        side = ctx.get("side_to_move", "white")
        fm = ctx.get("fullmove_number", 1)
        if sel is not None:
            self.lbl_status.setText(
                f"Selected: {sel['action_id']}  side={side} move={fm}  "
                f"cost={sel.get('cost', 0):.4f} viol={sel.get('total_violation', 0):.4f}"
            )
        self._render()
        self._update_hud(trace)

    # ------------------------------------------------------------------
    # Rendering (PyGame off-screen -> QImage -> QLabel)
    # ------------------------------------------------------------------
    def _render(self) -> None:
        s = self.surface
        s.fill((10, 10, 16))

        # Draw floor shading
        for r in range(self.rows):
            for c in range(self.cols):
                x = 20 + c * CELL_SIZE
                y = 20 + r * CELL_SIZE
                shade = COL_FLOOR if (r + c) % 2 == 0 else COL_FLOOR_SHADE
                pygame.draw.rect(s, shade, (x, y, CELL_SIZE, CELL_SIZE))
                pygame.draw.line(s, (255, 255, 255, 40), (x, y), (x + CELL_SIZE - 1, y), 1)
                pygame.draw.line(s, (255, 255, 255, 40), (x, y), (x, y + CELL_SIZE - 1), 1)

        # Draw board squares (light/dark)
        for r in range(self.rows):
            for c in range(self.cols):
                x = 20 + c * CELL_SIZE
                y = 20 + r * CELL_SIZE
                if (c + r) % 2 == 1:
                    pygame.draw.rect(s, COL_DARK_SQUARE, (x, y, CELL_SIZE, CELL_SIZE))

        # Draw path trail (last moves)
        for from_sq, to_sq in self.path[-4:]:
            tf, tr = SQUARE_TO_INDEX[to_sq] % 8, SQUARE_TO_INDEX[to_sq] // 8
            tx = 20 + tf * CELL_SIZE + CELL_SIZE // 4
            ty = 20 + tr * CELL_SIZE + CELL_SIZE // 4
            pygame.draw.rect(s, COL_PATH_DIM, (tx, ty, CELL_SIZE // 2, CELL_SIZE // 2))

        # Draw last move highlight
        ctx = self.world.context or {}
        last_move = ctx.get("last_move")
        if last_move:
            for sq in (last_move.get("from_square"), last_move.get("to_square")):
                f, r = SQUARE_TO_INDEX[sq] % 8, SQUARE_TO_INDEX[sq] // 8
                x = 20 + f * CELL_SIZE
                y = 20 + r * CELL_SIZE
                glow = pygame.Surface((CELL_SIZE, CELL_SIZE), pygame.SRCALPHA)
                pygame.draw.rect(glow, COL_LAST_MOVE, (0, 0, CELL_SIZE, CELL_SIZE))
                s.blit(glow, (x, y))

        # Draw check highlight on side-to-move king
        side = ctx.get("side_to_move", "white")
        board = self.board
        if board is not None and is_king_in_check(board, side):
            ks = find_king(board, side)
            if ks:
                f, r = SQUARE_TO_INDEX[ks] % 8, SQUARE_TO_INDEX[ks] // 8
                x = 20 + f * CELL_SIZE
                y = 20 + r * CELL_SIZE
                glow = pygame.Surface((CELL_SIZE, CELL_SIZE), pygame.SRCALPHA)
                pygame.draw.rect(glow, COL_CHECK, (0, 0, CELL_SIZE, CELL_SIZE))
                s.blit(glow, (x, y))

        # Draw pieces
        for r in range(self.rows):
            for c in range(self.cols):
                symbol = board[r][c] if board else None
                if symbol is None:
                    continue
                color = "white" if symbol.isupper() else "black"
                ptype = symbol.upper()
                glyph = PIECE_SYMBOLS[color].get(ptype, "?")
                piece_color = PIECE_COLORS[color]
                x = 20 + c * CELL_SIZE
                y = 20 + r * CELL_SIZE
                text = self.font_piece.render(glyph, True, piece_color)
                tw = text.get_width()
                th = text.get_height()
                s.blit(text, (x + (CELL_SIZE - tw) // 2, y + (CELL_SIZE - th) // 2))

        # HUD overlay on the canvas surface
        hud = pygame.Surface((self.board_w + 40, 120), pygame.SRCALPHA)
        hud.fill(COL_HUD_BG)
        pygame.draw.rect(hud, (80, 80, 100), (0, 0, self.board_w + 40, 120), 2)

        title = self.font_big.render("ANYA — Spaciotemporal Chess Reasoning", True, COL_HUD_TEXT)
        hud.blit(title, (10, 6))

        ctx = self.world.context or {}
        side = ctx.get("side_to_move", "white")
        fm = ctx.get("fullmove_number", 1)
        pos_txt = self.font.render(f"Side: {side}   Move: {fm}   Step: {self.step}", True, COL_HUD_TEXT)
        hud.blit(pos_txt, (10, 34))

        step_txt = self.font.render(f"Board: {ctx.get('fen', '—')[:40]}", True, COL_HUD_TEXT)
        hud.blit(step_txt, (320, 34))

        if self.selected_candidate is not None:
            sel = self.selected_candidate
            act_txt = self.font.render(f"Selected: {sel['action_id']}", True, COL_HUD_GOOD)
            hud.blit(act_txt, (10, 56))
            cost_txt = self.font.render(f"Cost: {sel.get('cost', 0):.4f}   Violation: {sel.get('total_violation', 0):.4f}", True, COL_HUD_TEXT)
            hud.blit(cost_txt, (250, 56))
            proj_txt = self.font.render(f"Projection confidence: {sel.get('projection_confidence', 0):.2f}", True, COL_HUD_TEXT)
            hud.blit(proj_txt, (500, 56))
        else:
            idle = self.font.render("Waiting to start…", True, (150, 150, 160))
            hud.blit(idle, (10, 56))

        s.blit(hud, (0, self.board_h + 20))

        # Convert to QImage and show
        data = pygame.image.tostring(s, "RGBA")
        img = QImage(data, s.get_width(), s.get_height(), QImage.Format_RGBA8888)
        pix = QPixmap.fromImage(img)
        self.canvas.setPixmap(pix)

    # ------------------------------------------------------------------
    # HUD text panel (PySide6 side panel)
    # ------------------------------------------------------------------
    def _update_hud(self, trace) -> None:
        ctx = self.world.context or {}
        side = ctx.get("side_to_move", "white")
        fm = ctx.get("fullmove_number", 1)
        self.lbl_pos.setText(f"Side: {side}   Move: {fm}")
        self.lbl_step.setText(f"Step: {self.step}")

        if trace is None:
            self.lbl_action.setText("Selected: —")
            self.lbl_reason.setText("Reason: —")
            self.lbl_cost.setText("Cost: —")
            self.lbl_viol.setText("Violation: —")
            self.txt_candidates.setPlainText("Press Play or Step to begin ANYA's navigation.")
            return

        sel = self.selected_candidate
        if sel is not None:
            self.lbl_action.setText(f"Selected: {sel['action_id']}")
            self.lbl_cost.setText(f"Cost: {sel.get('cost', 0):.4f}")
            self.lbl_viol.setText(f"Violation: {sel.get('total_violation', 0):.4f}")
        else:
            self.lbl_action.setText("Selected: FAIL-SAFE")
            self.lbl_cost.setText("Cost: —")
            self.lbl_viol.setText("Violation: —")

        reason = trace.get("reason", "")
        self.lbl_reason.setText(f"Reason: {reason}")

        # Candidate list
        lines = []
        lines.append("Candidates evaluated this step:")
        lines.append("-" * 44)
        for c in trace.get("candidates", []):
            status = "FEASIBLE" if c.get("feasible") else "REJECTED"
            marker = ">>> " if c.get("action_id") == trace.get("selected") else "    "
            rej = f"  [rejected: {c.get('rejection_reason')}]" if c.get("rejection_reason") else ""
            lines.append(
                f"{marker}{c.get('action_id'):<14} {status:<10} "
                f"cost={c.get('cost', 0):.4f} viol={c.get('total_violation', 0):.4f}{rej}"
            )
        if trace.get("fail_safe"):
            fs = trace["fail_safe"]
            lines.append("")
            lines.append(f"Fail-safe: {fs.get('message', '')}")
        self.txt_candidates.setPlainText("\n".join(lines))


def main() -> None:
    app = QApplication(sys.argv)
    win = ChessVisualizer()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
