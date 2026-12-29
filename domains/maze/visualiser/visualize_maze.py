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
"""
ANYA Maze Visualizer — PySide6 + PyGame

Shows ANYA navigating a maze in slow motion with a heads-up display of her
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
from domains.maze import PROFILE, make_world
from domains.maze.actions import apply_candidate
from core.engine import ThoughtEngine, EngineConfig
from core.memory import MemorySystem
from trace.log import candidate_action


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MAZE_FILE = Path("/tmp/complex_maze.json")
CELL_SIZE = 52          # pixels per maze cell (bigger cells = bigger maze)
FPS = 30
STEP_DELAY_MS = 600     # ms between ANYA's decisions (slow animation)

# Colours (3D-styled palette)
COL_WALL_TOP   = (60, 60, 70)
COL_WALL_SIDE  = (40, 40, 45)
COL_WALL_HIGHL = (90, 90, 100)
COL_FLOOR      = (230, 230, 230)
COL_FLOOR_SHADE= (200, 200, 210)
COL_AGENT      = (255, 100, 100)
COL_AGENT_SHAD = (200, 60, 60)
COL_EXIT       = (100, 255, 100)
COL_EXIT_GLOW  = (150, 255, 150)
COL_PATH       = (255, 220, 120)
COL_PATH_DIM   = (200, 170, 90)
COL_HUD_BG     = (20, 20, 30, 220)
COL_HUD_TEXT   = (240, 240, 255)
COL_HUD_GOOD   = (120, 255, 120)
COL_HUD_BAD    = (255, 120, 120)
COL_HUD_WARN   = (255, 220, 100)


class MazeVisualizer(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("ANYA — Maze Navigation Visualizer")
        self.resize(1400, 900)

        # ---- Load maze ----
        self.maze, self.start, self.exit_pos = self._load_maze()
        self.rows = len(self.maze)
        self.cols = len(self.maze[0])
        self.maze_w = self.cols * CELL_SIZE
        self.maze_h = self.rows * CELL_SIZE

        # ---- ANYA engine ----
        self.world = make_world(maze=self.maze, start_pos=self.start)
        self.memory = MemorySystem()
        self.engine = ThoughtEngine(
            PROFILE, self.memory,
            EngineConfig(horizon=5, max_projections=10000),
        )
        self.step = 0
        self.path = [self.start]
        self.finished = False
        self.current_trace = None
        self.selected_candidate = None

        # ---- UI layout ----
        central = QWidget()
        self.setCentralWidget(central)
        main = QHBoxLayout(central)

        # Left: pygame canvas
        self.canvas = QLabel()
        self.canvas.setFixedSize(self.maze_w + 40, self.maze_h + 160)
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
        self.lbl_pos = QLabel("Position: —")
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
        self.surface = pygame.Surface((self.maze_w + 40, self.maze_h + 160))
        self.font = pygame.font.SysFont("monospace", 16)
        self.font_big = pygame.font.SysFont("monospace", 20, bold=True)

        # ---- Timer for animation ----
        self.timer = QTimer()
        self.timer.timeout.connect(self._tick)
        self._playing = False

        # Initial render
        self._render()
        self._update_hud(None)

    # ------------------------------------------------------------------
    # Maze loading
    # ------------------------------------------------------------------
    def _load_maze(self):
        if MAZE_FILE.exists():
            data = json.loads(MAZE_FILE.read_text())
            maze = data["maze"]
            start = tuple(data["start"])
            exit_pos = tuple(data["exit"])
            # Ensure the exit cell is marked E
            maze[exit_pos[0]][exit_pos[1]] = "E"
            return maze, start, exit_pos

        # Fallback: default 11x11 maze
        from domains.maze.objects import DEFAULT_MAZE, DEFAULT_START_POS
        maze = [row[:] for row in DEFAULT_MAZE]
        # find exit
        exit_pos = None
        for r in range(len(maze)):
            for c in range(len(maze[r])):
                if maze[r][c] == "E":
                    exit_pos = (r, c)
        return maze, DEFAULT_START_POS, exit_pos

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
        self.world = make_world(maze=self.maze, start_pos=self.start)
        self.memory = MemorySystem()
        self.engine = ThoughtEngine(
            PROFILE, self.memory,
            EngineConfig(horizon=5, max_projections=10000),
        )
        self.path = [self.start]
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
                f"FAIL-SAFE at {self.world.context['agent_pos']}: "
                f"{trace['fail_safe'].get('message', 'no feasible action')}"
            )
            self._render()
            self._update_hud(trace)
            return

        sel = next(c for c in trace["candidates"] if c.get("action_id") == sel_id)
        self.current_trace = trace
        self.selected_candidate = sel

        # Apply to real world
        apply_candidate(self.world, candidate_action(sel))
        self.path.append(tuple(self.world.context["agent_pos"]))
        self.step += 1

        pos = self.world.context["agent_pos"]
        if pos == self.exit_pos:
            self.finished = True
            self.timer.stop()
            self.lbl_status.setText(
                f"ANYA REACHED THE EXIT at {pos} in {self.step} steps!"
            )
            self._render()
            self._update_hud(trace)
            return

        self._render()
        self._update_hud(trace)

    # ------------------------------------------------------------------
    # Rendering (PyGame off-screen -> QImage -> QLabel)
    # ------------------------------------------------------------------
    def _render(self) -> None:
        s = self.surface
        s.fill((10, 10, 16))

        # Draw floor with subtle shading
        for r in range(self.rows):
            for c in range(self.cols):
                x = 20 + c * CELL_SIZE
                y = 20 + r * CELL_SIZE
                shade = COL_FLOOR if (r + c) % 2 == 0 else COL_FLOOR_SHADE
                pygame.draw.rect(s, shade, (x, y, CELL_SIZE, CELL_SIZE))
                # slight bevel for 3D effect
                pygame.draw.line(s, (255, 255, 255, 40), (x, y), (x + CELL_SIZE - 1, y), 1)
                pygame.draw.line(s, (255, 255, 255, 40), (x, y), (x, y + CELL_SIZE - 1), 1)

        # Draw walls with 3D bevel (top light, side dark)
        for r in range(self.rows):
            for c in range(self.cols):
                if self.maze[r][c] == "#":
                    x = 20 + c * CELL_SIZE
                    y = 20 + r * CELL_SIZE
                    # top face
                    pygame.draw.rect(s, COL_WALL_TOP, (x + 2, y + 2, CELL_SIZE - 4, CELL_SIZE - 4))
                    # side bevel (right + bottom) for depth
                    pygame.draw.line(s, COL_WALL_SIDE, (x + CELL_SIZE - 2, y + 2),
                                     (x + CELL_SIZE - 2, y + CELL_SIZE - 2), 3)
                    pygame.draw.line(s, COL_WALL_SIDE, (x + 2, y + CELL_SIZE - 2),
                                     (x + CELL_SIZE - 2, y + CELL_SIZE - 2), 3)
                    # highlight top-left edge
                    pygame.draw.line(s, COL_WALL_HIGHL, (x + 2, y + 2),
                                     (x + CELL_SIZE - 3, y + 2), 2)
                    pygame.draw.line(s, COL_WALL_HIGHL, (x + 2, y + 2),
                                     (x + 2, y + CELL_SIZE - 3), 2)

        # Draw path taken (dimmed trail)
        for pos in self.path[:-1]:
            r, c = pos
            x = 20 + c * CELL_SIZE + CELL_SIZE // 4
            y = 20 + r * CELL_SIZE + CELL_SIZE // 4
            pygame.draw.rect(s, COL_PATH_DIM, (x, y, CELL_SIZE // 2, CELL_SIZE // 2))

        # Draw exit with glow
        er, ec = self.exit_pos
        ex = 20 + ec * CELL_SIZE
        ey = 20 + er * CELL_SIZE
        glow = pygame.Surface((CELL_SIZE, CELL_SIZE), pygame.SRCALPHA)
        pygame.draw.circle(glow, COL_EXIT_GLOW + (120,), (CELL_SIZE // 2, CELL_SIZE // 2), CELL_SIZE // 2 - 4)
        s.blit(glow, (ex, ey))
        pygame.draw.rect(s, COL_EXIT, (ex + 6, ey + 6, CELL_SIZE - 12, CELL_SIZE - 12), border_radius=6)
        exit_txt = self.font_big.render("E", True, (40, 40, 40))
        s.blit(exit_txt, (ex + CELL_SIZE // 2 - 6, ey + CELL_SIZE // 2 - 8))

        # Draw ANYA (agent) as a shaded circle with direction indicator
        ar, ac = self.world.context["agent_pos"]
        ax = 20 + ac * CELL_SIZE
        ay = 20 + ar * CELL_SIZE
        cx = ax + CELL_SIZE // 2
        cy = ay + CELL_SIZE // 2
        radius = CELL_SIZE // 3
        # shadow
        pygame.draw.circle(s, COL_AGENT_SHAD, (cx + 4, cy + 4), radius)
        # body
        pygame.draw.circle(s, COL_AGENT, (cx, cy), radius)
        # highlight for 3D sphere look
        pygame.draw.circle(s, (255, 180, 180), (cx - radius // 3, cy - radius // 3), radius // 3)

        # Direction indicator (small triangle pointing last move)
        if len(self.path) >= 2:
            prev = self.path[-2]
            dr = ar - prev[0]
            dc = ac - prev[1]
            if dr == -1: tip = (cx, cy - radius)
            elif dr == 1: tip = (cx, cy + radius)
            elif dc == -1: tip = (cx - radius, cy)
            elif dc == 1: tip = (cx + radius, cy)
            else: tip = (cx, cy)
            pygame.draw.line(s, (255, 255, 255), (cx, cy), tip, 3)

        # HUD overlay on the canvas surface
        hud = pygame.Surface((self.maze_w + 40, 120), pygame.SRCALPHA)
        hud.fill(COL_HUD_BG)
        pygame.draw.rect(hud, (80, 80, 100), (0, 0, self.maze_w + 40, 120), 2)

        title = self.font_big.render("ANYA — Spaciotemporal Maze Navigation", True, COL_HUD_TEXT)
        hud.blit(title, (10, 6))

        pos_txt = self.font.render(f"Position: {self.world.context['agent_pos']}   Exit: {self.exit_pos}", True, COL_HUD_TEXT)
        hud.blit(pos_txt, (10, 34))

        step_txt = self.font.render(f"Step: {self.step}", True, COL_HUD_TEXT)
        hud.blit(step_txt, (300, 34))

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

        s.blit(hud, (0, self.maze_h + 20))

        # Convert to QImage and show
        data = pygame.image.tostring(s, "RGBA")
        img = QImage(data, s.get_width(), s.get_height(), QImage.Format_RGBA8888)
        pix = QPixmap.fromImage(img)
        self.canvas.setPixmap(pix)

    # ------------------------------------------------------------------
    # HUD text panel (PySide6 side panel)
    # ------------------------------------------------------------------
    def _update_hud(self, trace) -> None:
        pos = self.world.context["agent_pos"]
        self.lbl_pos.setText(f"Position: {pos}   Exit: {self.exit_pos}")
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
    win = MazeVisualizer()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
