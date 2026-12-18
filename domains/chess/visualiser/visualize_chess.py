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
'''
ANYA Chess Visualizer — pygame + OpenGL

Runs the ANYA ThoughtEngine step by step on the chess domain and renders the
board in 3D: white pieces as light cubes, black pieces as dark cubes, piece
type encoded by height.  A heads-up display shows the selected move, side to
move, cost, violation, projection confidence, and auto-play speed.

Controls:
  SPACE  — step one engine decision
  P      — toggle auto-play on/off
  + / UP — faster auto-play
  - / DN — slower auto-play
  R      — reset to starting position
  ESC    — quit

No neural networks, no LLMs.  Pure pygame + OpenGL.
'''

import sys

import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *
import math

# --- ANYA core imports ---
from domains.chess import PROFILE, make_world, DEFAULT_BOARD
from domains.chess.actions import apply_candidate, piece_at, SQUARE_NAMES
from domains.chess.objects import INDEX_TO_SQUARE, square_to_index
from core.engine import ThoughtEngine, EngineConfig
from core.memory import MemorySystem
from trace.log import candidate_action

# --- DISPLAY ---
DISPLAY = [1000, 800]

# --- COLORS ---
COL_LIGHT_SQUARE = (0.90, 0.90, 0.92)
COL_DARK_SQUARE  = (0.55, 0.70, 0.85)
COL_WHITE_PIECE  = (0.95, 0.95, 0.98)
COL_BLACK_PIECE  = (0.15, 0.15, 0.20)
COL_HIGHLIGHT    = (0.30, 0.80, 0.30, 0.35)
COL_LAST_MOVE    = (0.90, 0.90, 0.20, 0.30)
COL_CHECK        = (0.90, 0.20, 0.20, 0.45)

# Piece height by type (K tallest, P shortest)
PIECE_HEIGHT = {"K": 1.4, "Q": 1.2, "R": 1.0, "B": 0.9, "N": 0.85, "P": 0.7}
PIECE_RADIUS = 0.35

# --- GLOBAL STATE ---
world = None
engine = None
memory = None
step = 0
finished = False
selected_candidate = None
current_trace = None
status_text = "Ready — press SPACE to step, P to auto-play"
auto_play = False
play_timer = 0.0
step_delay = 0.8          # seconds between auto-play steps
candidate_count = 0       # candidates evaluated at last step


def draw_cube(r, g, b, size=1.0):
    glColor3f(r, g, b)
    s = size / 2.0
    glBegin(GL_QUADS)
    glVertex3f(-s, s, -s); glVertex3f(s, s, -s); glVertex3f(s, s, s); glVertex3f(-s, s, s)
    glVertex3f(-s, -s, -s); glVertex3f(-s, -s, s); glVertex3f(s, -s, s); glVertex3f(s, -s, -s)
    glVertex3f(-s, -s, s); glVertex3f(s, -s, s); glVertex3f(s, s, s); glVertex3f(-s, s, s)
    glVertex3f(-s, -s, -s); glVertex3f(-s, s, -s); glVertex3f(s, s, -s); glVertex3f(s, -s, -s)
    glVertex3f(-s, -s, -s); glVertex3f(-s, -s, s); glVertex3f(-s, s, s); glVertex3f(-s, s, -s)
    glVertex3f(s, -s, -s); glVertex3f(s, s, -s); glVertex3f(s, s, s); glVertex3f(s, -s, s)
    glEnd()


def draw_square(x, z, r, g, b, a=1.0, size=1.0):
    glColor4f(r, g, b, a)
    s = size / 2.0
    glBegin(GL_QUADS)
    glVertex3f(x - s, 0, z - s)
    glVertex3f(x + s, 0, z - s)
    glVertex3f(x + s, 0, z + s)
    glVertex3f(x - s, 0, z + s)
    glEnd()


def draw_piece(symbol, x, z):
    """Draw a chess piece as a colored cylinder of type-dependent height."""
    if symbol is None:
        return
    color = "white" if symbol.isupper() else "black"
    ptype = symbol.upper()
    r, g, b = COL_WHITE_PIECE if color == "white" else COL_BLACK_PIECE
    h = PIECE_HEIGHT.get(ptype, 0.8)
    glPushMatrix()
    glTranslatef(x, h / 2.0, z)
    glColor3f(r, g, b)
    slices = 16
    glBegin(GL_TRIANGLE_FAN)
    glVertex3f(0, h / 2.0, 0)
    for i in range(slices + 1):
        ang = 2 * math.pi * i / slices
        glVertex3f(PIECE_RADIUS * math.cos(ang), h / 2.0, PIECE_RADIUS * math.sin(ang))
    glEnd()
    glBegin(GL_QUAD_STRIP)
    for i in range(slices + 1):
        ang = 2 * math.pi * i / slices
        glVertex3f(PIECE_RADIUS * math.cos(ang), 0, PIECE_RADIUS * math.sin(ang))
        glVertex3f(PIECE_RADIUS * math.cos(ang), h / 2.0, PIECE_RADIUS * math.sin(ang))
    glEnd()
    glBegin(GL_TRIANGLE_FAN)
    glVertex3f(0, 0, 0)
    for i in range(slices, -1, -1):
        ang = 2 * math.pi * i / slices
        glVertex3f(PIECE_RADIUS * math.cos(ang), 0, PIECE_RADIUS * math.sin(ang))
    glEnd()
    glPopMatrix()


def draw_ui_overlay(display):
    """ Renders the green text HUD with black background bar (pendulum style). """
    glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity()
    glOrtho(0, display[0], 0, display[1], -1, 1)
    glMatrixMode(GL_MODELVIEW); glPushMatrix(); glLoadIdentity()
    glDisable(GL_DEPTH_TEST)
    glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    header_height = 130
    glColor4f(0.0, 0.0, 0.0, 0.75)
    glBegin(GL_QUADS)
    glVertex2f(0, display[1] - header_height)
    glVertex2f(display[0], display[1] - header_height)
    glVertex2f(display[0], display[1])
    glVertex2f(0, display[1])
    glEnd()

    font = pygame.font.SysFont('Consolas', 19, bold=True)
    font_sm = pygame.font.SysFont('Consolas', 17)

    # Line 1: status / last decision
    surf_t = font.render(status_text, True, (0, 255, 150))

    # Line 2: step / side / move / auto-play / speed / finished
    ctx = world.context or {}
    side = ctx.get("side_to_move", "white")
    fm = ctx.get("fullmove_number", 1)
    last_move = ctx.get("last_move")
    mv_txt = ""
    if last_move:
        mv_txt = f"  {last_move['from_square']}→{last_move['to_square']}"
    cost_txt = ""
    viol_txt = ""
    conf_txt = ""
    if selected_candidate is not None:
        cost_txt = f"  cost={selected_candidate.get('cost', 0):.4f}"
        viol_txt = f"  viol={selected_candidate.get('total_violation', 0):.4f}"
        conf_txt = f"  conf={selected_candidate.get('projection_confidence', 0):.2f}"
    surf_s = font_sm.render(
        f"Step: {step}   Side: {side}   Move: {fm}{mv_txt}"
        f"{cost_txt}{viol_txt}{conf_txt}"
        f"   Cands: {candidate_count}"
        f"   Auto: {'ON' if auto_play else 'OFF'}  "
        f"delay={step_delay:.2f}s   "
        f"{'FINISHED' if finished else 'RUNNING'}",
        True, (255, 255, 255),
    )

    # Line 3: controls hint
    surf_h = font_sm.render(
        "SPACE=step  P=auto-play  +/-=speed  R=reset  ESC=quit",
        True, (180, 180, 200),
    )

    glWindowPos2d(30, display[1] - 36)
    glDrawPixels(
        surf_t.get_width(), surf_t.get_height(),
        GL_RGBA, GL_UNSIGNED_BYTE, pygame.image.tostring(surf_t, "RGBA", True),
    )
    glWindowPos2d(30, display[1] - 70)
    glDrawPixels(
        surf_s.get_width(), surf_s.get_height(),
        GL_RGBA, GL_UNSIGNED_BYTE, pygame.image.tostring(surf_s, "RGBA", True),
    )
    glWindowPos2d(30, display[1] - 102)
    glDrawPixels(
        surf_h.get_width(), surf_h.get_height(),
        GL_RGBA, GL_UNSIGNED_BYTE, pygame.image.tostring(surf_h, "RGBA", True),
    )

    glDisable(GL_BLEND); glEnable(GL_DEPTH_TEST); glPopMatrix()
    glMatrixMode(GL_PROJECTION); glPopMatrix(); glMatrixMode(GL_MODELVIEW)


def reset_engine():
    """Reset to the starting position."""
    global world, engine, memory, step, finished, selected_candidate, \
        current_trace, status_text, candidate_count
    world = make_world()
    memory = MemorySystem()
    engine = ThoughtEngine(
        PROFILE, memory, EngineConfig(horizon=2, max_projections=1000),
    )
    step = 0
    finished = False
    selected_candidate = None
    current_trace = None
    candidate_count = 0
    status_text = "Reset — press SPACE to step, P to auto-play"


def step_engine():
    global world, engine, memory, step, finished, selected_candidate, \
        current_trace, status_text, candidate_count
    if finished:
        return
    trace = engine.decide(world, PROFILE, trace_id=f"viz_{step}")
    sel_id = trace.get("selected")
    if sel_id is None:
        finished = True
        status_text = f"FAIL-SAFE: {trace['fail_safe'].get('message', 'no feasible action')}"
        return
    sel = next(c for c in trace["candidates"] if c.get("action_id") == sel_id)
    current_trace = trace
    selected_candidate = sel
    candidate_count = len(trace.get("candidates", []))
    apply_candidate(world, candidate_action(sel))
    step += 1
    ctx = world.context or {}
    side = ctx.get("side_to_move", "white")
    fm = ctx.get("fullmove_number", 1)
    cost = sel.get('cost', 0)
    viol = sel.get('total_violation', 0)
    conf = sel.get('projection_confidence', 0)
    status_text = (
        f"Selected: {sel['action_id']}  side={side} move={fm}  "
        f"cost={cost:.4f} viol={viol:.4f} conf={conf:.2f}"
    )


def main():
    global world, engine, memory, step, finished, auto_play, play_timer, step_delay

    pygame.init()
    display = DISPLAY[:]
    pygame.display.set_mode(display, DOUBLEBUF | OPENGL | RESIZABLE)
    pygame.display.set_caption("ANYA — Chess Visualizer")
    glClearColor(0.82, 0.82, 0.85, 1.0)
    glEnable(GL_DEPTH_TEST)

    # ---- init engine ----
    reset_engine()

    view_rot_x, view_rot_y, zoom = 20, 45, -16
    mouse_down = False
    last_mouse_pos = (0, 0)
    clock = pygame.time.Clock()

    while True:
        dt = clock.tick(60) / 1000.0
        for event in pygame.event.get():
            if event.type == QUIT:
                pygame.quit()
                return
            if event.type == VIDEORESIZE:
                display[0], display[1] = event.w, event.h
                glViewport(0, 0, display[0], display[1])
            if event.type == KEYDOWN:
                if event.key == K_ESCAPE:
                    pygame.quit()
                    return
                if event.key == K_SPACE:
                    step_engine()
                if event.key == K_p:
                    auto_play = not auto_play
                if event.key in (K_EQUALS, K_KP_PLUS, K_UP):
                    step_delay = max(0.1, step_delay - 0.1)
                    status_text = f"Auto-play delay: {step_delay:.2f}s"
                if event.key in (K_MINUS, K_KP_MINUS, K_DOWN):
                    step_delay = min(3.0, step_delay + 0.1)
                    status_text = f"Auto-play delay: {step_delay:.2f}s"
                if event.key == K_r:
                    reset_engine()
            if event.type == MOUSEBUTTONDOWN:
                mouse_down = True
                last_mouse_pos = event.pos
            if event.type == MOUSEBUTTONUP:
                mouse_down = False
            if event.type == MOUSEMOTION and mouse_down:
                dx, dy = event.pos[0] - last_mouse_pos[0], event.pos[1] - last_mouse_pos[1]
                if pygame.mouse.get_pressed()[0]:
                    view_rot_y += dx * 0.5
                    view_rot_x += dy * 0.5
                if pygame.mouse.get_pressed()[2]:
                    zoom += dy * 0.1
                last_mouse_pos = event.pos

        if auto_play and not finished:
            play_timer += dt
            if play_timer > step_delay:
                step_engine()
                play_timer = 0.0

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(45, (display[0] / display[1]), 0.1, 100.0)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glTranslatef(0, -5, zoom)
        glRotatef(view_rot_x, 1, 0, 0)
        glRotatef(view_rot_y, 0, 1, 0)

        # Board offset: center the 8x8 board at origin
        ox = -3.5
        oz = -3.5

        # Draw board squares
        for rank in range(8):
            for file in range(8):
                x = ox + file
                z = oz + rank
                is_light = (file + rank) % 2 == 0
                r, g, b = COL_LIGHT_SQUARE if is_light else COL_DARK_SQUARE
                draw_square(x, z, r, g, b, size=1.0)

        # Highlight last move squares
        ctx = world.context or {}
        last_move = ctx.get("last_move")
        if last_move:
            for sq in (last_move.get("from_square"), last_move.get("to_square")):
                f, r = square_to_index(sq) % 8, square_to_index(sq) // 8
                x = ox + f
                z = oz + r
                draw_square(x, z, *COL_LAST_MOVE, size=1.0)

        # Highlight king in check
        side = ctx.get("side_to_move", "white")
        board = ctx.get("board")
        if board is not None:
            from domains.chess.actions import find_king, is_king_in_check
            if is_king_in_check(board, side):
                ks = find_king(board, side)
                if ks:
                    f, r = square_to_index(ks) % 8, square_to_index(ks) // 8
                    x = ox + f
                    z = oz + r
                    draw_square(x, z, *COL_CHECK, size=1.0)

        # Draw pieces
        for rank in range(8):
            for file in range(8):
                symbol = board[rank][file] if board else None
                if symbol is None:
                    continue
                x = ox + file
                z = oz + rank
                draw_piece(symbol, x, z)

        draw_ui_overlay(display)
        pygame.display.flip()


if __name__ == "__main__":
    main()
