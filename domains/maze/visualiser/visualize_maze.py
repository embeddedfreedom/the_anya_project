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
ANYA Maze Visualizer — pygame + OpenGL

Runs the ANYA ThoughtEngine step by step on the maze domain and renders the
spatiotemporal projection in 3D: walls as cubes, the agent as a moving cube,
the exit as a glowing cube.  A heads-up display shows the selected candidate,
cost, violation, and projection confidence.

No neural networks, no LLMs.  Pure pygame + OpenGL.
'''

import sys
from pathlib import Path

import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *
import math

# --- ANYA core imports ---
from domains.maze import PROFILE, make_world, DEFAULT_MAZE
from domains.maze.objects import DEFAULT_START_POS
from domains.maze.actions import apply_candidate
from core.engine import ThoughtEngine, EngineConfig
from core.memory import MemorySystem
from trace.log import candidate_action

# --- DISPLAY ---
DISPLAY = [1200, 800]

# --- COLORS ---
COL_WALL = (0.15, 0.15, 0.20)
COL_WALL_TOP = (0.35, 0.35, 0.42)
COL_FLOOR = (0.90, 0.90, 0.92)
COL_AGENT = (0.95, 0.25, 0.25)
COL_EXIT = (0.25, 0.95, 0.25)
COL_PATH = (0.95, 0.85, 0.30)
COL_GRID = (0.70, 0.70, 0.72)

CELL = 1.0

# --- GLOBAL STATE (shared with render loop) ---
world = None
engine = None
memory = None
path = []
step = 0
finished = False
selected_candidate = None
current_trace = None
status_text = "Ready — press SPACE to step, P to auto-play"
maze = None
start_pos = None
exit_pos = None
rows = 0
cols = 0


def draw_cube(r, g, b, size=1.0):
    glColor3f(r, g, b)
    s = size / 2.0
    # top
    glBegin(GL_QUADS)
    glVertex3f(-s, s, -s); glVertex3f(s, s, -s); glVertex3f(s, s, s); glVertex3f(-s, s, s)
    # bottom
    glVertex3f(-s, -s, -s); glVertex3f(-s, -s, s); glVertex3f(s, -s, s); glVertex3f(s, -s, -s)
    # front
    glVertex3f(-s, -s, s); glVertex3f(s, -s, s); glVertex3f(s, s, s); glVertex3f(-s, s, s)
    # back
    glVertex3f(-s, -s, -s); glVertex3f(-s, s, -s); glVertex3f(s, s, -s); glVertex3f(s, -s, -s)
    # left
    glVertex3f(-s, -s, -s); glVertex3f(-s, -s, s); glVertex3f(-s, s, s); glVertex3f(-s, s, -s)
    # right
    glVertex3f(s, -s, -s); glVertex3f(s, s, -s); glVertex3f(s, s, s); glVertex3f(s, -s, s)
    glEnd()


def draw_ui_overlay(display):
    """ Renders the green text HUD with black background bar (pendulum style). """
    glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity()
    glOrtho(0, display[0], 0, display[1], -1, 1)
    glMatrixMode(GL_MODELVIEW); glPushMatrix(); glLoadIdentity()
    glDisable(GL_DEPTH_TEST)
    glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    header_height = 100
    glColor4f(0.0, 0.0, 0.0, 0.7)
    glBegin(GL_QUADS)
    glVertex2f(0, display[1] - header_height)
    glVertex2f(display[0], display[1] - header_height)
    glVertex2f(display[0], display[1])
    glVertex2f(0, display[1])
    glEnd()

    font = pygame.font.SysFont('Consolas', 20, bold=True)
    surf_t = font.render(status_text, True, (0, 255, 150))
    surf_s = font.render(
        f"Step: {step}   {'FINISHED' if finished else 'RUNNING'}   "
        f"Auto-play: {'ON' if auto_play else 'OFF'}",
        True, (255, 255, 255),
    )

    glWindowPos2d(30, display[1] - 40)
    glDrawPixels(
        surf_t.get_width(), surf_t.get_height(),
        GL_RGBA, GL_UNSIGNED_BYTE, pygame.image.tostring(surf_t, "RGBA", True),
    )

    glWindowPos2d(30, display[1] - 75)
    glDrawPixels(
        surf_s.get_width(), surf_s.get_height(),
        GL_RGBA, GL_UNSIGNED_BYTE, pygame.image.tostring(surf_s, "RGBA", True),
    )

    glDisable(GL_BLEND); glEnable(GL_DEPTH_TEST); glPopMatrix()
    glMatrixMode(GL_PROJECTION); glPopMatrix(); glMatrixMode(GL_MODELVIEW)


def step_engine():
    global world, engine, memory, path, step, finished, selected_candidate, \
        current_trace, status_text, exit_pos, auto_play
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
    apply_candidate(world, candidate_action(sel))
    path.append(tuple(world.context["agent_pos"]))
    step += 1
    pos = world.context["agent_pos"]
    if pos == exit_pos:
        finished = True
        status_text = f"ANYA REACHED THE EXIT at {pos} in {step} steps!"
    else:
        cost = sel.get('cost', 0)
        viol = sel.get('total_violation', 0)
        status_text = f"Selected: {sel['action_id']}  cost={cost:.4f} viol={viol:.4f}"


# auto_play is declared in main(); referenced here as a module global.
auto_play = False


def main():
    pygame.init()
    display = DISPLAY[:]
    pygame.display.set_mode(display, DOUBLEBUF | OPENGL | RESIZABLE)
    pygame.display.set_caption("ANYA — Maze Visualizer")
    glClearColor(0.82, 0.82, 0.85, 1.0)
    glEnable(GL_DEPTH_TEST)

    # ---- init engine ----
    global world, engine, memory, path, step, finished, maze, start_pos, \
        exit_pos, rows, cols, auto_play
    maze = [row[:] for row in DEFAULT_MAZE]
    start_pos = DEFAULT_START_POS
    exit_pos = None
    for r in range(len(maze)):
        for c in range(len(maze[r])):
            if maze[r][c] == "E":
                exit_pos = (r, c)
    rows = len(maze)
    cols = len(maze[0])
    world = make_world(maze=maze, start_pos=start_pos)
    memory = MemorySystem()
    engine = ThoughtEngine(
        PROFILE, memory, EngineConfig(horizon=5, max_projections=10000),
    )
    path = [start_pos]
    step = 0
    finished = False
    auto_play = False

    view_rot_x, view_rot_y, zoom = 20, 45, -(rows + cols)
    mouse_down = False
    last_mouse_pos = (0, 0)
    clock = pygame.time.Clock()
    play_timer = 0.0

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
            if play_timer > 0.6:
                step_engine()
                play_timer = 0.0

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(45, (display[0] / display[1]), 0.1, 100.0)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glTranslatef(0, -3, zoom)
        glRotatef(view_rot_x, 1, 0, 0)
        glRotatef(view_rot_y, 0, 1, 0)

        # Grid floor
        glBegin(GL_LINES)
        glColor3f(*COL_GRID)
        half = max(rows, cols)
        for i in range(-half, half + 1):
            glVertex3f(-half, 0, i)
            glVertex3f(half, 0, i)
            glVertex3f(i, 0, -half)
            glVertex3f(i, 0, half)
        glEnd()

        # Draw maze cells (centered)
        ox = -cols / 2.0
        oz = -rows / 2.0
        for r in range(rows):
            for c in range(cols):
                x = ox + c
                z = oz + r
                sym = maze[r][c]
                if sym == "#":
                    glPushMatrix()
                    glTranslatef(x, 0.5, z)
                    draw_cube(*COL_WALL, size=0.85)
                    glPopMatrix()
                elif sym == "E":
                    glPushMatrix()
                    glTranslatef(x, 0.25, z)
                    draw_cube(*COL_EXIT, size=0.7)
                    glPopMatrix()

        # Draw path trail
        for pos in path[:-1]:
            r, c = pos
            x = ox + c
            z = oz + r
            glPushMatrix()
            glTranslatef(x, 0.05, z)
            draw_cube(*COL_PATH, size=0.5)
            glPopMatrix()

        # Draw agent
        ar, ac = world.context["agent_pos"]
        ax = ox + ac
        az = oz + ar
        glPushMatrix()
        glTranslatef(ax, 0.45, az)
        draw_cube(*COL_AGENT, size=0.6)
        glPopMatrix()

        # Direction indicator (line from prev to current)
        if len(path) >= 2:
            pr, pc = path[-2]
            px = ox + pc
            pz = oz + pr
            glBegin(GL_LINES)
            glColor3f(1, 1, 1)
            glVertex3f(px, 0.5, pz)
            glVertex3f(ax, 0.5, az)
            glEnd()

        draw_ui_overlay(display)
        pygame.display.flip()


if __name__ == "__main__":
    main()
