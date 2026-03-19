/*
 * ANYA: Passage Maze Axiom Implementation
 * Copyright (C) 2026 Diptopal Basu (embeddedfreedom)
 * License: MIT (Logic remains MIT, Core is GPL v2)
 */


#include "anya_types.h"
#include <string.h>
#include <stdio.h>

/* Forward declarations of the sub-module logic */
static void evaluate_passages(anya_shm_t *shm);
static void evaluate_creatures(anya_shm_t *shm);
static void evaluate_gates(anya_shm_t *shm);

/* Define the Sub-Axiom Nodes */
static anya_axiom_t axiom_passages  = { .name = "Passage_Geo", .id = 0x11, .evaluate = evaluate_passages };
static anya_axiom_t axiom_creatures = { .name = "Entity_Kin", .id = 0x12, .evaluate = evaluate_creatures };
static anya_axiom_t axiom_gates     = { .name = "Gate_Mech",   .id = 0x13, .evaluate = evaluate_gates };

/* The Dispatch Array */
static anya_axiom_t *maze_sub_axioms[] = { &axiom_passages, &axiom_creatures, &axiom_gates };

/* THE EXPORTED MASTER STRUCTURE */
anya_axiom_t master_axiom = {
    .name = "Passage_Maze_Universal",
    .id = 0x01,
    .evaluate = NULL, // Master only coordinates
    .children = maze_sub_axioms,
    .child_count = 3
};
