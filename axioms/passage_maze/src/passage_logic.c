/*
 * ANYA: Passage Maze Axiom Implementation
 * Copyright (C) 2026 Diptopal Basu (embeddedfreedom)
 * License: MIT (Logic remains MIT, Core is GPL v2)
 */

#include <stdio.h>
#include <string.h>
#include "anya_shared_memory.h"
#include "anya_core.h"

// --- SUB-AXIOM 1: GEOMETRY (Passages) ---
static void evaluate_passages(anya_shm_t *shm) {
    uint32_t clear_count = 0;
    // Scan the center of the Y-axis for empty voxels (0x00)
    for(int y = 0; y < VOXEL_DIM; y++) {
        if(shm->stage[VOXEL_DIM/2][y][VOXEL_DIM/2] == 0x00) clear_count++;
    }
    shm->resonance_gradient = (float)clear_count / VOXEL_DIM;
    if(shm->resonance_gradient > 0.9f) {
        snprintf(shm->exposure_desc, 256, "Amodal Resonance: Path Clear");
        shm->goal_direction[1] = 1; // Vector: Forward
    }
}

// --- SUB-AXIOM 2: KINETICS (Creatures) ---
static void evaluate_creatures(anya_shm_t *shm) {
    int found = 0;
    uint8_t *flat_stage = (uint8_t*)shm->stage;
    for(int i = 0; i < (VOXEL_DIM * VOXEL_DIM * VOXEL_DIM); i++) {
        if(flat_stage[i] == 0xAA) found++; // 0xAA is the creature signature
    }
    if(found > 0) {
        snprintf(shm->exposure_desc, 256, "Alert: %d Kinetic Entities Detected", found);
        shm->active_axiom_id = 0x12;
    }
}

// --- SUB-AXIOM 3: MECHANISMS (Gates) ---
static void evaluate_gates(anya_shm_t *shm) {
    // Check exit voxel for Gate signature 0x55
    if(shm->stage[VOXEL_DIM/2][VOXEL_DIM-1][VOXEL_DIM/2] == 0x55) {
        snprintf(shm->exposure_desc, 256, "Gate: Locked. Awaiting Axiom Resolve.");
        shm->goal_direction[1] = 0; // Halt movement
    }
}

// --- THE DISPATCH DEFINITION ---
static anya_axiom_t axiom_passages  = { .name = "Passage_Geo", .id = 0x11, .evaluate = evaluate_passages };
static anya_axiom_t axiom_creatures = { .name = "Entity_Kin", .id = 0x12, .evaluate = evaluate_creatures };
static anya_axiom_t axiom_gates     = { .name = "Gate_Mech",   .id = 0x13, .evaluate = evaluate_gates };

static anya_axiom_t *maze_sub_axioms[] = { &axiom_passages, &axiom_creatures, &axiom_gates };

// --- THE EXPORTED MASTER SYMBOL ---
// The Core loads this via dlsym(handle, "master_axiom")
anya_axiom_t master_axiom = {
    .name = "Passage_Maze_Universal",
    .id = 0x01,
    .evaluate = NULL, 
    .children = maze_sub_axioms,
    .child_count = 3
};
