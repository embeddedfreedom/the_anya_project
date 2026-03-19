/*
 * ANYA Project: Shared Definitions
 * Copyright (C) 2026 Diptopal Basu (embeddedfreedom)
 * * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; version 2 of the License.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 */

#ifndef ANYA_SHARED_MEMORY_H
#define ANYA_SHARED_MEMORY_H

#include <stdint.h>

#define VOXEL_DIM 16
#define SHM_NAME "/anya_matrix_0"
#define SHM_SIZE (100 * 1024 * 1024) 

typedef struct {
    // --- STAGE 0: INPUT (4096 bytes) ---
    uint8_t stage[VOXEL_DIM][VOXEL_DIM][VOXEL_DIM];
    
    // --- STAGE 1: IMAGINATION / SCRATCHPAD (4096 bytes) ---
    uint8_t scratchpad[VOXEL_DIM][VOXEL_DIM][VOXEL_DIM];
    
    // --- ALIGNMENT PADDING (8-byte boundary) ---
    uint8_t  _reserved_pad0[8]; 

    // --- AMODAL OUTPUTS ---
    float    resonance_gradient;   
    uint32_t active_axiom_id;      
    char     exposure_desc[256];   
    
    // --- TELEOLOGICAL VECTOR ---
    int8_t   goal_direction[3];    
    uint8_t  _reserved_pad1[5];    
    
    // --- SYSTEM HEARTBEAT ---
    uint64_t heartbeat_count;      
    
} anya_shm_t;

#endif
