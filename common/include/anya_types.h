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

#ifndef ANYA_TYPES_H
#define ANYA_TYPES_H

#include <stdint.h>
#include "anya_shared_memory.h"

/* * ANYA_AXIOM_T: The Universal Portal Structure
 * This is the 'Contract' between the Core and the Logic.
 */
typedef struct anya_axiom_s {
    const char *name;           // The human-readable name (e.g., "Passage_Geo")
    uint8_t id;                 // The unique HEX ID (e.g., 0x11)
    
    // The Law: A pointer to the math function in passage_logic.c
    void (*evaluate)(anya_shm_t *shm);

    // Recursive Tree: Allowing Axioms to have "Sub-Axioms"
    struct anya_axiom_s *children;
    uint8_t child_count;
} anya_axiom_t;

#endif // ANYA_TYPES_H
