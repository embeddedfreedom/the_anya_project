/*
 * ANYA: Amodal Non-Neural Yield Architecture (Cross-Platform SHM)
 * Copyright (C) 2026 Diptopal Basu (embeddedfreedom)
 * License: GPL v2
 */

#ifndef ANYA_CORE_H
#define ANYA_CORE_H

#include "anya_shared_memory.h"

// Recursive Axiom Structure for Universal Logic
typedef void (*anya_logic_fn)(anya_shm_t *shm);

typedef struct anya_axiom {
    const char* name;
    uint32_t         id;
    anya_logic_fn    evaluate;      // Logic for this node
    struct anya_axiom **children;   // Sub-axioms
    uint32_t         child_count;
} anya_axiom_t;

typedef struct {
    anya_shm_t *shm;
    int shm_fd;
    volatile int running;           // Volatile for signal safety
    uint64_t frame_count;
} anya_context_t;

int  anya_init_shm(anya_context_t *ctx);
void anya_cleanup(anya_context_t *ctx);

#endif
