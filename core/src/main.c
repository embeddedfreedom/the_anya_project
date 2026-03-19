/*
 * ANYA: Amodal Non-Neural Yield Architecture
 * Copyright (C) 2026 Diptopal Basu (embeddedfreedom)
 * License: GPL v2
 */


#include <stdio.h>
#include <stdlib.h>
#include <signal.h>
#include <dlfcn.h>
#include <time.h>
#include "../include/anya_core.h"

// Global context for the signal handler
static anya_context_t *g_ctx = NULL;

void handle_sigint(int sig) {
    printf("\n[ANYA] Signal received. Detaching from Matrix...\n");
    if (g_ctx) g_ctx->running = 0;
}

// Recursive Walker for the Axiom Tree
void execute_axiom_tree(anya_axiom_t *node, anya_shm_t *shm) {
    if (!node) return;
    if (node->evaluate) node->evaluate(shm);
    for (uint32_t i = 0; i < node->child_count; i++) {
        execute_axiom_tree(node->children[i], shm);
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <path_to_axiom.so>\n", argv[0]);
        return 1;
    }

    anya_context_t ctx = {0};
    g_ctx = &ctx;
    ctx.running = 1;

    // 1. Initialize Signal Handling
    signal(SIGINT, handle_sigint);

    // 2. Map 100MB SHM (GPL v2 Core)
    if (anya_init_shm(&ctx) != 0) return 1;

    // 3. Dynamic Load of the Master Axiom
    void *handle = dlopen(argv[1], RTLD_NOW);
    if (!handle) {
        fprintf(stderr, "[CORE ERROR] dlopen failed: %s\n", dlerror());
        return 1;
    }

    // Look for the exported 'master_axiom' symbol
    anya_axiom_t *master = (anya_axiom_t *)dlsym(handle, "master_axiom");
    if (!master) {
        fprintf(stderr, "[CORE ERROR] Symbol 'master_axiom' not found\n");
        dlclose(handle);
        return 1;
    }

    struct timespec ts = {0, 1000000}; // 1ms Heartbeat
    printf("[ANYA] Running: %s (ID: 0x%X)\n", master->name, master->id);

    while (ctx.running) {
        // Run the entire logic tree (Passage, Creatures, Gates)
        execute_axiom_tree(master, ctx.shm);
        
        ctx.shm->heartbeat_count++; // Update Sovereign clock
        nanosleep(&ts, NULL);
    }

    dlclose(handle);
    anya_cleanup(&ctx);
    return 0;
}
