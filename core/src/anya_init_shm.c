/*
 * ANYA Core: Shared Memory Initializer
 * Copyright (C) 2026 Diptopal Basu (embeddedfreedom)
 * License: GPL v2
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include "../include/anya_core.h"
#include "../../common/include/anya_shared_memory.h"

anya_shm_t* anya_init_shm(const char* name) {
    int shm_fd;
    anya_shm_t *shm_ptr;

    // 1. Create or Open the Sovereign Memory Segment
    // O_CREAT: Create if doesn't exist | O_RDWR: Read/Write for Core
    shm_fd = shm_open(name, O_CREAT | O_RDWR, 0666);
    if (shm_fd == -1) {
        perror("[CORE ERROR] shm_open failed");
        return NULL;
    }

    // 2. Set the Size to exactly 100MB
    if (ftruncate(shm_fd, SHM_SIZE) == -1) {
        perror("[CORE ERROR] ftruncate failed");
        close(shm_fd);
        return NULL;
    }

    // 3. Map the segment into the Core's address space
    shm_ptr = mmap(NULL, SHM_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
    if (shm_ptr == MAP_FAILED) {
        perror("[CORE ERROR] mmap failed");
        close(shm_fd);
        return NULL;
    }

    // 4. Zero-Initialize the Matrix (Clear the Stage and Scratchpad)
    memset(shm_ptr, 0, SHM_SIZE);

    // 5. Initialize the System Heartbeat
    shm_ptr->heartbeat_count = 0;
    snprintf(shm_ptr->exposure_desc, 256, "ANYA Engine: Online. Waiting for Scene...");

    printf("[CORE] Shared Memory '%s' initialized at 100MB.\n", name);
    
    return shm_ptr;
}

void anya_cleanup_shm(const char* name, anya_shm_t* shm_ptr) {
    munmap(shm_ptr, SHM_SIZE);
    shm_unlink(name);
    printf("[CORE] Shared Memory unlinked. System Offline.\n");
}
