'''
 * ANYA: Passage Maze Axiom Implementation
 * Copyright (C) 2026 Diptopal Basu (embeddedfreedom)
 * License: MIT (Logic remains MIT, Core is GPL v2)
'''

import mmap
import os
import struct
import time

SHM_NAME = "/dev/shm/anya_matrix_0"
VOXEL_DIM = 16

def inject_scene():
    # 1. Open the Sovereign Matrix
    fd = os.open(SHM_NAME, os.O_RDWR)
    # Map the first 4096 bytes (the 'stage')
    shm = mmap.mmap(fd, 100 * 1024 * 1024, access=mmap.ACCESS_WRITE)

    print("[PROBE] Injecting Passage Maze Scene...")

    # 2. Clear the stage (Empty Space)
    shm[0:4096] = b'\x00' * 4096

    # 3. Create a "Wall" at the edges (0xFF)
    for x in range(VOXEL_DIM):
        for z in range(VOXEL_DIM):
            # Write a wall at the left/right boundaries
            idx = (x * VOXEL_DIM * VOXEL_DIM) + (0 * VOXEL_DIM) + z
            shm[idx] = 0xFF

    # 4. Place a "Gate" at the exit (0x55)
    # Center-Y, Far-Z
    gate_idx = (8 * VOXEL_DIM * VOXEL_DIM) + (15 * VOXEL_DIM) + 8
    shm[gate_idx] = 0x55

    print("[PROBE] Scene Live. Monitoring ANYA's Response...")

    try:
        while True:
            # Read the Amodal Yield from the Matrix
            # (Offset 8208 is where exposure_desc starts in your aligned struct)
            shm.seek(8208)
            desc = shm.read(256).decode('utf-8').strip('\x00')
            
            shm.seek(8472) # Offset for heartbeat_count
            hb = struct.unpack('Q', shm.read(8))[0]

            print(f"HB: {hb} | ANYA Says: {desc}", end='\r')
            time.sleep(0.1)
    except KeyboardInterrupt:
        shm.close()
        os.close(fd)

if __name__ == "__main__":
    inject_scene()
