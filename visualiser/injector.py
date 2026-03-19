'''
 * ANYA: Passage Maze Axiom Implementation
 * Copyright (C) 2026 Diptopal Basu (embeddedfreedom)
 * License: MIT (Logic remains MIT, Core is GPL v2)
'''
#!/usr/bin/env python3
import mmap
import os
import struct
import time
import sys

# --- CONFIGURATION (Must match anya_shared_memory.h) ---
SHM_NAME = "/dev/shm/anya_matrix_0"
SHM_SIZE = 100 * 1024 * 1024
VOXEL_DIM = 16

# --- THE UNIVERSAL COLOR PALETTE ---
VOID      = 0x00  # Empty Space
WALL      = 0xFF  # Static Matter (High Resonance)
GATE      = 0x55  # Logical Barrier (Conditional)
CREATURE  = 0xAA  # Kinetic Entity (Active/Mobile)
GOAL      = 0x99  # Teleological Target (The Exit)

def paint_voxel(shm, x, y, z, color):
    """Calculates the 3D index and paints a single voxel color."""
    if 0 <= x < 16 and 0 <= y < 16 and 0 <= z < 16:
        idx = (x * VOXEL_DIM * VOXEL_DIM) + (y * VOXEL_DIM) + z
        shm[idx] = color

def inject_scene(shm):
    print(f"[WORLD] Clearing Stage to VOID...")
    shm[0:4096] = b'\x00' * 4096  # Wipe the 16x16x16 stage

    print(f"[WORLD] Painting Colored Passage Maze...")
    
    # 1. Paint Perimeter Walls (0xFF - Gray)
    for i in range(VOXEL_DIM):
        for j in range(VOXEL_DIM):
            paint_voxel(shm, i, 0, j, WALL)           # Floor
            paint_voxel(shm, 0, i, j, WALL)           # Left Wall
            paint_voxel(shm, VOXEL_DIM-1, i, j, WALL) # Right Wall

    # 2. Inject a Kinetic Entity (0xAA - Red) in the middle
    paint_voxel(shm, 8, 8, 4, CREATURE)

    # 3. Place the Logical Gate (0x55 - Blue) at the end of the corridor
    paint_voxel(shm, 8, 15, 8, GATE)

    # 4. Define the Teleological Goal (0x99 - Green) behind the gate
    paint_voxel(shm, 8, 15, 12, GOAL)

def monitor_cognition(shm):
    """
    Probes the 100MB matrix at specific offsets to read ANYA's internal state.
    Offsets based on anya_shm_t (4096 stage + 4096 scratchpad + 8 pad + 4 float + 4 id)
    """
    DESC_OFFSET = 8208    # exposure_desc[256]
    HB_OFFSET = 8472      # heartbeat_count (uint64)
    RES_OFFSET = 8200     # resonance_gradient (float)

    print("[PROBE] Connection established. Monitoring Heartbeat...")
    
    try:
        while True:
            # Read the Amodal Description
            shm.seek(DESC_OFFSET)
            desc = shm.read(256).decode('utf-8').strip('\x00')
            
            # Read the Vibration Resonance
            shm.seek(RES_OFFSET)
            res = struct.unpack('f', shm.read(4))[0]

            # Read the System Heartbeat
            shm.seek(HB_OFFSET)
            hb = struct.unpack('Q', shm.read(8))[0]

            sys.stdout.write(f"\rHB: {hb:08d} | Resonance: {res:.4f} | ANYA: {desc[:50]}... ")
            sys.stdout.flush()
            time.sleep(0.1)
            
    except KeyboardInterrupt:
        print("\n[PROBE] Detaching from Matrix.")

def main():
    if not os.path.exists(SHM_NAME):
        print(f"Error: {SHM_NAME} not found. Is the Core running?")
        return

    fd = os.open(SHM_NAME, os.O_RDWR)
    try:
        shm = mmap.mmap(fd, SHM_SIZE, access=mmap.ACCESS_WRITE)
        
        inject_scene(shm)
        monitor_cognition(shm)
        
    finally:
        os.close(fd)

if __name__ == "__main__":
    main()
