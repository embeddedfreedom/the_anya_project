# ANYA: Amodal Networked Yield Architecture

**A High-Fidelity 3D-FFT Resonance Engine & Control Suite**

*Senior Embedded Architect | Bangalore, India*

This project uses a split-licensing model to protect the core engine while allowing modular logic:

- **GPL v2**: Applies to all files within `/core` and `/common`. (See `LICENSE.GPL`)

- **MIT**: Applies to all files within `/axioms`, `/scenes`, and `/visualiser`. (See `LICENSE.MIT`)

**Copyright (C) 2026 Diptopal Basu (embeddedfreedom)**

---

## 1. Project Philosophy

ANYA is a paradigm shift in AI and control systems. Unlike traditional neural networks, ANYA operates on a **Sovereign 100MB Shared Memory Matrix**, using a **3D-FFT Resonance Engine** to interpret spatial voxels as frequency vibrations. This allows for a "Self-Healing Absolute Timeline" and "Lockstep Architecture" at 1kHz/20kHz timing loops.

## 2. Structural Architecture

The project is split into three distinct legal and functional zones:

- **CORE (GPL v2)**: The Engine. Handles SHM allocation, 3D-FFT Vibration, and the 1kHz heartbeat.

- **COMMON (GPL v2)**: The Interface. Shared headers (`anya_shm_t`, `anya_axiom_t`) that define the contract between Core and Logic.

- **AXIOMS (MIT)**: The Logic. Pluggable shared objects (`.so`) that define the "Laws" of the current reality (e.g., Passage Maze, Furuta Pendulum).

## 3. Directory Tree

```
.
├── core/                # The Heart (GPL v2)
│   ├── src/             # main.c, anya_resonance.c (FFT), anya_init_shm.c
│   └── include/         # anya_core.h
├── axioms/              # The Mind (MIT)
│   └── passage_maze/    # Logic for 3D maze navigation
├── common/              # The Contract (GPL v2)
│   └── include/         # anya_shared_memory.h, anya_types.h
├── tools/               # The Hands (MIT)
│   ├── injector.py      # Scene Generation & Cognitive Probe
│   └── spectator.py     # Real-time OpenGL 3D Visualizer
├── bin/                 # Compiled Binaries (anya_core, *.so)
└── Makefile             # Root Orchestration
```

---

This layout solidifies the "Sovereign" nature of the project. By separating the **Heart** (Core) from the **Mind** (Axioms), you've ensured that the high-speed physics and memory management stay protected while the logic remains modular.

Would you like me to now generate the **`Makefile`** that orchestrates the building of both the GPL Core and the MIT Axioms into the `bin/` directory?

ANYA perceives the world through a **State-Encoded Matrix**:

- `0x00`: VOID (Empty Space)

- `0xFF`: WALL (Static Matter / High Impedance)

- `0xAA`: CREATURE (Kinetic Entity / Active Resonance)

- `0x55`: GATE (Logical Barrier / Conditional)

- `0x99`: GOAL (Teleological Target)

## 4. Quick Start (Ryzen/ARM)

1. **Build**: Run `make` from the root directory to compile the Core and Axioms.

2. **Initialize**: Start the Core: `./bin/anya_core ./bin/passage_logic.so`

3. **Visualize**: Run the spectator: `python3 tools/spectator.py`

4. **Inject**: Populate the reality: `python3 tools/injector.py`

## 5. Licensing

- The **Core Engine** and **Shared Definitions** are licensed under **GPL v2**.

- The **Axioms**, **Tools**, and **Simulators** are licensed under **MIT**.
