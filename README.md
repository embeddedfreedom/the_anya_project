# ANYA: Amodal Networked Yield Architecture

**A High-Fidelity 3D-FFT Resonance Engine**

*Senior Embedded Architect | Bangalore, India*

This project uses a split-licensing model to protect the core engine while allowing modular logic:

- **GPL v2**: Applies to all files within `/core` and `/common`. (See `LICENSE.GPL`)

- **MIT**: Applies to all files within `/axioms`, `/scenes`, and `/visualiser`. (See `LICENSE.MIT`)

**Copyright (C) 2026 Diptopal Basu (embeddedfreedom)**

---

## 1. Project Philosophy

**ANYA** represents a fundamental departure from probabilistic, transformer-based AI. Rather than relying on massive, opaque neural weights and statistical "next-token" guessing, ANYA is a **Sovereign Deterministic Engine**. She operates on the principle of **Axiomatic Resonance**, where intelligence is a byproduct of high-fidelity signal processing and geometric integrity within a strictly defined physical state.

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

## 4. Technical Foundations

#### 1. The Sovereign Memory Matrix

At the core of the architecture is a **100MB Shared Memory (SHM) Matrix**. This is not a "hidden state" but a literal, addressable volumetric map. Every entity—be it a Chess piece, a Go stone, or a behavioral frequency—is represented as a **Voxel Cluster**. This ensures that the agent's world is rooted in **Substance** and **Spatial Fact**, eliminating the "hallucination" inherent in stateless models.

#### 2. 3D-FFT Resonance Engine

Cognition in ANYA is achieved through **Spectral Analysis**. By executing a **3D Fast Fourier Transform (FFT)** across the Voxel Stage, the system interprets spatial arrangements as **Frequency Vibrations**.

- **Strategic Tension:** Represented as constructive or destructive interference within the 3D field.

- **Axiomatic Matching:** The system seeks "Harmonic Alignment" between the live stage and the **Axiom Bank**—a Content-Addressable Memory (CAM) containing the "Laws" of the environment.

#### 3. The Scratchpad: Simulated Verification

To ensure **Operational Sovereignty**, ANYA utilizes an isolated **Scratchpad Buffer**. Before committing to a transformation in the primary Matrix, the agent performs "Spectral Jittering"—simulating potential actions to observe their resonant yield. An action is only executed if it satisfies the **Axiomatic Constraints** defined by the Human Trainer, ensuring every move is mathematically validated.

#### 4. Active Inquiry & Axiomatic Expansion

Unlike "Black Box" models that provide a high-probability guess when faced with unknown data, ANYA features an **Active Inquiry Loop**. When the 3D-FFT yields a "Zero-Resonance" signature (an unknown object or state), the system enters a **Cognitive Stasis** and queries the Human Trainer for a definition.

- The Trainer provides the **Metadata/Axiom**.

- The system appends this new signature to its **100MB CAM**.

- The agent's cognition is expanded permanently and deterministically, without the need for retraining.

#### 5. The Paradigm Shift

ANYA is engineered for environments where **Determinism** is non-negotiable. By moving the "Switch" of intelligence exclusively into the **Axiom Layer**, the architect maintains absolute control over the system's logic. It is not a machine that *simulates* a game or a behavior; it is a machine that **becomes the physics** of the domain it inhabits.

## 4. Quick Start (Ryzen/ARM)

1. **Build**: Run `make` from the root directory to compile the Core and Axioms.

2. **Initialize**: Start the Core: `./bin/anya_core ./bin/passage_logic.so`

3. **Visualize**: Run the spectator: `python3 tools/spectator.py`

4. **Inject**: Populate the reality: `python3 tools/injector.py`

## 5. Licensing

- The **Core Engine** and **Shared Definitions** are licensed under **GPL v2**.

- The **Axioms**, **Tools**, and **Simulators** are licensed under **MIT**.
