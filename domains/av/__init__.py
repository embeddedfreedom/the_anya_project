"""Autonomous-vehicle reference profile (Section 18.4).

Classical AV on top of ANYA's five blocks:
- Reader: structured perception (bounding boxes, trajectories, traffic
  state) → vehicle/pedestrian/traffic_light objects with shape/movement/
  acceleration signatures.
- Actions: move, rotate, stop, mode_switch.
- Constraints: collision avoidance, speed limit, traffic light, lane.
- Modes: normal, cautious, emergency_stop.
- Fail-safe: controlled stop in current lane, hazard lights.
- No neural networks, no learned embeddings, no gradient training.
  Shape/movement/acceleration channels use classical Fourier/Hu-moment/
  finite-difference extraction from contours and trajectories.
"""

from domains.av.config import (
    PROFILE,
    AVProfile,
    make_book,
    make_world,
)
from domains.av.reader import AVReader

__all__ = [
    "PROFILE",
    "AVProfile",
    "AVReader",
    "make_book",
    "make_world",
]
