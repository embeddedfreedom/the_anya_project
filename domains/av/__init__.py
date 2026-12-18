# Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""Autonomous-vehicle reference profile (Section 18.4).

Classical AV on top of ANYA's five blocks:
- Reader: structured perception (bounding boxes, trajectories, traffic
  state) → vehicle/pedestrian/traffic_light objects with shape/movement/
  acceleration signatures.
- Actions: move, rotate, stop, mode_switch.
- Constraints: collision avoidance, speed limit, traffic light, comfort.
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
