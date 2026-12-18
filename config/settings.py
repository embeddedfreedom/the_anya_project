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
"""Framework-wide defaults.

Domain-specific weights, thresholds, and mode graphs live in each domain's
``config.py``.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    trace_format: str = "text"
    abandonment_threshold: float = 0.8
    projection_horizon: int = 2
    beam_width: int = 4


DEFAULT_SETTINGS = Settings()
