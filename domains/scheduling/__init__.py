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
"""Scheduling domain profile (Section 18.6)."""

from domains.scheduling.config import (
    PROFILE,
    SchedulingProfile,
    make_book,
    make_world,
)
from domains.scheduling.reader import SchedulingReader

__all__ = [
    "PROFILE",
    "SchedulingProfile",
    "SchedulingReader",
    "make_book",
    "make_world",
]
