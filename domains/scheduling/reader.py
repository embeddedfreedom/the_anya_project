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
"""Block 1 reader plugin for the scheduling domain (Section 18.6).

A job table becomes job objects; resources become passive objects. No vision,
no geometry.
"""

from typing import Any

from core.reader import PerceptionPlugin, PerceptionResult
from domains.scheduling.objects import build_objects

# Scenario:
#   R1 is available only until t=7.
#   R2 is available until t=12.
#   job_A currently runs on R1 from 7 to 11 and misses its deadline of 10.
#   Every alternative is either a resource conflict, a resource-availability
#   violation, or a deadline miss. Normal mode therefore has no feasible move.
#   Recovery mode relaxes the deadline to a soft constraint.
DEFAULT_JOB_TABLE: list[dict[str, Any]] = [
    {
        "id": "job_A",
        "resource": "R1",
        "start": 7,
        "duration": 4,
        "deadline": 10,
        "dependencies": [],
        "priority": 1,
    },
    {
        "id": "job_B",
        "resource": "R1",
        "start": 2,
        "duration": 3,
        "deadline": 9,
        "dependencies": [],
        "priority": 2,
    },
    {
        "id": "job_C",
        "resource": "R2",
        "start": 0,
        "duration": 2,
        "deadline": 12,
        "dependencies": [],
        "priority": 1,
    },
    {
        "id": "job_D",
        "resource": "R2",
        "start": 4,
        "duration": 3,
        "deadline": 8,
        "dependencies": [],
        "priority": 3,
    },
    {
        "id": "job_E",
        "resource": "R1",
        "start": 5,
        "duration": 2,
        "deadline": 15,
        "dependencies": [],
        "priority": 1,
    },
]

DEFAULT_RESOURCES = ["R1", "R2"]


class SchedulingReader(PerceptionPlugin):
    name = "scheduling_table_reader"
    version = "0.1"
    modalities = ["structured"]
    supported_domains = ["scheduling"]

    def read(self, raw_input: Any, context: dict[str, Any]) -> PerceptionResult:
        jobs = raw_input if raw_input is not None else DEFAULT_JOB_TABLE
        resources = context.get("resources", DEFAULT_RESOURCES)
        try:
            objects = build_objects(jobs, resources)
        except Exception as exc:  # plugin failures degrade the frame (Section 5.1)
            return PerceptionResult(
                frame_id="frame_0",
                timestamp=0.0,
                objects=[],
                degraded=True,
                errors=[str(exc)],
            )
        return PerceptionResult(
            frame_id="frame_0",
            timestamp=0.0,
            objects=list(objects.values()),
            degraded=False,
            errors=[],
        )
