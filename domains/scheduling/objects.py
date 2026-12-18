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
"""Scheduling object classes and object construction."""

from typing import Any

from core.book import Concept
from core.object import Object

JOB_ACTIONS = ["move", "stop"]
RESOURCE_ACTIONS: list[str] = []

OBJECT_CLASSES = [
    Concept(
        name="job",
        source="human_taught",
        class_type="object",
        allowed_actions=list(JOB_ACTIONS),
    ),
    Concept(
        name="resource",
        source="human_taught",
        class_type="object",
        allowed_actions=list(RESOURCE_ACTIONS),
    ),
]


def make_job_object(job: dict[str, Any]) -> Object:
    return Object(
        id=job["id"],
        class_name="job",
        domain_state={**job},
        actions_allowed=list(JOB_ACTIONS),
    )


def make_resource_object(resource_id: str) -> Object:
    return Object(
        id=resource_id,
        class_name="resource",
        domain_state={"name": resource_id},
        actions_allowed=list(RESOURCE_ACTIONS),
    )


def build_objects(
    jobs: list[dict[str, Any]], resources: list[str]
) -> dict[str, Object]:
    objects: dict[str, Object] = {}
    for job in jobs:
        obj = make_job_object(job)
        objects[obj.id] = obj
    for resource_id in resources:
        obj = make_resource_object(resource_id)
        objects[obj.id] = obj
    return objects
