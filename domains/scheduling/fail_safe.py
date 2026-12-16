"""Fail-safe hook for scheduling: freeze the schedule and report."""

from typing import Any

from core.copy import WorldState


def freeze_schedule(world: WorldState) -> dict[str, Any]:
    return {
        "invoked": True,
        "hook": "freeze_schedule",
        "result": "schedule_frozen",
        "message": "freeze the schedule and report the unmet hard constraint",
    }
