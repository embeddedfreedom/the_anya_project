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
"""Entry point for the scheduling sanity test.

Scenario 1: normal mode has no feasible candidate; recovery mode relaxes the
deadline and reassigns the at-risk job.

Scenario 2: recovery also has no feasible candidate; the fail-safe holds the
schedule unchanged.
"""

from core.book import ObjectBook
from core.copy import WorldState
from core.engine import EngineConfig, ThoughtEngine
from core.memory import MemorySystem
from domains.scheduling import PROFILE, make_book, make_world
from trace.log import candidate_action, print_trace


def show_recognition(world: WorldState, book: ObjectBook) -> None:
    print("Recognition (Block 1 -> Block 2):")
    for obj in world.objects.values():
        result = book.classify(obj)
        if result.concept is not None:
            print(
                f"  {obj.id:<8} concept={result.concept.name:<9} "
                f"confidence={result.confidence:.2f}"
            )
        else:
            print(f"  {obj.id:<8} status={result.status}")
    print()


def print_schedule(world: WorldState) -> None:
    print("Schedule:")
    for obj in world.objects.values():
        state = obj.domain_state
        if obj.class_name != "job":
            continue
        status = state.get("status", "scheduled")
        finish = state["start"] + state["duration"]
        print(
            f"  {obj.id:<8} {state['resource']}  "
            f"t={state['start']}..{finish}  deadline t={state['deadline']}  "
            f"status={status}"
        )


def run_decision(
    world: WorldState, trace_id: str
) -> tuple[dict, MemorySystem]:
    memory = MemorySystem()
    engine = ThoughtEngine(
        PROFILE, memory, EngineConfig(horizon=2, max_projections=100)
    )
    trace = engine.decide(world, PROFILE, trace_id=trace_id)
    return trace, memory


def main() -> None:
    print("=" * 78)
    print("ANYA sanity test: scheduling domain")
    print("=" * 78)
    print()

    world = make_world()
    book = make_book()
    show_recognition(world, book)

    trace, _memory = run_decision(world, "trace_scenario_1")
    print_trace(trace)

    selected_id = trace.get("selected")
    if selected_id:
        selected = next(
            (
                c
                for c in trace.get("candidates", [])
                if c.get("action_id") == selected_id
            ),
            None,
        )
        if selected is not None:
            PROFILE.apply_candidate(world, candidate_action(selected))
        if trace.get("final_mode") != world.mode:
            world.mode = trace["final_mode"]
        print()
        print_schedule(world)

    print()
    print("=" * 78)
    print("Scenario 2: recovery has no feasible candidate -> fail-safe")
    print("=" * 78)
    print()

    world2 = make_world({"R1": 7, "R2": 7})
    show_recognition(world2, book)
    trace2, _memory2 = run_decision(world2, "trace_scenario_2")
    print_trace(trace2)
    print()
    print_schedule(world2)


if __name__ == "__main__":
    main()
