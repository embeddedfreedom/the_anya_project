"""Entry point for the scheduling sanity test.

Scenario 1: normal mode has no feasible candidate; recovery mode relaxes the
deadline and reassigns the at-risk job.

Scenario 2: recovery also has no feasible candidate; the fail-safe holds the
schedule unchanged.
"""

from core.book import ObjectBook
from core.copy import WorldState
from core.engine import decide
from domains.scheduling import PROFILE, make_book, make_world
from trace.log import print_trace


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


def main() -> None:
    print("=" * 78)
    print("ANYA sanity test: scheduling domain")
    print("=" * 78)
    print()

    world = make_world()
    book = make_book()
    show_recognition(world, book)

    trace = decide(world, PROFILE, trace_id="trace_scenario_1")
    print_trace(trace)

    if trace.get("selected"):
        PROFILE.apply_candidate(world, trace["selected"])
        if trace["final_mode"] != world.mode:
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
    trace2 = decide(world2, PROFILE, trace_id="trace_scenario_2")
    print_trace(trace2)
    print()
    print_schedule(world2)


if __name__ == "__main__":
    main()
