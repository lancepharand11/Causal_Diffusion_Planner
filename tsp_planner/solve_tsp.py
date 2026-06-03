"""
Run LKH on the planning graph and return the visit order.
"""

import shutil

from tsp_planner.create_graph import (
    END,
    START,
    build_planning_graph,
    graph_to_tsplib_atsp,
)
from tsp_planner.core import PlannerState


def solve_with_lkh(
    state: PlannerState,
    lkh_executable: str | None = None,
    max_trials: int = 1000,
    runs: int = 1,
) -> list[str]:
    """
    Build the planning graph, serialize to TSPLIB ATSP, and solve with LKH.

    Returns the tour as node names, rotated so it starts at "start" and ends
    at "end" (the closing edge end -> start is implicit).

    Requires the `lkh` Python package and an LKH binary on PATH (or pass
    `lkh_executable` explicitly).
    """
    import lkh  # local import so the rest of the package works without it


    binary = lkh_executable or shutil.which("lkh") or shutil.which("LKH")
    if binary is None:
        raise FileNotFoundError(
            "LKH binary not found. Install LKH and ensure it is on PATH, "
            "or pass lkh_executable=<path>."
        )

    g = build_planning_graph(state)
    tsplib_str, node_order = graph_to_tsplib_atsp(g)

    problem = lkh.LKHProblem.parse(tsplib_str)
    tours = lkh.solve(binary, problem=problem, max_trials=max_trials, runs=runs)
    if not tours:
        raise RuntimeError("LKH returned no tour.")

    # LKH tours are 1-indexed lists of vertex IDs.
    tour_names = [node_order[i - 1] for i in tours[0]]
    s = tour_names.index(START)
    rotated = tour_names[s:] + tour_names[:s]
    assert rotated[-1] == END, f"Expected tour to end at {END!r}, got {rotated[-1]!r}"
    return rotated
