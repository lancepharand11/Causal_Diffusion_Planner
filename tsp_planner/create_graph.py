"""
Build the directed planning graph and serialize it as a TSPLIB ATSP problem.

Graph structure (n boxes, m goals):
    nodes: "start", box_0..box_{n-1}, goal_0..goal_{m-1}, "end"
    edges:
        start -> box_i           (Euclidean)
        box_i -> goal_j          (Euclidean)
        goal_j -> box_i          (Euclidean)
        goal_j -> end            (0)
        end -> start             (0)
No box<->box, no goal<->goal, no start->goal, no box->end. The TSP tour on
this graph is forced to alternate box, goal, box, goal, ... ending at end.
"""

from io import StringIO

import networkx as nx
import numpy as np

from tsp_planner.core import PlannerState

START = "start"
END = "end"

def _euclid(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def build_planning_graph(state: PlannerState) -> nx.DiGraph:
    g = nx.DiGraph()

    g.add_node(START, kind="start", pos=state.robot_position)
    for box in state.boxes:
        g.add_node(box.name, kind="box", pos=box.position)
    for goal in state.goals:
        g.add_node(goal.name, kind="goal", pos=goal.position)
    g.add_node(END, kind="end", pos=np.zeros(2))

    for box in state.boxes:
        g.add_edge(START, box.name, weight=_euclid(state.robot_position, box.position))

    for box in state.boxes:
        for goal in state.goals:
            d = _euclid(box.position, goal.position)
            g.add_edge(box.name, goal.name, weight=d)
            g.add_edge(goal.name, box.name, weight=d)

    for goal in state.goals:
        g.add_edge(goal.name, END, weight=0.0)

    g.add_edge(END, START, weight=0.0)

    return g


def graph_to_tsplib_atsp(
    graph: nx.DiGraph,
    name: str = "planner",
    scale: float = 1000.0,
    missing_weight: int = 10**6,
) -> tuple[str, list[str]]:
    """
    Serialize the directed graph as a TSPLIB ATSP problem string.

    Vertex ordering: start, box_0..box_{n-1}, goal_0..goal_{m-1}, end.
    Missing edges and self-loops get `missing_weight`. Real edge weights are
    `int(round(d * scale))`.

    Returns:
        tsplib_text: full TSPLIB-formatted string
        node_order: node names indexed by their TSPLIB position (0-indexed
            internally; add 1 for the 1-indexed TSPLIB tour entries the
            solver returns).
    """
    boxes = sorted(n for n, d in graph.nodes(data=True) if d["kind"] == "box")
    goals = sorted(n for n, d in graph.nodes(data=True) if d["kind"] == "goal")
    node_order = [START] + boxes + goals + [END]
    n = len(node_order)
    idx = {name_: i for i, name_ in enumerate(node_order)}

    matrix = np.full((n, n), missing_weight, dtype=np.int64)
    for u, v, data in graph.edges(data=True):
        matrix[idx[u], idx[v]] = int(round(data["weight"] * scale))
    # LKH ATSP requires 0 on the diagonal; non-zero entries trigger SIGABRT
    np.fill_diagonal(matrix, 0)

    buf = StringIO()
    buf.write(f"NAME : {name}\n")
    buf.write("TYPE : ATSP\n")
    buf.write(f"DIMENSION : {n}\n")
    buf.write("EDGE_WEIGHT_TYPE : EXPLICIT\n")
    buf.write("EDGE_WEIGHT_FORMAT : FULL_MATRIX\n")
    buf.write("EDGE_WEIGHT_SECTION\n")
    for row in matrix:
        buf.write(" ".join(str(int(w)) for w in row))
        buf.write("\n")
    buf.write("EOF\n")

    return buf.getvalue(), node_order
