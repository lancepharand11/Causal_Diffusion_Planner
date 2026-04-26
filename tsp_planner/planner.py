"""
The TSP high-level planner.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

import skills.types
from gtsp_planner.solve_tsp import solve_with_lkh


@dataclass
class BoxState:
    name: str           # e.g. "box_0"
    position: np.ndarray  # (2,)
    angle: float
    in_contact_with_robot: bool


@dataclass
class GoalState:
    name: str           # e.g. "goal_0"
    position: np.ndarray  # (2,)
    dims: tuple[float, float]


@dataclass
class PlannerState:
    robot_position: np.ndarray  # (2,)
    robot_angle: float
    boxes: list[BoxState] = field(default_factory=list)
    goals: list[GoalState] = field(default_factory=list)
    occupancy_map: Optional[np.ndarray] = None


class GTSPPlanner:
    """High-level planner: snapshot -> GTSP graph -> ordered visit sequence."""

    def __init__(self):
        self.state: Optional[PlannerState] = None

    def snapshot(
        self,
        world_state: dict,
        attribute_dict: dict,
        occupancy_map: Optional[np.ndarray] = None,
    ) -> PlannerState:
        """
        Build a PlannerState from the env's public observation surface.

        args:
            world_state: dict from env.reset()/step(). Has "robot" and per-object
                entries with 'position', 'angle', etc.
            attribute_dict: env.attribute_dict. Goals are entries whose 'type'
                is RegionType (they're not in world_state since they have no body).
            occupancy_map: optional 2D array to attach for graph construction.
        """
        robot = world_state["robot"]
        robot_pos = np.array([robot["position"][0], robot["position"][1]], dtype=float)
        robot_angle = float(robot["angle"])

        boxes: list[BoxState] = []
        for name, attrs in attribute_dict.items():
            if attrs.get("type") is not skills.types.BoxType:
                continue
            ws = world_state.get(name)
            if ws is None:
                continue
            boxes.append(BoxState(
                name=name,
                position=np.array([ws["position"][0], ws["position"][1]], dtype=float),
                angle=float(ws["angle"]),
                in_contact_with_robot=bool(ws.get("in_contact_with_robot", False)),
            ))

        goals: list[GoalState] = []
        for name, attrs in attribute_dict.items():
            if attrs.get("type") is not skills.types.RegionType:
                continue
            loc = attrs["centroid_location"]
            goals.append(GoalState(
                name=name,
                position=np.array([loc[0], loc[1]], dtype=float),
                dims=tuple(attrs["dims"]),
            ))

        self.state = PlannerState(
            robot_position=robot_pos,
            robot_angle=robot_angle,
            boxes=boxes,
            goals=goals,
            occupancy_map=occupancy_map,
        )
        return self.state

    def solve(self) -> list[str]:
        """Build the GTSP graph from self.state and return an ordered box visit sequence."""
        
        tour = solve_with_lkh(self.state)
        print(tour)
