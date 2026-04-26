from dataclasses import dataclass, field
from typing import Optional

import numpy as np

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
