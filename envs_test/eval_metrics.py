from dataclasses import dataclass
import numpy as np
from scipy.ndimage import distance_transform_edt
import spfa


@dataclass
class SubtaskSnapshot:
    """
    State captured at a subtask boundary (episode start or just after a placement)
    """
    step_idx: int  # len(robot_xy_per_step) at this snapshot moment
    robot_xy: np.ndarray  # (2,) world
    box_positions: np.ndarray  # (N_boxes, 2) world
    static_map: np.ndarray  # (H, W), 1 = obstacle, global map


def _snap_to_free(free, closest_free_idx, row, col):
    """
    If (row, col) is in obstacle, return nearest free pixel via the EDT index
    array
    """
    if free[row, col]:
        return row, col
    return int(closest_free_idx[0, row, col]), int(closest_free_idx[1, row, col])


def _spfa_m(static_map_uint8, src_xy, dst_xy,
                     env_width, env_height, ppm, world_to_px_fn,
                     closest_free_idx=None):
    """
    SPFA from src to dst in meters on a world-frame occupancy
    Src/dst pixels are clipped into the grid bounds and snapped to the nearest
    free pixel if they land on an obstacle
    
    args: 
        - closest_free_idx: optional precomputed EDT index array from
        distance_transform_edt()
    """
    free = (static_map_uint8 == 0)
    H, W = free.shape

    if closest_free_idx is None:
        _, closest_free_idx = distance_transform_edt(
            ~free, return_distances=True, return_indices=True
        )

    src_col, src_row = world_to_px_fn(src_xy[0], src_xy[1], env_width, env_height)
    dst_col, dst_row = world_to_px_fn(dst_xy[0], dst_xy[1], env_width, env_height)

    src_row = int(np.clip(src_row, 0, H - 1))
    src_col = int(np.clip(src_col, 0, W - 1))
    dst_row = int(np.clip(dst_row, 0, H - 1))
    dst_col = int(np.clip(dst_col, 0, W - 1))

    src_row, src_col = _snap_to_free(free, closest_free_idx, src_row, src_col)
    dst_row, dst_col = _snap_to_free(free, closest_free_idx, dst_row, dst_col)

    dists_px, _ = spfa.spfa(free, (src_row, src_col))
    d_px = float(dists_px[dst_row, dst_col])
    if d_px < 0:
        return float("inf")
    return d_px / ppm


def _path_length(xy_per_step):
    """
    Sum of consecutive Euclidean displacements over (T, 2) -> val in meters
    """
    if len(xy_per_step) < 2:
        return 0.0

    a = np.asarray(xy_per_step, dtype=np.float64)
    return float(np.linalg.norm(np.diff(a, axis=0), axis=1).sum())


def _push_path_length(robot_xy_slice, skill_slice):
    """
    Sum of robot deltas over steps where skill == PushBoxToGoal
    
    args:
        - robot_xy_slice: (T, 2)
        - skill_slice: length-T sequence of strings
    """
    if len(robot_xy_slice) < 2:
        return 0.0
    
    a = np.asarray(robot_xy_slice, dtype=np.float64)
    deltas = np.linalg.norm(np.diff(a, axis=0), axis=1)
    
    # a step's delta is "during push" if either endpoint had push skill
    # just using the destination step's skill
    push_mask = np.asarray(
        [s == "PushBoxToGoal" for s in skill_slice[1:]], dtype=bool
    )
    return float(deltas[push_mask].sum())


def compute_spl_and_push_eff(
    snapshots,
    placement_order,
    goal_positions_xy,
    robot_xy_per_step,
    skill_per_step,
    env_width, env_height, ppm, world_to_px_fn,
):
    """
    SPL and push-efficiency helpers for multi_box_test_env

    Per placed box i (in placement order):
        L_opt_transit_i = SPFA(prev_endpoint -> box_i_start) on occ at subtask i start
        L_opt_push_i = SPFA(box_i_start -> goal_i) on occ at subtask i start
        L_actual_robot_i = path length of robot xy during subtask i
        L_actual_robot_push_i = path length of robot xy during subtask i ONLY over
                                steps where env.current_skill == "PushBoxToGoal"
        spl_i = (L_opt_transit_i + L_opt_push_i) / max(..., L_actual_robot_i)
        push_eff_i = L_opt_push_i / max(L_opt_push_i, L_actual_robot_push_i)

    prev_endpoint = robot xy at the moment the subtask was assigned
        ! IMP: subtask replans don't move this
    
    returns:
        spl_per_box
        push_eff_per_box
        intermediates: dict of per-subtask scalars (L_opt_transit, L_opt_push, L_actual_robot, L_actual_robot_push) for debug
    """
    
    assert len(snapshots) == len(placement_order) + 1, (
        f"snapshots={len(snapshots)} vs placement_order={len(placement_order)}"
    )

    robot_xy_per_step = np.asarray(robot_xy_per_step, dtype=np.float64)
    goal_positions_xy = np.asarray(goal_positions_xy, dtype=np.float64)

    spl_per_box = []
    push_eff_per_box = []
    inter = {
        "L_opt_transit": [],
        "L_opt_push": [],
        "L_actual_robot": [],
        "L_actual_robot_push": [],
    }

    for i, (box_idx, goal_idx) in enumerate(placement_order):
        prev = snapshots[i]
        nxt = snapshots[i + 1]

        robot_start = prev.robot_xy
        box_start = prev.box_positions[box_idx]
        goal_xy = goal_positions_xy[goal_idx]
        occ = prev.static_map

        # precompute EDT once per subtask -> reused by both SPFA calls
        _, closest_free_idx = distance_transform_edt(
            occ != 0, return_distances=True, return_indices=True
        )

        L_opt_transit = _spfa_m(
            occ, robot_start, box_start,
            env_width, env_height, ppm, world_to_px_fn,
            closest_free_idx=closest_free_idx,
        )
        L_opt_push = _spfa_m(
            occ, box_start, goal_xy,
            env_width, env_height, ppm, world_to_px_fn,
            closest_free_idx=closest_free_idx,
        )
        L_opt = L_opt_transit + L_opt_push

        s0, s1 = prev.step_idx, nxt.step_idx
        robot_slice = robot_xy_per_step[s0:s1 + 1]
        skill_slice = skill_per_step[s0:s1 + 1]

        L_actual_robot = _path_length(robot_slice)
        L_actual_robot_push = _push_path_length(robot_slice, skill_slice)

        if not np.isfinite(L_opt):
            spl_per_box.append(float("nan"))
            push_eff_per_box.append(float("nan"))
        else:
            spl_per_box.append(L_opt / max(L_opt, L_actual_robot, 1e-9))
            push_eff_per_box.append(
                L_opt_push / max(L_opt_push, L_actual_robot_push, 1e-9)
            )

        inter["L_opt_transit"].append(L_opt_transit)
        inter["L_opt_push"].append(L_opt_push)
        inter["L_actual_robot"].append(L_actual_robot)
        inter["L_actual_robot_push"].append(L_actual_robot_push)

    return spl_per_box, push_eff_per_box, inter
