import json
import time
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional, Sequence, Tuple

import numpy as np


FailureMode = Optional[str]  # None | "timeout" | "placed_box_knocked"

# refinement of failure_mode
TERMINATION_VALUES = (
    "SUCCESS",
    "DISTURB_BY_BOX",
    "DISTURB_BY_ROBOT",
    "TIMEOUT_WEDGED",
    "TIMEOUT_SLOW",
)


@dataclass
class EpisodeRecord:
    """Fields that go to the JSONL row"""
    # identity
    episode: int
    seed: int
    tolerance: float
    n_boxes_total: int

    # outcome
    success: bool = False
    failure_mode: FailureMode = None
    termination: str = ""
    boxes_placed: int = 0

    # timing
    steps: int = 0
    wall_time_s: float = 0.0  # time to completion for success eps
    inference_latency_ms: list = field(default_factory=list)

    # best-of-N: per-replan spread of the guidance cost across candidates, and the
    # cost of the one actually executed. empty when plan_batch_size == 1
    plan_cost_std: list = field(default_factory=list)
    plan_cost_best: list = field(default_factory=list)

    # best-of-N: per-replan trajectory spread across the N candidates BEFORE selection,
    # in meters. std over the batch, averaged over horizon + xy
    plan_spread_m: list = field(default_factory=list)
    obj_spread_m: list = field(default_factory=list)
    # risk-aware best-of-N (K > 1): object spread WITHIN one robot plan, i.e. std over the
    # K object chains of a fixed tau_R, averaged over plans + horizon + xy. This is the
    # aleatoric part the reduction acts on -> if it is ~0, mean/CVaR cannot reorder plans.
    # obj_spread_m stays the BETWEEN-plan number (K averaged out first) so it stays
    # comparable to K=1 runs. empty when K == 1
    obj_spread_within_m: list = field(default_factory=list)

    # path / efficiency (online-computed)
    total_robot_dist: float = 0.0
    spl_per_box: list = field(default_factory=list)
    push_eff_per_box: list = field(default_factory=list)  # shows difference in push portion only

    # collisions
    wall_collisions_robot: int = 0
    wall_collisions_object: int = 0

    placement_order: list = field(default_factory=list)  # [(box_idx, goal_idx), ...]


class EvalRecorder:
    """
    One recorder per (model, tolerance) run for multi_box_test_env

    efficiency metrics (SPL, push-eff, transit-eff) are computed online by 
    the eval loop using the env's static_map + SPFA, then passed to end_episode as scalars
    
    Fallback: per-step box centroids + robot xy,
    static_map snapshots (one per subtask state), and per-episode goal / box
    initial positions are dumped per episode 
        - lets the offline post recompute efficiency metrics without 
        rerunning episodes if a bug is found in the online compute

    ! stats are done post exp by a separate script
    """

    FALLBACK_DIRNAME = "_offline_recompute_fallback"

    def __init__(self, out_dir, model_name: str, tolerance: float,
                 n_episodes: int, meta: Optional[dict] = None,
                 print_every: int = 10):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        tag = f"{model_name}_tol{tolerance:g}"
        self.run_tag = tag
        self.jsonl_path = self.out_dir / f"{tag}.jsonl"
        self.meta_path = self.out_dir / f"{tag}.meta.json"
        self.fallback_dir = self.out_dir / self.FALLBACK_DIRNAME / tag
        self.fallback_dir.mkdir(parents=True, exist_ok=True)

        full_meta = {
            "model_name": model_name,
            "tolerance": tolerance,
            "n_episodes": n_episodes,
            "started_at_iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "started_at_unix": time.time(),
            "fallback_dir": str(self.fallback_dir.relative_to(self.out_dir)),
            **(meta or {}),
        }
        self.meta_path.write_text(json.dumps(full_meta, indent=2))

        self.model_name = model_name
        self.tolerance = tolerance
        self.n_episodes = n_episodes
        self.print_every = print_every

        self._fh = open(self.jsonl_path, "a", buffering=1)  # line-buffered
        self._cur: Optional[EpisodeRecord] = None
        self._ep_t0: float = 0.0

        # just in case if issues -> accumulators for backups that reset per episode, written to npz at end
        self._box_centroids_per_step: list = []
        self._robot_xy_per_step: list = []
        self._static_map_snapshots: list = []
        # step indices at which each placement happened -> lets offline analyzer
        # chunk robot_xy_per_step into per-subtask segments for spl_per_box recompute
        self._placement_step_indices: list = []
        self._goal_positions_xy: Optional[np.ndarray] = None
        self._box_initial_positions_xy: Optional[np.ndarray] = None

    def start_episode(self, episode: int, seed: int, n_boxes_total: int,
                      goal_positions_xy: Optional[Sequence] = None,
                      box_initial_positions_xy: Optional[Sequence] = None,
                      initial_static_map: Optional[np.ndarray] = None):
        assert self._cur is None, "start_episode called before end_episode"
        self._cur = EpisodeRecord(
            episode=episode,
            seed=int(seed),
            tolerance=self.tolerance,
            n_boxes_total=int(n_boxes_total),
        )
        self._ep_t0 = time.perf_counter()

        # reset fallback accumulators
        self._box_centroids_per_step = []
        self._robot_xy_per_step = []
        self._static_map_snapshots = []
        self._placement_step_indices = []
        if initial_static_map is not None:
            self._static_map_snapshots.append(
                np.asarray(initial_static_map, dtype=np.uint8)
            )
        self._goal_positions_xy = (
            np.asarray(goal_positions_xy, dtype=np.float32)
            if goal_positions_xy is not None else None
        )
        self._box_initial_positions_xy = (
            np.asarray(box_initial_positions_xy, dtype=np.float32)
            if box_initial_positions_xy is not None else None
        )

    def log_inference_ms(self, dt_ms: float):
        self._cur.inference_latency_ms.append(float(dt_ms))

    def log_plan_cost(self, cost_std: float, cost_best: float):
        """Best-of-N only. Call once per replan that ranked > 1 candidate."""
        self._cur.plan_cost_std.append(float(cost_std))
        self._cur.plan_cost_best.append(float(cost_best))

    def log_plan_spread(self, plan_spread_m: float, obj_spread_m: float,
                        obj_spread_within_m: float = None):
        """Best-of-N only. Spread across the N candidates before selection, m."""
        self._cur.plan_spread_m.append(float(plan_spread_m))
        self._cur.obj_spread_m.append(float(obj_spread_m))
        if obj_spread_within_m is not None:
            self._cur.obj_spread_within_m.append(float(obj_spread_within_m))

    def log_step(self,
                 box_centroids: Sequence[Tuple[float, float]],
                 robot_xy: Tuple[float, float]):
        """
        Call once per env step. Goes to fallback npz only, not JSONL
        """
        self._box_centroids_per_step.append(
            np.asarray(box_centroids, dtype=np.float32)
        )
        self._robot_xy_per_step.append(
            np.asarray(robot_xy, dtype=np.float32)
        )

    def log_box_placement(self, static_map_after: np.ndarray):
        """
        Call after env.mark_box_placed -> snapshots occupancy state for that subtask
        AND records the step idx (length of robot_xy_per_step so far) so the
        offline analyzer can chunk the per-step trajectory into subtask segments.
        """
        self._static_map_snapshots.append(
            np.asarray(static_map_after, dtype=np.uint8)
        )
        self._placement_step_indices.append(len(self._robot_xy_per_step))

    def end_episode(self, *,
                    success: bool,
                    failure_mode: FailureMode,
                    steps: int,
                    total_robot_dist: float,
                    boxes_placed: int,
                    placement_order: Sequence[Tuple[int, int]],
                    spl_per_box: Sequence[float],
                    push_eff_per_box: Sequence[float],
                    wall_collisions_robot: int,
                    wall_collisions_object: int,
                    termination: str):
        r = self._cur
        assert r is not None, "end_episode called without start_episode"

        assert termination in TERMINATION_VALUES, (
            f"termination={termination!r} not in {TERMINATION_VALUES}"
        )

        r.success = bool(success)
        r.failure_mode = failure_mode
        r.termination = termination
        r.steps = int(steps)
        r.total_robot_dist = float(total_robot_dist)
        r.boxes_placed = int(boxes_placed)
        r.placement_order = [(int(b), int(g)) for b, g in placement_order]
        r.spl_per_box = [float(x) for x in spl_per_box]
        r.push_eff_per_box = [float(x) for x in push_eff_per_box]
        r.wall_collisions_robot = int(wall_collisions_robot)
        r.wall_collisions_object = int(wall_collisions_object)
        r.wall_time_s = time.perf_counter() - self._ep_t0

        row = asdict(r)
        row["boxes_placed_frac"] = (
            r.boxes_placed / r.n_boxes_total if r.n_boxes_total else 0.0
        )

        self._fh.write(json.dumps(row) + "\n")

        npz_path = self.fallback_dir / f"ep_{r.episode:04d}.npz"
        payload = {
            "episode": np.int32(r.episode),
            "seed": np.int64(r.seed),
            "tolerance": np.float32(r.tolerance),
            "placement_order": np.asarray(r.placement_order, dtype=np.int32),
        }
        if self._box_centroids_per_step:
            payload["box_centroids_per_step"] = np.stack(self._box_centroids_per_step)
        if self._robot_xy_per_step:
            payload["robot_xy_per_step"] = np.stack(self._robot_xy_per_step)
        if self._static_map_snapshots:
            payload["static_map_snapshots"] = np.stack(self._static_map_snapshots)
        if self._placement_step_indices:
            payload["placement_step_indices"] = np.asarray(
                self._placement_step_indices, dtype=np.int32
            )
        if self._goal_positions_xy is not None:
            payload["goal_positions_xy"] = self._goal_positions_xy
        if self._box_initial_positions_xy is not None:
            payload["box_initial_positions_xy"] = self._box_initial_positions_xy
        np.savez_compressed(npz_path, **payload)

        if (r.episode + 1) % self.print_every == 0:
            preview = {k: v for k, v in row.items()
                       if k != "inference_latency_ms"}
            print(json.dumps(preview))

        self._cur = None

    def close(self):
        if self._fh and not self._fh.closed:
            self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
