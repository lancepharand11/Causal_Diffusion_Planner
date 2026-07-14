from __future__ import annotations

import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.storage.native import get_assets_root_path
from scene import arena, objects, robot
from isaacsim.core.utils.stage import get_current_stage
from task_logic import generate_goal_slots, sample_box_positions, sample_robot_pose

import random
import numpy as np
from geometry_msgs.msg import Point
import skills.types
from task_logic import (
    generate_goal_slots, sample_box_positions, sample_robot_pose,
    greedy_next_assignment, tsp_next_assignment,
    classify_skill, check_box_placed, check_placed_box_integrity,
)


class BoxPushIsaacEnv:
    VALID_STRATEGIES = {"greedy", "tsp"}

    def __init__(self, world, cfg, assignment_strategy="tsp"):
        self.stage = get_current_stage()
        self.world = world 
        self.cfg = cfg 
        self.robot = None
        self.episode_idx = -1
        self.decal_paths = []
        self.box_handles = []
        self.attribute_dict = None
        
        arena.build_ground(self.stage, self.world, self.cfg)
        arena.build_walls(self.stage, self.world, self.cfg)
        
        if not assignment_strategy in self.VALID_STRATEGIES:
            raise ValueError("Invalid subtask assignment strategy")
        
        self.assign_strat = assignment_strategy

    def reset(self, seed=None):
        # self.world.clear()
        
        objects.clear_boxes(self.world, self.box_handles)
        if self.decal_paths:
            arena.clear_goal_decals(self.stage, self.decal_paths)
        arena.clear_static_obstacle(self.world)

        # self.stage.Reload()
        
        self.episode_idx += 1
        
        if seed is not None: 
            random.seed(seed)
            np.random.seed(seed)
        
        _, obs_bounds = arena.build_static_obstacle(self.stage, self.world, self.cfg)
        self._static_obs_bounds = obs_bounds
        self.has_static_obstacle = obs_bounds is not None
        
        self.placed_boxes = set()
        self.placed_box_poses = {}  # idx -> pose 
        
        self.assignments = {}
        self.current_box_idx = None 
        self.current_goal_idx = None
        self._highlighted_goal = None
        self._highlighted_box = None
        self.current_skill = None
        self.skipped_boxes = set()
        
        self._tour_cache = [None]
        self.step_count = 0
        self.buffer_countdown = -1
        
        self.episode_done = False 
        self.episode_discard = False 
        
        self.goal_slots = generate_goal_slots(self.cfg, self.cfg["box"]["size"], obs_bounds)
        self.decal_paths = arena.build_goal_decals(self.stage, self.goal_slots, self.cfg)
        
        start = sample_robot_pose(self.cfg, self.goal_slots, obs_bounds)
        
        if self.robot is None:
            self.robot = robot.BurgerRobot(self.stage, self.world, self.cfg)
            self.robot.load(start)
            
        self.robot.set_pose(*start)
        
        self.box_poses = sample_box_positions(
            len(self.goal_slots), self.cfg, self.goal_slots, start[:2], self._static_obs_bounds
        )
        self.box_handles = objects.spawn_boxes(self.stage, self.world, self.box_poses, self.cfg)
        self._build_attribute_dict()   # needed by the TSP snapshot in _update_task
        self._update_task()
        return self.build_episode_metadata()

    def _freeze_placed_boxes(self):
        for idx in self.placed_boxes:
            self.box_handles[idx].freeze()

    def tick(self):
        """
        Call once per render step AFTER world.step()
        Updates GT labels
        """
        self.step_count += 1
        self._freeze_placed_boxes()
        
        if not self.episode_discard and self.placed_boxes:
            self._check_placed_box_integrity()
            
        if not self.episode_discard and not self.episode_done:
            if self._check_box_placed():
                if len(self.placed_boxes) == len(self.goal_slots):
                    print("\n *** ALL boxes placed ***")
                    self.episode_done = True
                    self.buffer_countdown = self.cfg["buffer_frames_after_done"]

            if not self.episode_done:
                self._update_task()

        self._highlight_current_goal()
        self._highlight_current_box()
                
        term = False 
        if self.buffer_countdown > 0:
            self.buffer_countdown -= 1
            if self.buffer_countdown == 0:
                term = True 
                
        info = {
            "step": self.step_count,
            "skill": self.current_skill, 
            "current_box": self.current_box_idx,
            "current_goal": self.current_goal_idx,
            "placed_boxes": list(self.placed_boxes),
            "episode_discard": self.episode_discard,
            "all_placed": self.episode_done,
            "buffer_countdown": self.buffer_countdown
        }
        return term, info   

    def _compute_next_assignment(self):
        robot_xy = self.robot.get_pose()[:2]
        box_positions = [box.get_pose()[:2] for box in self.box_handles]
        
        if self.assign_strat == "tsp":
            return tsp_next_assignment(
                self.get_world_state(), self.attribute_dict, robot_xy,
                box_positions, self.goal_slots, self.placed_boxes,
                self.skipped_boxes, self.assignments, self._tour_cache
            )
        
        return greedy_next_assignment(robot_xy, box_positions, self.goal_slots, self.placed_boxes,
                                      self.skipped_boxes, self.assignments)

    def _update_task(self):
        if self.current_box_idx is None or self.current_box_idx in self.placed_boxes:
            box_idx, goal_idx = self._compute_next_assignment()
            self.current_box_idx = box_idx
            self.current_goal_idx = goal_idx
            
            if box_idx is not None: 
                gp = self.goal_slots[goal_idx]["position"]
                print(f"\n  NEW TASK: box_{box_idx} -> goal_{goal_idx} @ ({gp[0]:.2f}, {gp[1]:.2f})")
            
        if self.current_box_idx is not None:
            box_xy = self.box_handles[self.current_box_idx].get_pose()[:2]
            robot_xy = self.robot.get_pose()[:2]
            contact = self.robot.in_contact_with(self.box_handles[self.current_box_idx])
            new_skill = classify_skill(robot_xy, box_xy, contact, self.current_skill, self.cfg["skills"]["disengage_radius"])
            if new_skill != self.current_skill:
                self.current_skill = new_skill
                print(f" Skill: {self.current_skill}")

    def _highlight_current_goal(self):
        """
        Recolor the active target goal yellow
        the rest stay green
        """
        if self.current_goal_idx == self._highlighted_goal:
            return
        green = self.cfg["goal"]["decal_color"]
        ga = float(self.cfg["goal"]["decal_alpha"])
        if self._highlighted_goal is not None and self._highlighted_goal < len(self.decal_paths):
            arena.set_goal_color(self.stage, self.decal_paths[self._highlighted_goal], green, ga)
        if self.current_goal_idx is not None and self.current_goal_idx < len(self.decal_paths):
            arena.set_goal_color(self.stage, self.decal_paths[self.current_goal_idx], [1.0, 1.0, 0.0], 0.55)  # yellow
        self._highlighted_goal = self.current_goal_idx

    def _highlight_current_box(self):
        """
        Recolor the active target box bright red
        """
        if self.current_box_idx == self._highlighted_box:
            return
        brown = self.cfg["box"]["color"]
        if self._highlighted_box is not None and self._highlighted_box < len(self.box_handles):
            self.box_handles[self._highlighted_box].set_color(brown)
        if self.current_box_idx is not None and self.current_box_idx < len(self.box_handles):
            self.box_handles[self.current_box_idx].set_color([0.7, 0.0, 0.0])
        self._highlighted_box = self.current_box_idx

    def _check_box_placed(self):
        if self.current_box_idx is None or self.current_goal_idx is None:
            return False
        
        box_xy = self.box_handles[self.current_box_idx].get_pose()[:2]
        goal_pos = self.goal_slots[self.current_goal_idx]["position"]
        robot_xy = self.robot.get_pose()[:2]
        if not check_box_placed(box_xy, goal_pos, robot_xy, self.cfg["goal"]["tolerance"], 
                                self.cfg["skills"]["disengage_radius"]):
            return False
        
        idx, gidx = self.current_box_idx, self.current_goal_idx
        self.placed_boxes.add(idx)
        self.goal_slots[gidx]["is_filled"] = True 
        self.placed_box_poses[idx] = self.box_handles[idx].get_pose()
        self.assignments[idx] = gidx 
        
        print(f"\n  *** box_{idx} PLACED at goal_{gidx} "
              f"({len(self.placed_boxes)}/{len(self.goal_slots)}) ***")
        self.current_box_idx = None
        self.current_goal_idx = None
        self.current_skill = None
        return True

    def _check_placed_box_integrity(self):
        cur = {idx: self.box_handles[idx].get_pose() for idx in self.placed_box_poses}
        idx = check_placed_box_integrity(
            self.placed_box_poses, cur,
            contact_fn=lambda i: self.robot.in_contact_with(self.box_handles[i]),
            drift_thresh=0.05)
        
        if idx is not None:
            print(f"\n  !!! DISCARD: placed box_{idx} disturbed !!!")
            self.episode_discard = True
            return True
        return False

    def get_world_state(self):
        rx, ry, ryaw = self.robot.get_pose()
        state = {"robot": {"position": (rx, ry), "angle": ryaw}}
        for i, h in enumerate(self.box_handles):
            bx, by, byaw = h.get_pose()
            state[f"box_{i}"] = {"position": (bx, by), "angle": byaw, "movable": True,
                                 "in_contact_with_robot": self.robot.in_contact_with(h)}
        for j, g in enumerate(self.goal_slots):
            state[f"goal_{j}"] = {"position": g["position"], "angle": 0.0, "movable": False}
        return state

    def _build_attribute_dict(self):
        box_side = self.cfg["box"]["size"]
        goal_side = box_side  # goals are untilted squares sized to the box
        attr = {}
        for i in range(len(self.box_handles)):
            attr[f"box_{i}"] = {
                "type": skills.types.BoxType,
                "movable": True,
                "dims": (box_side, box_side),
            }
        for j, g in enumerate(self.goal_slots):
            attr[f"goal_{j}"] = {
                "type": skills.types.RegionType,
                "movable": False,
                "centroid_location": g["position"],
                "dims": (goal_side, goal_side),
            }
        self.attribute_dict = attr

    def build_sim_state(self):
        max_boxes = self.cfg["goal"]["max_count"]

        # GT poses where col0 = robot
        poses = np.full((1 + max_boxes, 3), np.nan, dtype=np.float64)
        poses[0] = self.robot.get_pose()
        for i, h in enumerate(self.box_handles):
            poses[i + 1] = h.get_pose()

        box_placed = [i in self.placed_boxes for i in range(max_boxes)]

        contact = ""
        for i, h in enumerate(self.box_handles):
            if self.robot.in_contact_with(h):
                contact = f"box_{i}"
                break

        if self.current_box_idx is None:
            skill, tgt, gidx = "Done", -1, -1
            gbox = Point(x=float("nan"), y=float("nan"), z=0.0)
            grob = Point(x=float("nan"), y=float("nan"), z=0.0)
            next_push_goal = Point(x=float("nan"), y=float("nan"), z=0.0)
        else:
            skill = self.current_skill
            tgt, gidx = self.current_box_idx, self.current_goal_idx
            gx, gy = self.goal_slots[gidx]["position"]
            bx, by, _ = self.box_handles[self.current_box_idx].get_pose()
            # PushBoxToGoal -> aim at the goal slot; NavigateTo -> aim at the box
            px, py = (gx, gy) if skill == "PushBoxToGoal" else (bx, by)
            gbox = Point(x=float(px), y=float(py), z=0.0)
            grob = Point(x=float(px), y=float(py), z=0.0)
            # next_push_goal: current target's goal slot for BOTH skills
            next_push_goal = Point(x=float(gx), y=float(gy), z=0.0)

        return {
            "episode_idx": self.episode_idx,
            "step": self.step_count,
            "skill_label": skill,
            "target_box_idx": tgt,
            "current_goal_idx": gidx,
            "goal_box_position": gbox,
            "goal_robot_position": grob,
            "next_push_goal": next_push_goal,
            "in_contact_with": contact,
            "box_placed": box_placed,
            "all_poses_flat": poses.ravel().tolist(),
            "n_boxes": len(self.box_handles),
            "episode_discard": self.episode_discard,
            "all_placed": self.episode_done,
        }

    def build_episode_metadata(self):
        """Per-episode metadata dict for the START event / bag_to_zarr converter."""
        cam = self.cfg["camera"]
        return {
            "env_cfg": "training_offline_methods_isaac",
            "episode_idx": self.episode_idx,
            "arena_width": self.cfg["arena"]["width"],
            "arena_height": self.cfg["arena"]["height"],
            "goal_tolerance": self.cfg["goal"]["tolerance"],
            "obs_dt": self.cfg["sim"]["obs_dt"],
            "has_static_obstacle": self.has_static_obstacle,
            "n_goals": len(self.goal_slots),
            "n_boxes": len(self.box_handles),
            "max_objs": 1 + self.cfg["goal"]["max_count"],
            "goal_slots": [{"position": list(g["position"])} for g in self.goal_slots],
            "camera": {
                "width": cam["width"], "height": cam["height"],
                "depth_units": cam["depth_units"],
                "depth_min": cam["depth_min"], "depth_max": cam["depth_max"],
                "mount_xyz": cam["mount_xyz"], "mount_pitch_deg": cam["mount_pitch_deg"],
            },
        }
