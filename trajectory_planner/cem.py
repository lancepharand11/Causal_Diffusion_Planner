"""
Cross-entropy method (CEM) baseline over the guidance costs in energy_functions.py

python envs_test/pallet_staging_env.py --model_type cem \
    --n_episodes 3 \
    --goal_tolerance 0.02 \
    --assignment tsp \
    --cem_n_samples 64 --cem_n_iters 5 --cem_n_elite 6 \
    --cem_nav_mode guide \
    --render \
    --seed 42
"""

import math

import numpy as np
import torch
from pymunk import Vec2d

from trajectory_planner.energy_functions import (
    already_placed_indicator,
    bad_approach_indicator,
    build_sdf_robot_frame,
    guidance_cost,
    retreat_gate,
)


_R = lambda th: np.array([[np.cos(th), -np.sin(th)],
                          [np.sin(th),  np.cos(th)]])


_GEO_UNREACHABLE_M = 100.0


def reach_cost(robot_traj_world_xy, target_current, is_nav, contact_d):
    """
    NavigateTo objective for nav_mode='cem'
    
    args:
        - robot_traj_world_xy: (B, Tp, 2) rolled-out robot xy
        - target_current: (B, 2) plan-start box xy
        - is_nav: (B,) float gate, 1 where skill == NavigateTo
        - contact_d: box half-extent + robot half-length (m)

    returns: (B,) per sample cost.
    """
    d = (robot_traj_world_xy - target_current.unsqueeze(1)).norm(dim=-1)  # (B, Tp)
    closest = d.min(dim=-1).values
    return is_nav * (closest - contact_d).clamp(min=0.0).pow(2)


def progress_cost(target_traj, goal, is_push):
    """
    Box-to-goal distance
    
    ! euclidean dist could be a problem: when an obstacle sits between box and goal the box
    must be pushed around it, so can't just have a navigation cost that guides the planner
    to move the box always towards the goal. May need to go away from the goal first

    args:
        - target_traj: (B, Tp, 2) rolled-out box xy
        - goal: (B, 2)
        - is_push: (B,) bool gate

    returns: (B,) per sample cost.
    """
    d = (target_traj - goal.unsqueeze(1)).norm(dim=-1)  # (B, Tp)
    return is_push.float() * (d[:, -1].pow(2) + d.mean(dim=-1).pow(2))


class SimRollout:
    def __init__(self, env, controller, frames_per_segment):
        self.env = env
        self.controller = controller  # dedicated instance, never the executing one
        self.frames_per_segment = int(frames_per_segment)
        self.ctrl_dt = 1.0 / env.render_fps

    def snapshot(self):
        """returns: opaque tuple of robot + all box body states."""
        rb = self.env._robot
        robot = (rb.position.x, rb.position.y, rb.angle,
                 rb.velocity.x, rb.velocity.y, rb.angular_velocity)
        boxes = [(b.position.x, b.position.y, b.angle,
                  b.velocity.x, b.velocity.y, b.angular_velocity)
                 for b in self.env.box_bodies]
        return robot, boxes

    def restore(self, snap):
        robot, boxes = snap
        space = self.env.space

        rb = self.env._robot
        rb.position = Vec2d(robot[0], robot[1])
        rb.angle = robot[2]
        rb.velocity = Vec2d(robot[3], robot[4])
        rb.angular_velocity = robot[5]
        space.reindex_shapes_for_body(rb)

        for b, s in zip(self.env.box_bodies, boxes):
            b.position = Vec2d(s[0], s[1])
            b.angle = s[2]
            b.velocity = Vec2d(s[3], s[4])
            b.angular_velocity = s[5]
            space.reindex_shapes_for_body(b)

    def _phys_step(self, fwd_vel, ang_vel):
        env = self.env
        rb = env._robot
        gv = _R(rb.angle) @ [fwd_vel, 0]
        rb.velocity = Vec2d(float(gv[0]), float(gv[1]))
        rb.angular_velocity = ang_vel
        for _ in range(env.steps_per_frame):
            env.space.step(env.physics_dt)
        env._freeze_placed_boxes()

    def rollout(self, snap, waypoints, box_idx):
        """
        Mirrors the eval loop's inner frame loop 
        
        args:
            - snap: state to restore before rolling out
            - waypoints: (Tp, 4) world-frame [x, y, sin, cos]
            - box_idx: index of the current target box

        returns: (robot_xy (Tp, 2), box_xy (Tp, 2), n_steps)
        """
        env = self.env
        ctrl = self.controller

        self.restore(snap)
        ctrl.reset()

        robot_current = env.get_robot_pose_4d()
        path, move_signs = ctrl.convert_waypoints(robot_current, waypoints)

        Tp = waypoints.shape[0]
        robot_xy = np.empty((Tp, 2), dtype=np.float32)
        box_xy = np.empty((Tp, 2), dtype=np.float32)

        t_elapsed = 0.0
        n_steps = 0
        for wp in range(Tp):
            for _ in range(self.frames_per_segment):
                pose = env.get_robot_pose_4d()
                v, w, _ = ctrl.compute_control(
                    pose, path, t_elapsed, move_signs, dt=self.ctrl_dt)
                self._phys_step(v, w)
                t_elapsed += self.ctrl_dt
                n_steps += 1
            robot_xy[wp] = env.get_robot_pose_4d()[:2]
            box_xy[wp] = env.get_box_pos_2d(box_idx)

        return robot_xy, box_xy, n_steps


def _nearest_free_px(free, i, j):
    """Snap (i, j) to the closest free cell. Returns the input if already free."""
    H, W = free.shape
    i = int(np.clip(i, 0, H - 1))
    j = int(np.clip(j, 0, W - 1))
    if free[i, j]:
        return i, j
    ii, jj = np.nonzero(free)
    if len(ii) == 0:
        return i, j
    k = np.argmin((ii - i) ** 2 + (jj - j) ** 2)
    return int(ii[k]), int(jj[k])


class CEMPlanner:
    n_obs_steps = 1
    k_nearest = 5

    def __init__(self, env, eval_cfg, controller_cls, cfg, frames_per_segment,
                 obs_builder, *, n_future_steps=6, n_samples=64, n_iters=4, n_elite=8,
                 smooth=0.1, sigma_init=0.5, sigma_min=0.05,
                 nav_mode='guide', w_progress=1.0,
                 warm_start=True, device='cpu', debug=False):
        """
        args:
            - eval_cfg: an InterleaveEvalConfig (or any config carrying the same
              cost knobs + per-term c_* weights). CEM reuses the c_* as the relative
              weights of its scalar objective
            - n_samples / n_iters
            - n_elite: elites refit per iteration
            - smooth: mean/std smoothing across iterations. 0 = no smoothing.
            - nav_mode: 'guide' or 'cem' (see module docstring)
            - w_progress: weight on progress_cost. always on
            - warm_start: seed the mean from the previous plan shifted one step
        """
        self.env = env
        self.ec = eval_cfg
        self.cfg = cfg
        self.obs_builder = obs_builder
        # ! must equal the diffusion planners n_future_steps
        self.Tp = int(n_future_steps)
        self.frames_per_segment = int(frames_per_segment)

        self.n_samples = int(n_samples)
        self.n_iters = int(n_iters)
        self.n_elite = int(n_elite)
        self.smooth = float(smooth)
        self.sigma_init = float(sigma_init)
        self.sigma_min = float(sigma_min)
        self.nav_mode = nav_mode
        self.w_progress = float(w_progress)
        self.warm_start = bool(warm_start)
        self.device = torch.device(device)
        self.debug = debug

        rollout_ctrl = controller_cls(
            map_width=cfg["arena"]["width"],
            map_height=cfg["arena"]["height"],
            obs_dt=cfg["sim"]["obs_dt"],
        )
        self.sim = SimRollout(env, rollout_ctrl, frames_per_segment)

        # per-waypoint action bounds
        obs_dt = cfg["sim"]["obs_dt"]
        self.ds_max = rollout_ctrl.max_lin_velo * obs_dt
        self.dth_max = rollout_ctrl.max_ang_velo * obs_dt

        # robot-box contact distance: box half-extent + robot half-length, i.e. how
        # close the robot centre can get before the bumper touches the box
        self.contact_d = cfg["box"]["length"] / 2 + cfg["robot"]["length"] / 2

        box_half = max(cfg["box"]["length"], cfg["box"]["width"]) / 2
        robot_half = cfg["robot"]["bumper_width"] / 2

        # pre-push standoff pose = box - u * approach_offset
        self.approach_offset = min(box_half + robot_half + 0.05,
                                   0.9 * env.skill_switch_threshold)
        
        # sidestep fires when the robot is on the GOAL side of the box and close
        # enough that driving straight to the pre-push pose would shove the box
        self.sidestep_trigger_d = self.approach_offset + 0.05
        self.sidestep_d = self.approach_offset + 0.10

        self._arena_hw = env.env_width / 2 - robot_half
        self._arena_hh = env.env_height / 2 - robot_half

        self.occ_size = obs_builder.occ_size if hasattr(obs_builder, 'occ_size') \
            else cfg["occ"]["local_map_pixel_width"]

        self._mu = None
        self._last_box_idx = None
        self._geo_cache_key = None
        self._geo_cache = None
        self.last_nfe = 0

    def reset(self):
        self._mu = None
        self._last_box_idx = None
        self._geo_cache_key = None
        self._geo_cache = None

    # sampling
    def _to_waypoints(self, u, robot_pose_4d):
        """
        (N, Tp, 2) normalized deltas in [-1, 1] -> (N, Tp, 4) world waypoints

        Integrates (ds, dtheta) forward from the robot's current pose, so waypoints are
        always within one segment's reach and headings follow the path by construction
        """
        ds = u[..., 0] * self.ds_max
        dth = u[..., 1] * self.dth_max

        th0 = math.atan2(float(robot_pose_4d[2]), float(robot_pose_4d[3]))
        th = th0 + np.cumsum(dth, axis=1)
        x = float(robot_pose_4d[0]) + np.cumsum(ds * np.cos(th), axis=1)
        y = float(robot_pose_4d[1]) + np.cumsum(ds * np.sin(th), axis=1)

        return np.stack([x, y, np.sin(th), np.cos(th)], axis=-1).astype(np.float32)

    # scoring
    def _score(self, robot_trajs, box_trajs, ctx):
        """
        Per-sample scalar cost over a rolled-out population

        args:
            - robot_trajs: (N, Tp, 2) realized robot xy
            - box_trajs: (N, Tp, 2) realized target-box xy
            - ctx: dict of per-plan constants from _plan_context

        returns: (N,) numpy cost
        """
        N = robot_trajs.shape[0]
        dev = self.device
        ec = self.ec

        robot_t = torch.from_numpy(robot_trajs).to(dev)
        box_t = torch.from_numpy(box_trajs).to(dev)

        exp = lambda t: t.expand(N, *t.shape[1:])

        _, terms = guidance_cost(
            target_traj_unnorm=box_t,
            robot_traj_world_xy=robot_t,
            goal_unnorm=exp(ctx['goal']),
            target_current_unnorm=exp(ctx['target']),
            robot_pose=exp(ctx['robot_pose']),
            m_retreat=exp(ctx['m_retreat']),
            is_push=exp(ctx['is_push']),
            occ_size=self.occ_size,
            local_map_width=ec.local_map_width,
            d_margin=ec.d_margin,
            r_g=ec.r_g,
            alpha=ec.alpha,
            w_under=ec.w_under,
            delta=ec.delta,
            omega_c=ec.omega_c,
            r_clear=ec.r_clear,
            sdf_field=ctx['sdf'].expand(N, -1, -1, -1),
            d_hat_override=exp(ctx['d_hat']),
            reduce=False,  # ! CEM has a batch dim
        )

        # reuse the cuasal planner's per-term step scales as objective weights
        cost = (ec.c_place * terms['place']
                + ec.c_pred * terms['pred']
                + ec.c_coll_b * terms['coll_b']
                + ec.c_coll_r * terms['coll_r']
                + ec.c_retreat * terms['retreat'])

        # long-range task signal -> CEM needs it
        cost = cost + self.w_progress * progress_cost(
            box_t, exp(ctx['goal']), exp(ctx['is_push']))

        # nav mode is only ever scored when CEM owns navigation
        if self.nav_mode == 'cem':
            is_nav = 1.0 - ctx['is_push'].float()
            cost = cost + self.w_progress * reach_cost(
                robot_t, exp(ctx['target']), exp(is_nav), self.contact_d)

        return cost.detach().cpu().numpy()

    def _plan_context(self, obs, skill_token):
        """
        Per-plan constants, computed ONCE and shared across every sample: mode indicators, push axis, SDF
        """
        ec = self.ec
        dev = self.device

        goal = obs['goal_pose'].to(dev).float()  # (1, 2) world
        target = obs['target_pose'].to(dev).float()  # (1, 2) world
        robot_pose = obs['robot_pose'].to(dev).float()  # (1, 3) world [x, y, th]

        # ! push axis locked from plan-start geometry, never re-derived per sample
        geom = goal - target
        d_hat = (geom / geom.norm(dim=-1, keepdim=True).clamp(min=1e-7)).detach()

        b_bad = bad_approach_indicator(
            robot_pose, target, goal,
            c_align=ec.c_align, c_head=ec.c_head,
            r_g=ec.r_g, r_contact=ec.r_contact,
        )
        b_placed = already_placed_indicator(target, goal, r_placed=ec.r_placed)
        m_retreat = retreat_gate(b_bad, b_placed)

        sdf = build_sdf_robot_frame(
            static_occ=obs['static_map'][:, 0].to(dev),
            goal_world=goal,
            robot_pose=robot_pose,
            occ_size=self.occ_size,
            local_map_width=ec.local_map_width,
            goal_exclusion_radius=ec.goal_exclusion_radius,
        )

        is_push = torch.tensor([skill_token != 0], device=dev)

        return dict(goal=goal, target=target, robot_pose=robot_pose, d_hat=d_hat,
                    m_retreat=m_retreat, is_push=is_push, sdf=sdf)


    def _free_grid(self):
        """
        World-frame free-space mask for the NavigateTo SPFA. Built from the live
        pymunk space. Walls/static obstacles AND placed boxes are both dilated by
        robot radius
        """
        ob = self.obs_builder
        env = self.env

        occ = ob.build_global_static_map(
            space=env.space,
            env_width=env.env_width, env_height=env.env_height,
            placed_box_shapes=[],
            wall_collision_type=3,
        ).astype(bool)

        if env.placed_boxes:
            boxes = ob.build_global_static_map(
                space=env.space,
                env_width=env.env_width, env_height=env.env_height,
                placed_box_shapes=[env.box_shapes[i] for i in env.placed_boxes],
                wall_collision_type=None,  # placed boxes only, raw
            ).astype(bool)
            
            # reuse ObsBuilder's own kernel so nav inflates placed boxes by exactly
            # the same robot radius it inflates walls by
            kern = getattr(ob, "_dilate_kernel", None)
            if kern is not None:
                boxes = ob._binary_dilation(boxes, structure=kern)
            occ |= boxes

        return ~occ


    def _guide_nav_target(self, box_xy, goal_xy):
        """
        Phase selection ported from baselines/SAMPolicy/guide_policy.py -- the same
        scripted guide used to bootstrap the SAM baseline. Recomputed every plan, no
        latching, so a replan can change phase freely.

        ! KNOWN LIMITATION: u is the straight line box->goal,
        so the pre-push pose assumes the box gets pushed along that line. With an
        obstacle between box and goal the box must be pushed AROUND it, and the
        correct approach side is then not on the box->goal line at all. 

        returns: (target_xy (2,), final_heading rad or None, phase str)
        """
        robot = self.env.get_robot_pose_4d()
        v = goal_xy - box_xy
        n = float(np.linalg.norm(v))
        u = np.array([1.0, 0.0], dtype=np.float32) if n < 1e-6 else (v / n)

        robot_to_box = box_xy - robot[:2]
        dist = float(np.linalg.norm(robot_to_box))
        on_push_side = bool(np.dot(robot_to_box, u) > 0)

        if (not on_push_side) and dist < self.sidestep_trigger_d:
            perp = np.array([-u[1], u[0]], dtype=np.float32)
            # pick the side the robot is already closer to
            if float(np.dot(robot[:2] - box_xy, perp)) < 0:
                perp = -perp
            target = box_xy + perp * self.sidestep_d
            phase, heading = "SIDESTEP", None  # tangent heading is fine here
        else:
            target = box_xy - u * self.approach_offset
            phase = "NAVIGATE"
            heading = math.atan2(float(u[1]), float(u[0]))  # arrive ready to push

        # never aim past a wall -- boxes near walls give out-of-bounds pre-push poses
        target = np.array([np.clip(target[0], -self._arena_hw, self._arena_hw),
                           np.clip(target[1], -self._arena_hh, self._arena_hh)],
                          dtype=np.float32)
        return target, heading, phase

    def _spfa_waypoints(self, target_xy, final_heading=None):
        """
        Route to an arbitrary world target through the c-space via SPFA, resampled
        onto Tp waypoints spaced at most one segment's reach apart

        ! This is what makes the guide policy obstacle aware: the guide picks WHICH
        pose to head for, SPFA decides HOW to get there around walls and placed
        boxes
        
        args:
            - target_xy: (2,) world target
            - final_heading: rad, overrides the tangent heading on the last waypoint

        returns: (Tp, 4) world waypoints
        """
        import spfa

        env = self.env
        ob = self.obs_builder

        free = self._free_grid()

        robot_4d = env.get_robot_pose_4d()
        target_xy = np.asarray(target_xy, dtype=np.float32)

        s_col, s_row = ob.world_to_global_px(
            float(robot_4d[0]), float(robot_4d[1]), env.env_width, env.env_height)
        t_col, t_row = ob.world_to_global_px(
            float(target_xy[0]), float(target_xy[1]), env.env_width, env.env_height)
        s_i, s_j = _nearest_free_px(free, s_row, s_col)
        t_i, t_j = _nearest_free_px(free, t_row, t_col)

        _, parents = spfa.spfa(free, (s_i, s_j))
        parents_ij = np.stack(
            (parents // parents.shape[1], parents % parents.shape[1]), axis=2)
        parents_ij[parents < 0, :] = [-1, -1]

        i, j = t_i, t_j
        coords = [[i, j]]
        while not (i == s_i and j == s_j):
            i, j = parents_ij[i, j]
            if i + j < 0:
                break
            coords.append([i, j])
        coords = coords[::-1]  # source -> target

        ppm = ob.occ_ppm
        pts = np.array(
            [[c[1] / ppm - env.env_width / 2, env.env_height / 2 - c[0] / ppm]
             for c in coords], dtype=np.float32)
        if len(pts) < 2:
            pts = np.stack([robot_4d[:2], target_xy]).astype(np.float32)

        return self._resample_path(pts, robot_4d, final_heading=final_heading)

    def _resample_path(self, pts, robot_4d, final_heading=None):
        """
        Dense world-frame polyline -> (Tp, 4) waypoints at most ds_max apart, with
        headings tangent to the path. Holds the final pose if the path is short.

        ! No truncation: pts already ends at the guide's chosen target (pre-push or
        sidestep pose), which is already clear of the box.

        args:
            - final_heading: rad. Overrides the tangent heading on the LAST waypoint
              so the robot ends facing the push direction rather than facing however
              the path happened to arrive.
        """
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        total = float(s[-1])

        step = min(self.ds_max, total / self.Tp) if total > 1e-6 else 0.0
        targets = np.clip(np.arange(1, self.Tp + 1) * step, 0.0, total)

        xs = np.interp(targets, s, pts[:, 0])
        ys = np.interp(targets, s, pts[:, 1])

        wps = np.empty((self.Tp, 4), dtype=np.float32)
        prev = np.array([robot_4d[0], robot_4d[1]], dtype=np.float32)
        th = math.atan2(float(robot_4d[2]), float(robot_4d[3]))
        for t in range(self.Tp):
            dx, dy = xs[t] - prev[0], ys[t] - prev[1]
            if math.hypot(dx, dy) > 1e-4:
                th = math.atan2(dy, dx)
            wps[t] = [xs[t], ys[t], math.sin(th), math.cos(th)]
            prev = np.array([xs[t], ys[t]], dtype=np.float32)

        if final_heading is not None:
            wps[-1, 2] = math.sin(final_heading)
            wps[-1, 3] = math.cos(final_heading)
        return wps

    def plan(self, obs, box_idx, skill_token, rng):
        """
        args:
            - obs: dict from ObsBuilder.build 
            - box_idx: current target box index
            - skill_token: 0 = NavigateTo, 1 = PushBoxToGoal
            - rng: np.random.Generator

        returns: (future_np (Tp, 4) world frame, info dict)
        """
        env = self.env
        self.last_nfe = 0

        if box_idx != self._last_box_idx:
            self._mu = None  # new target -> warm start is meaningless
            self._last_box_idx = box_idx

        # nav_mode='guide': scripted guide policy picks the target pose, SPFA routes
        # to it. No rollouts scored, so skip _plan_context and its SDF build.
        # NOTE: no goal disk carve out needed -- not pushing a box to the goal here
        if skill_token == 0 and self.nav_mode == 'guide':
            box_xy = env.get_box_pos_2d(box_idx)
            goal_xy = obs['goal_pose'][0].detach().cpu().numpy()
            target, heading, phase = self._guide_nav_target(box_xy, goal_xy)
            wps = self._spfa_waypoints(target, final_heading=heading)
            return wps, {'nfe': 0, 'cost': float('nan'), 'mode': phase}

        ctx = self._plan_context(obs, skill_token)

        robot_4d = env.get_robot_pose_4d()
        snap = self.sim.snapshot()

        Tp = self.Tp
        mu = np.zeros((Tp, 2), dtype=np.float32) if self._mu is None else self._mu
        sigma = np.full((Tp, 2), self.sigma_init, dtype=np.float32)

        # fallback so a degenerate n_iters=0 still returns an executable plan
        best_u = mu.copy()
        best_cost = np.inf
        for _ in range(self.n_iters):
            u = rng.normal(mu, sigma, size=(self.n_samples, Tp, 2)).astype(np.float32)
            np.clip(u, -1.0, 1.0, out=u)

            wps = self._to_waypoints(u, robot_4d)

            robot_trajs = np.empty((self.n_samples, Tp, 2), dtype=np.float32)
            box_trajs = np.empty((self.n_samples, Tp, 2), dtype=np.float32)
            for n in range(self.n_samples):
                r_xy, b_xy, n_steps = self.sim.rollout(snap, wps[n], box_idx)  # executes all Tp of a cand plan
                robot_trajs[n] = r_xy  # (Tp, 2)
                box_trajs[n] = b_xy
                self.last_nfe += n_steps

            costs = self._score(robot_trajs, box_trajs, ctx)

            order = np.argsort(costs)
            elite = u[order[:self.n_elite]]

            if costs[order[0]] < best_cost:
                best_cost = float(costs[order[0]])
                best_u = u[order[0]].copy()

            mu_e = elite.mean(axis=0)
            sig_e = elite.std(axis=0)
            mu = self.smooth * mu + (1.0 - self.smooth) * mu_e
            sigma = np.maximum(self.smooth * sigma + (1.0 - self.smooth) * sig_e,
                               self.sigma_min)

        # ! restore the sim to plan-start state -> the eval loop executes from here
        self.sim.restore(snap)

        if self.warm_start:
            # shift one step, pad with a zero action -> next plan starts warm.
            # actions are relative (ds, dtheta) and each replan re-anchors on the
            # actual robot pose, so the shift stays valid even if tracking drifted.
            self._mu = np.concatenate([best_u[1:], np.zeros((1, 2), np.float32)])

        future_np = self._to_waypoints(best_u[None], robot_4d)[0]

        if self.debug:
            print(f"  [cem] skill={skill_token} cost={best_cost:.5f} "
                  f"nfe={self.last_nfe}")

        return future_np, {'nfe': self.last_nfe, 'cost': best_cost,
                           'mode': 'cem'}
