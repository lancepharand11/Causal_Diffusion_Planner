import argparse
import hashlib
import json
import os
import time
import gymnasium as gym
import gym_pusht
import numpy as np
import torch
from collections import deque
from pusht.dataset import sample_to_data
from pusht.interleave_diff import InterleaveDiffusionPlanner
from pusht.joint_diff import JointDiffusionPlanner
from pusht.pusht_diff_core import PushTEvalConfig
from pusht.adaptive_DF import (
    PushTAdaptiveDiffForce,
    PushTEvalConfig as AdaptiveEvalConfig,
)


PLANNERS = {
    "interleave": InterleaveDiffusionPlanner,
    "joint": JointDiffusionPlanner,
    "adaptive": PushTAdaptiveDiffForce,
}

# ! adaptive needs its own eval config -> agent_radius / obj_resolve_min_alpha live there
EVAL_CONFIGS = {
    "interleave": PushTEvalConfig,
    "joint": PushTEvalConfig,
    "adaptive": AdaptiveEvalConfig,
}

# defaults -> main() overrides from the CLI, dumped into the results json

DEFAULT_CFG = {
    "planner_type": "interleave",
    "ckpt_path": "pusht/pusht_diffusion/interleave/20260825_191122/epoch_0179.pt",
    "npz_path": "pusht/data/pusht_data.npz",
    "trained_DDP": True,
    "num_inference_steps": 100,
    "ddim_eta": 0.0,
    "n_action_steps": 4,  # of the Tp predicted waypoints, how many to execute before replanning
    "batch_size": 1,  # used during inference for denoising a batch of trajs
    "num_episodes": 50,
    "max_steps": 300,
    "seed": 42,
    "render_mode": "rgb_array",
    "out_dir": "pusht/measurements",
    "debug": False,
    # ! pins cuDNN's conv algo choice. With the per-episode generator this is what makes
    # a seed reproduce -> the batch-size sweep is only comparable if it is on
    "deterministic": True,
    # contact-consistency geometry, identical for all three planners so they are scored
    # on the SAME yardstick rather than each on its own config
    "agent_radius": 15.0,  # converts outline distance (to the agent CENTRE) into a surface gap
    # ! in contact = the agent surface is on the block outline, so this is ~0 plus a
    # tolerance for the step discretisation
    "contact_gap_px": 5.0,
    # per-step block motion that counts as "the object moved". 0.95 coverage is ~1.9 px
    # of translation, so anything under that is noise
    "obj_disp_thresh_px": 2.0,
    # ! adaptive only, ignored by the two phase planners. What to do with object tokens the
    # contact gate on the object schedule: True holds k_o high where no contact is
    # predicted, False lets k_o track k_r. See adaptive_DF.PushTEvalConfig
    "contact_gate": True,
}

SUCCESS_COVERAGE = 0.95  # gym_pusht's own success_threshold

N_KP = 8
# boundary walk over gym_pusht's keypoint indices
T_OUTLINE = [0, 1, 2, 5, 6, 7, 4, 3]


def pairwise_dists(kp_flat: torch.Tensor) -> torch.Tensor:
    """(..., 2N) -> (..., 28) the N-choose-2 pairwise distances, in input units"""
    kp = kp_flat.reshape(*kp_flat.shape[:-1], N_KP, 2)
    i, j = torch.triu_indices(N_KP, N_KP, offset=1)
    return (kp[..., i, :] - kp[..., j, :]).norm(dim=-1)


def rigidity_dev(kp_flat: torch.Tensor, canon_d: torch.Tensor) -> torch.Tensor:
    """(..., 2N) -> (...) max |d_pred - d_canon| over the 28 pairs, in px"""
    return (pairwise_dists(kp_flat) - canon_d).abs().amax(dim=-1)


def kp_errors(pred_flat: torch.Tensor, gt_flat: torch.Tensor):
    """per-keypoint L2 (..., N), then worst/mean over keypoints (...)"""
    pred = pred_flat.reshape(*pred_flat.shape[:-1], N_KP, 2)
    gt = gt_flat.reshape(*gt_flat.shape[:-1], N_KP, 2)
    e = (pred - gt).norm(dim=-1)
    return e, e.amax(dim=-1) / e.mean(dim=-1).clamp_min(1e-8)


def nan_agg(vals, fn=np.nanmean):
    """
    nanmean / nanmax that returns nan on an all-nan input instead of warning.

    ! all-nan is the normal case here, not an edge case: obj_spread is nan at batch_size 1,
    disp_cos is nan for any replan where the block did not move, and rigid_dev is nan for
    an episode where adaptive abstained on every replan
    """
    a = np.asarray(vals, dtype=np.float64)
    return float(fn(a)) if a.size and not np.all(np.isnan(a)) else np.nan


def centroids(kp_flat: np.ndarray) -> np.ndarray:
    """(..., 2N) -> (..., 2) block keypoint centroid"""
    return kp_flat.reshape(*kp_flat.shape[:-1], N_KP, 2).mean(axis=-2)


def outline_dists(kp_flat: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """
    (M, 2N) block poses + (M, 2) query points -> (M,) distance to the T's boundary.

    ! numpy mirror of adaptive_DF._closest_on_outline. Only adaptive owns that method, and
    this metric has to score interleave/joint on the identical geometry
    """
    kp = kp_flat.reshape(-1, N_KP, 2)
    a_ = kp[:, T_OUTLINE]  # (M, N, 2)
    ab = np.roll(a_, -1, axis=1) - a_  # edges as vectors
    p = pts[:, None, :]  # (M, 1, 2)

    t = ((p - a_) * ab).sum(-1) / np.maximum((ab ** 2).sum(-1), 1e-8)
    q = a_ + np.clip(t, 0.0, 1.0)[..., None] * ab
    return np.linalg.norm(q - p, axis=-1).min(axis=-1)


def contact_consistency(block_pred, robot_wp, block_now, agent_radius, contact_gap, thresh):
    """
    Does the predicted object move ONLY while the agent is touching it?

    args (all world frame, numpy):
        - block_pred: (Tp, 2N) predicted block keypoints
        - robot_wp: (Tp, 2) predicted agent waypoints
        - block_now: (2N,) observed block keypoints at plan time -> gives step 0 a previous
                     pose, so the first horizon step is scored like every other one
        - agent_radius / contact_gap / thresh: see DEFAULT_CFG. contact_gap is the surface
          gap at or below which the agent counts as touching the block -> NOT adaptive_DF's
          r_contact, which is the ramp width of its soft schedule gate

    returns (n_free, n_violation, n_steps) raw counts -> the rates are pooled post hoc,
    never averaged over per-replan ratios
    """
    prev = np.concatenate([block_now[None], block_pred[:-1]], axis=0)  # (Tp, 2N)
    disp = np.linalg.norm((block_pred - prev).reshape(-1, N_KP, 2), axis=-1).mean(-1)

    # ! measure the agent against the block at BOTH ends of the step and keep the closer
    # one -> a step is free space only if the agent was clear before AND after it moved
    d_rb = np.minimum(outline_dists(prev, robot_wp), outline_dists(block_pred, robot_wp))
    free = (d_rb - agent_radius) > contact_gap  # agent surface to block outline

    return int(free.sum()), int((free & (disp > thresh)).sum()), int(len(disp))


def motion_agreement(block_pred, realized_kp, block_now):
    """
    Predicted vs REAL object motion over the steps that were actually executed.

    An absolute keypoint error can be small simply because the block barely moved -> this
    scores the displacement itself, which is what the object head is being asked for

    args: block_pred (n_exec, 2N) predicted, realized_kp (n_exec, 2N) observed, block_now
          (2N,) the pose both displacements are measured from

    returns dict: predicted / realized centroid displacement (px), the error between the
                  two displacement VECTORS, and their cosine (nan when either is ~static)
    """
    c_now = centroids(block_now)
    d_pred = centroids(block_pred[-1]) - c_now
    d_real = centroids(realized_kp[-1]) - c_now

    n_pred, n_real = float(np.linalg.norm(d_pred)), float(np.linalg.norm(d_real))
    cos = (float(d_pred @ d_real) / (n_pred * n_real)
           if n_pred > 1e-6 and n_real > 1e-6 else np.nan)

    return {
        "disp_pred_px": n_pred,
        "disp_real_px": n_real,
        "disp_err_px": float(np.linalg.norm(d_pred - d_real)),
        # signed: > 0 means the planner expected more motion than it got
        "disp_bias_px": n_pred - n_real,
        "disp_cos": cos,
    }


class PushTEval:
    """
    Env to evaluate planner performance

    Success = coverage (intersection between block and goal polygon / goal area) >= 0.95, reported as the max
    over the episode.
    """
    def __init__(self, cfg):
        self.cfg = cfg
        self.render_mode = cfg["render_mode"]
        self.max_steps = cfg["max_steps"]
        self.batch_size = cfg["batch_size"]  # used during inference for denoising a batch of trajs

        d = np.load(cfg["npz_path"])
        self.goal_kp = d["goal_kp"].astype(np.float32)

        if cfg["planner_type"] not in PLANNERS:
            raise ValueError("invalid planner type")

        self.is_adaptive = cfg["planner_type"] == "adaptive"
        self.planner = PLANNERS[cfg["planner_type"]].from_checkpoint(
            cfg["ckpt_path"],
            num_inference_steps=cfg["num_inference_steps"],
            ddim_eta=cfg["ddim_eta"],
            trained_DDP=cfg["trained_DDP"],
            eval_cfg=EVAL_CONFIGS[cfg["planner_type"]](
                debug=cfg["debug"],
                # ! only adaptive's config has this field
                **({"contact_gate": cfg["contact_gate"]} if self.is_adaptive else {}),
            ),
        )

        # ! horizon comes from the checkpoint
        self.n_obs_steps = self.planner.n_obs_steps
        self.n_future_steps = self.planner.n_future_steps
        self.n_action_steps = min(cfg["n_action_steps"], self.n_future_steps)

        self.robot_hist = deque(maxlen=self.n_obs_steps)
        self.t_hist = deque(maxlen=self.n_obs_steps)

        # used to measure rigidity in the predicted keypoints
        self.canon_d = pairwise_dists(torch.from_numpy(self.goal_kp).float())

        # contact-consistency geometry, identical for every planner
        self.agent_radius = cfg["agent_radius"]
        self.contact_gap = cfg["contact_gap_px"]
        self.obj_disp_thresh = cfg["obj_disp_thresh_px"]


    def _plan(self, generator):
        """
        returns (all world frame, numpy)
            robot_wp: (Tp, 2) agent waypoints. Each one is an action
            block_pred: (Tp, 16) predicted block keypoints. None if the planner abstained
            dev: (Tp,) max pairwise-distance deviation of the predicted T, px. None if abstained
            spread: mean std across the batch of sampled ROBOT plans, px
            obj_spread: same for the predicted OBJECT trajs, px. nan when B == 1 or the
                        planner abstained -> the two are separate questions: the object
                        head can be multimodal where the agent head is not
        """
        data = sample_to_data(
            agent_pos_window=np.array(self.robot_hist, dtype=np.float32),
            keypoints_window=np.array(self.t_hist, dtype=np.float32),
            goal_kp=self.goal_kp,
            obs_step=self.n_obs_steps - 1,
        )
        robot_xy = data["robot_pos"]  # world frame

        # ! sample_future_poses takes NORMALIZED inputs
        norm = self.planner.normalizer.normalize({
            "robot_traj": data["robot_traj"],
            "target_traj": data["target_traj"],
            "block_kp": data["block_kp"],
            "kp_disp": data["kp_disp"],
            "dist": data["dist"],
            "dist_rb": data["dist_rb"],
        })

        # normalize() already returns tensors on the planner's device -> just add the batch dim
        B = self.batch_size
        expand = lambda x: x.unsqueeze(0).expand(B, *x.shape)

        # ! slot 3 is a per-draw validity mask for adaptive, and None for the others
        robot_future, block_future, valid, _ = self.planner.sample_future_poses(
            robot_history_norm=expand(norm["robot_traj"]),
            target_history_norm=expand(norm["target_traj"]),
            block_kp_norm=expand(norm["block_kp"]),
            kp_disp_norm=expand(norm["kp_disp"]),
            dist_norm=expand(norm["dist"]),
            dist_rb_norm=expand(norm["dist_rb"]),
            generator=generator,
        )

        unnorm = self.planner.normalizer.unnormalize
        robot_traj_rf = unnorm({"robot_traj": robot_future})["robot_traj"].cpu()  # (B, Tp, 2)
        spread = float(robot_traj_rf.std(dim=0).mean()) if B > 1 else 0.0

        clip_wp = lambda b: np.clip(robot_traj_rf[b].numpy() + robot_xy, 0.0, 512.0)

        if block_future is None:
            # adaptive abstained on every draw -> no object prediction to rank or score by
            return clip_wp(0), None, None, spread, np.nan

        block_traj_rf = unnorm({"target_traj": block_future})["target_traj"].cpu()  # (B, Tp, 16)
        block_world = block_traj_rf.numpy().reshape(B, -1, N_KP, 2) + robot_xy  # (B, Tp, N, 2)

        obj_spread = float(block_traj_rf.std(dim=0).mean()) if B > 1 else np.nan

        # ! best-of-N: keep the draw whose predicted block ENDS closest to the goal
        # per-keypoint L2 rather than a centroid distance so orientation counts too
        score = np.linalg.norm(block_world[:, -1] - self.goal_kp.reshape(N_KP, 2),
                               axis=-1).mean(axis=-1)  # (B,)
        if valid is not None:
            score = np.where(valid.cpu().numpy(), score, np.inf)
        chosen_b = int(np.argmin(score))

        # rigidity is translation invariant -> measure it in the robot frame, before the anchor
        dev = rigidity_dev(block_traj_rf[chosen_b], self.canon_d).numpy()
        block_pred = block_world[chosen_b].reshape(-1, 2 * N_KP)

        return clip_wp(chosen_b), block_pred, dev, spread, obj_spread


    def eval(self):
        env = gym.make("gym_pusht/PushT-v0", obs_type="environment_state_agent_pos",
                       render_mode=self.render_mode)

        num_steps = []  # num steps per episode
        coverage = []  # coverage at end of episode, regardless of success or not
        max_coverage = []  # best coverage seen in the episode, regardless of success
        success = []  # bool per episode
        rigid_dev = []  # max pairwise dev of the predicted T, px
        pred_err = []  # predicted vs realized block keypoints over the executed steps, px
        plan_spread = []
        obj_spread = []  # same, over the predicted OBJECT trajs. nan at batch_size 1
        
        # ! fraction of replans where the planner returned no object traj. Adaptive only,
        # and it MUST be reported next to pred_err: that error is then conditioned on the
        # steps where the model was confident, while interleave/joint always answer
        abstain_rate = []
        plan_ms = []  # wall clock per replan, ms. Pooled over every episode
        
        # contact consistency
        cc_free, cc_viol, cc_total = 0, 0, 0
        ep_rows = []  # one JSONL row per episode -> everything post_process needs

        for ep_num in range(self.cfg["num_episodes"]):
            # per episode seed -> reproducible, and 3 seeds means 3 runs of this script
            obs, info = env.reset(seed=self.cfg["seed"] + ep_num)
            generator = torch.Generator(device=str(self.planner.device))
            generator.manual_seed(self.cfg["seed"] + ep_num)

            self.robot_hist.clear()
            self.t_hist.clear()

            # no history yet, so repeat the first obs
            self.robot_hist.extend([obs["agent_pos"]] * self.robot_hist.maxlen)
            self.t_hist.extend([obs["environment_state"]] * self.t_hist.maxlen)

            ep_cov = info.get("coverage", 0.0)
            ep_max_cov = ep_cov
            ep_dev, ep_err, ep_spread, ep_obj_spread = [], [], [], []
            ep_ms = []  # per-replan latency for THIS episode -> pooled in post_process
            ep_motion = []  # one motion_agreement dict per replan
            ep_free, ep_viol, ep_total = 0, 0, 0
            n_plans, n_abstain = 0, 0
            steps = 0
            term = False

            while steps < self.max_steps and not term:
                block_now = np.array(self.t_hist[-1], dtype=np.float32)

                # ! wall clock for 1 replan
                _t0 = time.perf_counter()
                robot_wp, block_pred, dev, spread, o_spread = self._plan(generator)
                ep_ms.append((time.perf_counter() - _t0) * 1000.0)
                ep_spread.append(spread)
                ep_obj_spread.append(o_spread)
                n_plans += 1
                if dev is None:
                    n_abstain += 1
                else:
                    ep_dev.append(dev)

                if block_pred is not None:
                    f, v, n = contact_consistency(
                        block_pred, robot_wp, block_now,
                        self.agent_radius, self.contact_gap, self.obj_disp_thresh,
                    )
                    ep_free += f
                    ep_viol += v
                    ep_total += n

                realized_kp = []
                # receding horizon -> execute n_action_steps of Tp, rebuild obs, replan
                for k in range(self.n_action_steps):
                    obs, reward, term, _, info = env.step(robot_wp[k])

                    self.robot_hist.append(obs["agent_pos"])
                    self.t_hist.append(obs["environment_state"])
                    realized_kp.append(obs["environment_state"])

                    ep_cov = info["coverage"]
                    ep_max_cov = max(ep_max_cov, ep_cov)
                    steps += 1

                    if self.render_mode == "human":
                        env.render()

                    # ! trunc is hardcoded False in this env -> max_steps is the only cap
                    if term or steps >= self.max_steps:
                        break

                # closed loop check: did the block go where the model said it would
                if block_pred is not None:
                    n_exec = len(realized_kp)
                    realized = np.array(realized_kp, dtype=np.float32)
                    e, _ = kp_errors(torch.from_numpy(block_pred[:n_exec]).float(),
                                     torch.from_numpy(realized).float())
                    ep_err.append(float(e.mean()))
                    ep_motion.append(motion_agreement(block_pred[:n_exec], realized, block_now))

            num_steps.append(steps)
            coverage.append(float(ep_cov))
            max_coverage.append(float(ep_max_cov))
            success.append(bool(ep_max_cov >= SUCCESS_COVERAGE))
            # ! nan when the planner abstained on every replan of the episode 
            rigid_dev.append(float(np.mean(np.concatenate(ep_dev))) if ep_dev else np.nan)
            pred_err.append(float(np.mean(ep_err)) if ep_err else np.nan)
            plan_spread.append(float(np.mean(ep_spread)))
            obj_spread.append(nan_agg(ep_obj_spread))  # all-nan at batch_size 1
            abstain_rate.append(n_abstain / max(1, n_plans))
            plan_ms.extend(ep_ms)
            cc_free += ep_free
            cc_viol += ep_viol
            cc_total += ep_total

            # per-replan motion terms -> one number per episode, nan-safe (disp_cos is nan
            # whenever a replan moved nothing, and those replans should not vote)
            motion = {k: nan_agg([m[k] for m in ep_motion])
                      for k in ("disp_pred_px", "disp_real_px", "disp_err_px",
                                "disp_bias_px", "disp_cos")}

            ep_rows.append({
                "episode": ep_num,
                "seed": self.cfg["seed"],
                "episode_seed": self.cfg["seed"] + ep_num,
                "planner": self.cfg["planner_type"],
                "batch_size": self.batch_size,
                "success": success[-1],
                "max_coverage": max_coverage[-1],
                "final_coverage": coverage[-1],
                "steps": steps,
                "n_plans": n_plans,
                "abstain_rate": abstain_rate[-1],
                "latency_ms": ep_ms,  # every replan -> post_process pools them
                "rigid_dev_px": rigid_dev[-1],
                "pred_kp_err_px": pred_err[-1],
                "plan_spread_px": plan_spread[-1],
                "obj_spread_px": obj_spread[-1],
                # raw counts, NOT rates -> pooled downstream
                "cc_free_steps": ep_free,
                "cc_violations": ep_viol,
                "cc_horizon_steps": ep_total,
                **motion,
            })

            ab_str = f" | abstain {abstain_rate[-1]:.2f}" if n_abstain else ""
            print(f"[ep {ep_num:03d}] coverage {ep_cov:.3f} | max {ep_max_cov:.3f} | "
                  f"{'SUCCESS' if success[-1] else 'fail'} | {steps} steps | "
                  f"rigid dev {rigid_dev[-1]:.2f} px | pred err {pred_err[-1]:.2f} px"
                  + ab_str, flush=True)

        env.close()

        succ = np.array(success, dtype=bool)
        results = {
            "success_rate": float(np.mean(success)),
            "max_coverage_mean": float(np.mean(max_coverage)),
            "max_coverage_median": float(np.median(max_coverage)),
            "final_coverage_mean": float(np.mean(coverage)),
            "final_coverage_median": float(np.median(coverage)),
            # ! success episodes only -> a failed episode always burns max_steps, which
            # would drag this to the cap and hide any real difference
            "steps_to_success_median": (float(np.median(np.array(num_steps)[succ]))
                                        if succ.any() else np.nan),
            "steps_mean": float(np.mean(num_steps)),
            "rigid_dev_px_mean": nan_agg(rigid_dev),
            "rigid_dev_px_max": nan_agg(rigid_dev, np.nanmax),
            "pred_vs_realized_kp_err_px": nan_agg(pred_err),
            "plan_spread_px": float(np.mean(plan_spread)),
            "obj_spread_px": nan_agg(obj_spread),
            # ! pooled over every horizon step of every replan, not a mean of per-replan
            # ratios. free = agent beyond contact distance, violation = block still moved
            "cc_free_step_frac": float(cc_free / max(1, cc_total)),
            "cc_violation_frac": float(cc_viol / max(1, cc_total)),
            "cc_violation_frac_given_free": float(cc_viol / max(1, cc_free)),
            "plan_latency_ms_mean": float(np.mean(plan_ms)),
            "plan_latency_ms_median": float(np.median(plan_ms)),
            "n_plans": int(len(plan_ms)),
            # ! read the pred_* numbers ONLY together with this: they are conditioned
            # on the replans where an object traj was returned
            "abstain_rate": float(np.mean(abstain_rate)),
        }
        self._report(results, ep_rows)
        return results


    def _report(self, results, ep_rows):
        cfg_hash = hashlib.md5(json.dumps(self.cfg, sort_keys=True).encode()).hexdigest()[:8]

        print("\n" + "=" * 70)
        print(f"ROLLOUT -- {self.cfg['planner_type']}, B={self.batch_size}, "
              f"{self.cfg['num_episodes']} episodes, seed {self.cfg['seed']}, cfg {cfg_hash}")
        print("=" * 70)
        for k, v in results.items():
            print(f"  {k:<30} {v:.4f}")
        print("=" * 70 + "\n")

        os.makedirs(self.cfg["out_dir"], exist_ok=True)
        # ! one run = one (planner, batch_size, seed). post_process globs these
        tag = f"{self.cfg['planner_type']}_b{self.batch_size}_seed{self.cfg['seed']}"

        out = os.path.join(self.cfg["out_dir"], f"rollout_{tag}.json")
        with open(out, "w") as f:
            json.dump({"cfg": self.cfg, "cfg_hash": cfg_hash, "results": results}, f, indent=2)

        # per-episode rows -> the raw input behind every aggregate. Medians, Wilson CIs and
        # the seed average are all computed from these, never from the block above
        jsonl = os.path.join(self.cfg["out_dir"], f"{tag}.jsonl")
        with open(jsonl, "w") as f:
            for row in ep_rows:
                f.write(json.dumps(row) + "\n")
        print(f"[eval] saved {out} and {jsonl}")


def main():
    parser = argparse.ArgumentParser()
    for key, val in DEFAULT_CFG.items():
        if isinstance(val, bool):
            # ! store_true can't turn a True default off -> take an explicit value instead
            parser.add_argument(f"--{key}", type=lambda s: s.lower() in ("1", "true", "yes"),
                                default=val)
        else:
            parser.add_argument(f"--{key}", type=type(val), default=val)
    args = parser.parse_args()

    cfg = {k: getattr(args, k) for k in DEFAULT_CFG}
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    # ! same block as multi_box_test_env.evaluate
    if cfg["deterministic"]:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

    PushTEval(cfg).eval()


if __name__ == "__main__":
    main()
