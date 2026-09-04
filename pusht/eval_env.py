import argparse
import hashlib
import json
import os
import gymnasium as gym
import gym_pusht
import numpy as np
import torch
from collections import deque
from pusht.dataset import sample_to_data
from pusht.interleave_diff import InterleaveDiffusionPlanner
from pusht.joint_diff import JointDiffusionPlanner
from pusht.pusht_diff_core import PushTEvalConfig


PLANNERS = {
    "interleave": InterleaveDiffusionPlanner,
    "joint": JointDiffusionPlanner,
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
    "apply_guidance": False,
    "score_only": False,  # rank the batch by cost, apply no gradient step
    "guidance_method": "dps",
    "num_episodes": 50,
    "max_steps": 300,
    "seed": 42,
    "render_mode": "rgb_array",
    "out_dir": "pusht/measurements",
}

SUCCESS_COVERAGE = 0.95  # gym_pusht's own success_threshold

N_KP = 8
# boundary walk over gym_pusht's keypoint indices
T_OUTLINE = [0, 1, 2, 5, 6, 7, 4, 3]


# ********* metrics *********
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

        self.planner = PLANNERS[cfg["planner_type"]].from_checkpoint(
            cfg["ckpt_path"],
            num_inference_steps=cfg["num_inference_steps"],
            ddim_eta=cfg["ddim_eta"],
            trained_DDP=cfg["trained_DDP"],
            eval_cfg=PushTEvalConfig(guidance_method=cfg["guidance_method"]),
        )
        self.apply_guidance = cfg["apply_guidance"]
        self.score_only = cfg["score_only"]

        # ! horizon comes from the checkpoint, not the cfg -> a mismatch here is a silent
        # conditioning bug, not a crash
        self.n_obs_steps = self.planner.n_obs_steps
        self.n_future_steps = self.planner.n_future_steps
        self.n_action_steps = min(cfg["n_action_steps"], self.n_future_steps)

        self.robot_hist = deque(maxlen=self.n_obs_steps)
        self.t_hist = deque(maxlen=self.n_obs_steps)

        # used to measure rigidity in the predicted keypoints
        self.canon_d = pairwise_dists(torch.from_numpy(self.goal_kp).float())


    def _plan(self, generator):
        """
        returns (all world frame, numpy)
            robot_wp: (Tp, 2) agent waypoints. Each one is an action
            block_pred: (Tp, 16) predicted block keypoints
            dev: (Tp,) max pairwise-distance deviation of the predicted T, px
            spread: mean std across the batch of sampled plans, px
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
            "dist": data["dist"]
        })

        # normalize() already returns tensors on the planner's device -> just add the batch dim
        B = self.batch_size
        dev = self.planner.device
        expand = lambda x: x.unsqueeze(0).expand(B, *x.shape)

        # guidance reads WORLD-frame geometry, not the agent-frame model inputs
        world = {}
        if self.apply_guidance:
            to_dev = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float32)).to(dev)
            world = dict(
                target_pose=expand(to_dev(self.t_hist[-1])),  # block kp at obs_step
                goal_pose=expand(to_dev(self.goal_kp)),
                robot_pose=expand(to_dev(robot_xy)),
            )

        robot_future, block_future, cost, sel_gap = self.planner.sample_future_poses(
            robot_history_norm=expand(norm["robot_traj"]),
            target_history_norm=expand(norm["target_traj"]),
            block_kp_norm=expand(norm["block_kp"]),
            kp_disp_norm=expand(norm["kp_disp"]),
            dist_norm=expand(norm["dist"]),
            apply_guidance=self.apply_guidance,
            score_only=self.score_only,
            generator=generator,
            **world,
        )

        unnorm = self.planner.normalizer.unnormalize
        robot_traj_rf = unnorm({"robot_traj": robot_future})["robot_traj"].cpu()  # (B, Tp, 2)
        block_traj_rf = unnorm({"target_traj": block_future})["target_traj"].cpu()  # (B, Tp, 16)

        spread = float(robot_traj_rf.std(dim=0).mean()) if B > 1 else 0.0

        chosen_b = 0
        if B > 1 and cost is not None:  # joint returns no cost -> nothing to rank by
            chosen_b = int(torch.argmin(cost, dim=0))

        # rigidity is translation invariant -> measure it in the robot frame, before the anchor
        dev = rigidity_dev(block_traj_rf[chosen_b], self.canon_d).numpy()

        robot_wp = robot_traj_rf[chosen_b].numpy() + robot_xy  # convert back to world frame
        block_pred = block_traj_rf[chosen_b].numpy().reshape(-1, 8, 2) + robot_xy
        block_pred = block_pred.reshape(-1, 16)

        # the agent lives in a 512 box -> a waypoint outside it is not a reachable target
        robot_wp = np.clip(robot_wp, 0.0, 512.0)

        return robot_wp, block_pred, dev, spread, sel_gap


    def eval(self):
        env = gym.make("gym_pusht/PushT-v0", obs_type="environment_state_agent_pos",
                       render_mode=self.render_mode)

        num_steps = []  # num steps per episode
        coverage = []  # coverage at end of episode, regardless of success or not
        max_coverage = []  # best coverage seen in the episode, regardless of success
        success = []  # bool per episode
        rigid_dev = []  # max pairwise dev of the predicted T, px
        pred_err = []  # predicted vs realized block keypoints over the executed steps, px
        pred_worst_over_mean = []
        plan_spread = []
        # fractional cost gap between the selected plan and an average draw, per term.
        # ~0 -> the cost can't tell the B sampled plans apart, so argmin is picking noise
        sel_gaps = []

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
            ep_dev, ep_err, ep_wom, ep_spread, ep_gap = [], [], [], [], []
            steps = 0
            term = False

            while steps < self.max_steps and not term:
                robot_wp, block_pred, dev, spread, sel_gap = self._plan(generator)
                ep_dev.append(dev)
                ep_spread.append(spread)
                if sel_gap is not None:
                    ep_gap.append(sel_gap)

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
                n_exec = len(realized_kp)
                e, wom = kp_errors(torch.from_numpy(block_pred[:n_exec]).float(),
                                   torch.from_numpy(np.array(realized_kp)).float())
                ep_err.append(float(e.mean()))
                ep_wom.append(float(wom.mean()))

            num_steps.append(steps)
            coverage.append(float(ep_cov))
            max_coverage.append(float(ep_max_cov))
            success.append(bool(ep_max_cov >= SUCCESS_COVERAGE))
            rigid_dev.append(float(np.mean(np.concatenate(ep_dev))))
            pred_err.append(float(np.mean(ep_err)))
            pred_worst_over_mean.append(float(np.mean(ep_wom)))
            plan_spread.append(float(np.mean(ep_spread)))
            if ep_gap:
                sel_gaps.append({k: float(np.mean([g[k] for g in ep_gap])) for k in ep_gap[0]})

            gap_str = ""
            if sel_gaps:
                gap_str = " | sel gap " + " ".join(f"{k}={v:.3f}" for k, v in sel_gaps[-1].items())
            print(f"[ep {ep_num:03d}] coverage {ep_cov:.3f} | max {ep_max_cov:.3f} | "
                  f"{'SUCCESS' if success[-1] else 'fail'} | {steps} steps | "
                  f"rigid dev {rigid_dev[-1]:.2f} px | pred err {pred_err[-1]:.2f} px"
                  + gap_str, flush=True)

        env.close()

        results = {
            "success_rate": float(np.mean(success)),
            "max_coverage_mean": float(np.mean(max_coverage)),
            "max_coverage_median": float(np.median(max_coverage)),
            "final_coverage_mean": float(np.mean(coverage)),
            "steps_mean": float(np.mean(num_steps)),
            # ! if the predicted T is not rigid at the end of sampling, the coverage number
            # above is meaningless regardless of what it says
            "rigid_dev_px_mean": float(np.mean(rigid_dev)),
            "rigid_dev_px_max": float(np.max(rigid_dev)),
            "pred_vs_realized_kp_err_px": float(np.mean(pred_err)),
            "pred_worst_over_mean": float(np.mean(pred_worst_over_mean)),
            "plan_spread_px": float(np.mean(plan_spread)),
        }
        if sel_gaps:
            results.update({f"sel_gap_{k}": float(np.mean([g[k] for g in sel_gaps]))
                            for k in sel_gaps[0]})
        self._report(results, max_coverage)
        return results


    def _report(self, results, max_coverage):
        cfg_hash = hashlib.md5(json.dumps(self.cfg, sort_keys=True).encode()).hexdigest()[:8]

        print("\n" + "=" * 70)
        print(f"ROLLOUT -- {self.cfg['planner_type']}, {self.cfg['num_episodes']} episodes, "
              f"seed {self.cfg['seed']}, cfg {cfg_hash}")
        print("=" * 70)
        for k, v in results.items():
            print(f"  {k:<30} {v:.4f}")
        print("=" * 70 + "\n")

        os.makedirs(self.cfg["out_dir"], exist_ok=True)
        out = os.path.join(self.cfg["out_dir"],
                           f"rollout_{self.cfg['planner_type']}_seed{self.cfg['seed']}.json")
        with open(out, "w") as f:
            json.dump({"cfg": self.cfg, "cfg_hash": cfg_hash, "results": results,
                       "per_episode_max_coverage": max_coverage}, f, indent=2)
        print(f"[eval] saved {out}")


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

    PushTEval(cfg).eval()


if __name__ == "__main__":
    main()
