import math
import torch
import copy
import numpy as np
import pygame
from typing import Dict
from envs_training.training_offline_methods.utils.pytorch_util import dict_apply
from envs_training.training_offline_methods.utils.replay_buffer import ReplayBuffer
from envs_training.training_offline_methods.utils.sampler import (
    SequenceSampler, get_val_mask
)
from trajectory_planner.planner_components.normalizer import LinearNormalizer
from einops import rearrange


def kp_to_pose(kp, canon_kp):
    """
    Keypoints -> the T's 3 real DoF. The block is rigid with a fixed size, so only need a pose

    ! the angle is ABSOLUTE, measured against canon_kp = the T at gym_pusht's own zero
    angle. NOT relative to the goal -> block and goal live in one common frame. The agent
    frame is translation-only, so the angle is identical in world and agent frames and
    only the centroid needs shifting

    args:
        kp: (..., 2N) keypoints. Pass AGENT-FRAME keypoints to get an agent-frame centroid
        canon_kp: (2N,) the T at angle 0

    returns: (..., 4) [x, y, cos, sin]. cos/sin rather than the angle itself so there is
             no wrap at +-pi for the model to regress across
    """
    q = canon_kp.reshape(-1, 2)
    q = q - q.mean(axis=0)
    p = kp.reshape(*kp.shape[:-1], -1, 2)
    cent = p.mean(axis=-2)
    d = p - cent[..., None, :]

    dot = (d * q).sum(axis=(-2, -1))
    crs = (q[:, 0] * d[..., 1] - q[:, 1] * d[..., 0]).sum(axis=-1)  # q x d
    n = np.sqrt(dot ** 2 + crs ** 2)
    n = np.where(n < 1e-8, 1.0, n)
    return np.concatenate([cent, (dot / n)[..., None], (crs / n)[..., None]],
                          axis=-1).astype(np.float32)


def pose_to_kp(pose, canon_kp):
    """
    Inverse of kp_to_pose. Keypoints come back in whatever frame the pose centroid is in

    args:
        pose: (..., 4) [x, y, cos, sin]
        canon_kp: (2N,) the T at angle 0

    returns: (..., 2N) keypoints
    """
    q = canon_kp.reshape(-1, 2)
    q = q - q.mean(axis=0)
    cent, c, s = pose[..., :2], pose[..., 2], pose[..., 3]
    n = np.sqrt(c ** 2 + s ** 2)  # ! renormalize -> the model's cos/sin need not be unit
    n = np.where(n < 1e-8, 1.0, n)
    c, s = (c / n)[..., None], (s / n)[..., None]

    x = c * q[:, 0] - s * q[:, 1]
    y = s * q[:, 0] + c * q[:, 1]
    return (np.stack([x, y], axis=-1) + cent[..., None, :]).reshape(
        *pose.shape[:-1], -1).astype(np.float32)


def read_canon_kp(npz, goal_kp):
    """
    (16,) float32, the T at gym_pusht's zero angle -> the absolute reference every angle
    (block and goal alike) is measured against

    args:
        npz: an already opened np.load handle
        goal_kp: (16,) world frame, used only for the fallback
    """
    if "canon_kp" in npz:
        return npz["canon_kp"].astype(np.float32)

    # ! older npz has no canon_kp -> derive it. The goal sits at exactly +45.000 deg
    # against the env's zero angle, so rotate it back by -45 to recover the ref
    g = goal_kp.reshape(-1, 2)
    g = g - g.mean(axis=0)
    c, s = np.cos(-np.pi / 4.0), np.sin(-np.pi / 4.0)
    return np.stack([c * g[:, 0] - s * g[:, 1],
                     s * g[:, 0] + c * g[:, 1]], axis=-1).reshape(-1).astype(np.float32)


def sample_to_data(agent_pos_window, keypoints_window, goal_kp, obs_step,
                   action_window=None, canon_kp=None) -> dict:
    """
    Single definition of the obs -> model input transform. The dataset and the rollout
    both call this
    args:
        agent_pos_window: (T, 2) agent xy, world. T = full horizon when training, n_obs at rollout
        keypoints_window: (T, 16) block keypoints, world. " "
        goal_kp: (16,) world. Fixed at [256, 256, pi/4] in all demos
        obs_step: index of "now" in the window -> n_obs - 1
        action_window: (T, 2) commanded agent xy, world. Training only -> the rollout has
                       history but no future to predict, so it leaves this None
        canon_kp: (16,) the T at angle 0. Only for the pose target, which is off

    returns:
      diffusion targets
        robot_traj  (T, 2)  robot frame. history = OBSERVED agent xy, future = COMMANDED actions.
        target_traj  (T, 16)  block keypoints, robot frame
      conditioning @ obs_step
        block_kp  (16,)  block keypoints  -> cross-attn tokens
        kp_disp  (16,)  goal_kp - block_kp -> cross-attn tokens
        dist  (1,)  |goal_centroid - block_centroid| -> adaLN
        dist_rb  (1,)  |block_centroid - agent| -> adaLN. ! adaptive_DF only, the two
                 phase planners ignore it. Tells the model how far the push is from
                 starting, which is what its object noise schedule keys off
      bookkeeping
        robot_pos  (2,)  [x, y] WORLD, not a model input. The rollout adds this back to
                   a predicted waypoint to get the world frame action
    """
    if action_window is None:
        robot_traj = agent_pos_window  # rollout -> history only, nothing to predict
    else:
        robot_traj = np.concatenate([
            agent_pos_window[:obs_step + 1],  # (To, 2) what the rollout can observe
            action_window[obs_step:-1],  # (Tp, 2) commands from now on in dataset. dropped last to keep length Tp
        ], axis=0)
    
    target_traj = keypoints_window  # (T, 16), world

    T, kp = target_traj.shape

    robot_xy = robot_traj[obs_step]
    block_kp = target_traj[obs_step]

    kp_disp = goal_kp - block_kp

    robot_traj_rf = robot_traj - robot_xy
    target_traj_rf = (target_traj.reshape(-1, 2) - robot_xy).reshape(T, kp)

    diff = goal_kp.reshape(-1, 2).mean(axis=0) - block_kp.reshape(-1, 2).mean(axis=0)
    dist = np.linalg.norm(x=diff)

    # ! NEW: agent -> block centroid. Same units as dist, and frame independent (the agent
    # frame is translation only) so it is identical in world and robot frame
    diff_rb = block_kp.reshape(-1, 2).mean(axis=0) - robot_xy
    dist_rb = np.linalg.norm(x=diff_rb)

    block_kp_rf = (block_kp.reshape(-1, 2) - robot_xy).reshape(-1)

    return {
       "robot_traj": robot_traj_rf,
       # OLD: pose target -> cos/sin dims took 2x the loss weight and starved the agent head
       # "target_traj": kp_to_pose(target_traj_rf, canon_kp),
       "target_traj": target_traj_rf,
       "block_kp": block_kp_rf,
       "kp_disp": kp_disp,
       "dist": np.array([dist], dtype=np.float32),
       "dist_rb": np.array([dist_rb], dtype=np.float32),
       "robot_pos": robot_xy
    }


class PushTDataset(torch.utils.data.Dataset):
    """
    For all offline diffusion planners 
    
    Output (all unnorm):
        robot_traj: (T, 2) end eff xy, agent frame
        target_traj: (T, 16) 8 keypoints of the T block, agent frame 
        robot_pose: (3, ) [x, y, pi / 2] world frame
        target_pose: (2, ) block keypoint centroid world frame 
        goal_pose: (2, ) goal keypoint centroid world frame 
        goal_keypoints: (16, ) constant across all episodes. world frame 
    """
    def __init__(self,
                 npz_path="pusht/data/pusht_data.npz",
                 horizon=12,  # Full horizon.
                 n_obs=2,
                 pad_before=0,
                 pad_after=0,
                 seed=42,
                 val_ratio=0.0,
                 max_train_episodes=None):
        super().__init__()
        self.n_obs = n_obs
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after

        # no zarr for this since dataset is small
        self.replay_buffer = ReplayBuffer.create_empty_numpy()
        self.all_eps, self.goal_kp, self.canon_kp = self._load_episodes(npz_path)
        for ep in self.all_eps:
            self.replay_buffer.add_episode(ep)

        val_mask = get_val_mask(
            n_episodes=self.replay_buffer.n_episodes,
            val_ratio=val_ratio,
            seed=seed
        )
        train_mask = ~val_mask  # ! check, should be fine
        self.val_mask = val_mask
        self.train_mask = train_mask

        self.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=horizon,
            pad_before=pad_before,
            pad_after=pad_after,
            episode_mask=train_mask
        )
        
    @staticmethod
    def _load_episodes(npz_path):
        """
        Reads the npz built by dump_pusht_data.py -> no lerobot / gym_pusht needed

        return:
            eps: list of per episode dicts
                agent_pos: (L, 2)
                keypoints: (L, 16)
                action: (L, 2)
            goal_kp: (16,) float32, world frame. Fixed at [256, 256, pi/4] in all 206 demos
            canon_kp: (16,) float32, the T at gym_pusht's zero angle -> the absolute
                      reference the block's angle is measured against
        """
        d = np.load(npz_path)

        agent_pos = d["agent_pos"].astype(np.float32)
        keypoints = d["keypoints"].astype(np.float32)
        action = d["action"].astype(np.float32)
        episode_ends = d["episode_ends"]

        eps = []
        start = 0
        for end in episode_ends:
            end = int(end)
            eps.append({
                "agent_pos": agent_pos[start:end],
                "keypoints": keypoints[start:end],
                "action": action[start:end],
            })
            start = end

        goal_kp = d["goal_kp"].astype(np.float32)

        return eps, goal_kp, read_canon_kp(d, goal_kp)

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=self.horizon,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
            episode_mask=self.val_mask
        )
        return val_set

    def get_normalizer(self, mode='gaussian', n_windows=10000, **kwargs):
        """
        Fit on robot frame quantities 
        """
        n_samples = min(len(self.sampler), n_windows)
        stride = max(1, len(self.sampler) // n_samples)
        # obs_step = self.n_obs - 1
        
        robot_traj_all = []
        target_traj_all = []
        kp_disp_all = []

        for idx in range(0, len(self.sampler), stride):
            sample = self._sample_to_data(self.sampler.sample_sequence(idx))
            robot_traj = sample["robot_traj"]  # (T, 2), robot
            target_traj = sample["target_traj"]  # (T, 16), robot
            kp_disp = sample["kp_disp"]  #  (16,) this is a delta and is frame ind ().
            # dist = sample["dist"]
            
            # T, kp = target_traj.shape
            
            # # convert to robot frame
            # robot_xy = robot_traj[obs_step]
            # robot_traj_rf = robot_traj - robot_xy
            # target_traj_rf = (target_traj.reshape(-1, 2) - robot_xy).reshape(T, kp)
            # # kp_disp_rf = (kp_disp.reshape(-1, 2) - robot_xy).reshape(T, kp)
            
            kp_disp_all.append(kp_disp)
            target_traj_all.append(target_traj)
            robot_traj_all.append(robot_traj)
        
        robot_traj = np.vstack(robot_traj_all)
        target_traj = np.vstack(target_traj_all)
        kp_disp = np.vstack(kp_disp_all)
        
        # pool for fitting -> since x and y on same scale in env, want the same norm stats
        robot_traj = robot_traj.reshape(-1, 1)
        target_traj = target_traj.reshape(-1, 1)
        kp_disp = kp_disp.reshape(-1, 1)

        # pooling kp_disp and block_kp since block_kp + disp = goal kp (use same scale)
        pooled_kp = np.concatenate((target_traj, kp_disp), axis=0)

        normalizer = LinearNormalizer()
        normalizer.fit({
            "robot_traj": robot_traj,
            "target_traj": pooled_kp,
            "block_kp": pooled_kp,
            "kp_disp": pooled_kp,
            "dist": pooled_kp,
            # ! dist_rb is (1,) like dist -> same single pooled scale, so both distances
            # stay comparable to each other and to the keypoints. Offset zeroed below
            # since both are magnitudes, not signed coords
            "dist_rb": pooled_kp,
        }, last_n_dims=1, mode=mode)

        for key in ("kp_disp", "dist", "dist_rb"):
            normalizer.params_dict[key]["offset"].data.zero_()
        
        return normalizer

    def _sample_to_data(self, sample : dict) -> dict:
        """
        Thin wrapper -> unpacks a sampler window and hands it to sample_to_data.
        See that function for the returned keys
        """
        return sample_to_data(
            agent_pos_window=sample["agent_pos"],  # (T, 2) world
            keypoints_window=sample["keypoints"],  # (T, 16) world
            goal_kp=self.goal_kp,
            obs_step=self.n_obs - 1,  # current step
            canon_kp=self.canon_kp,
            action_window=sample["action"],  # (T, 2) world -> the future half of robot_traj
        )

    def __getitem__(self, index) -> Dict[str, torch.Tensor]:
        data = self._sample_to_data(self.sampler.sample_sequence(index))
        return dict_apply(data, torch.from_numpy)

    def __len__(self) -> int:
        return len(self.sampler)

    def visualize_item(self, idx, save_path="pusht_item.png"):
        """
        claude 
        
        Render one window and confirm by eye:
            - the 8 block keypoints form a correct T (not mirrored, not scrambled)
            - the goal keypoints form a T at pi/4
            - the block moves toward the goal across the window
            - the agent sits at the origin of the agent-frame plot by construction

        Draw keypoints in index order with a line connecting them. A scrambled
        ordering looks like a valid point cloud but an obviously wrong polygon --
        that is the failure this catches.

        Pair with the numeric check in get_normalizer (normalized pairwise distances
        == raw * scale). Both pass -> P0 done.
        """
        import matplotlib.pyplot as plt

        data = self._sample_to_data(self.sampler.sample_sequence(idx))
        obs_step = self.n_obs - 1

        robot_traj = np.asarray(data["robot_traj"])                    # (T, 2)
        target_traj = np.asarray(data["target_traj"]).reshape(-1, 8, 2)  # (T, 8, 2)
        block_kp = np.asarray(data["block_kp"]).reshape(8, 2)
        kp_disp = np.asarray(data["kp_disp"]).reshape(8, 2)

        # goal in robot frame is reachable only through block_kp + kp_disp -- if the
        # goal T renders correctly here, kp_disp is consistent with block_kp
        goal_kp = block_kp + kp_disp

        fig, ax = plt.subplots(figsize=(7, 7))

        def draw_poly(pts, color, label, lw=2.0, alpha=1.0):
            loop = np.concatenate([pts, pts[:1]], axis=0)  # close it
            ax.plot(loop[:, 0], loop[:, 1], '-o', color=color,
                    lw=lw, ms=4, alpha=alpha, label=label)

        draw_poly(block_kp, 'tab:blue', 'block @ obs_step')
        draw_poly(target_traj[-1], 'tab:cyan', 'block @ end of window', lw=1.5, alpha=0.6)
        draw_poly(goal_kp, 'tab:green', 'goal')

        # index labels: a scrambled ordering is a plausible point cloud but an
        # obviously wrong polygon, and mismatched labels localize which pair swapped
        for i, (x, y) in enumerate(block_kp):
            ax.annotate(str(i), (x, y), color='tab:blue', fontsize=8,
                        xytext=(3, 3), textcoords='offset points')
        for i, (x, y) in enumerate(goal_kp):
            ax.annotate(str(i), (x, y), color='tab:green', fontsize=8,
                        xytext=(3, 3), textcoords='offset points')

        # per-keypoint displacement: corner i must land on goal corner i
        ax.quiver(block_kp[:, 0], block_kp[:, 1], kp_disp[:, 0], kp_disp[:, 1],
                  angles='xy', scale_units='xy', scale=1,
                  color='gray', width=0.003, alpha=0.7)

        centroid_path = target_traj.mean(axis=1)
        ax.plot(centroid_path[:, 0], centroid_path[:, 1], '--',
                color='tab:blue', lw=1, label='block centroid path')
        ax.plot(robot_traj[:, 0], robot_traj[:, 1], '-',
                color='tab:red', lw=1, label='agent path')
        ax.plot(0, 0, 'x', color='k', ms=10, mew=2, label='agent @ obs_step (origin)')

        # the frame convention is wrong if this is not the origin
        assert np.allclose(robot_traj[obs_step], 0.0, atol=1e-5), \
            f"robot_traj[obs_step] = {robot_traj[obs_step]}, expected 0"

        ax.set_aspect('equal')
        ax.invert_yaxis()  # pusht y grows downward -> match the env render
        ax.legend(fontsize=8, loc='best')
        ax.set_title(f"idx={idx}   dist={float(np.asarray(data['dist'])):.1f}")
        fig.tight_layout()
        fig.savefig(save_path, dpi=120, bbox_inches='tight')
        plt.close(fig)
        print(f"[visualize_item] saved {save_path}")
