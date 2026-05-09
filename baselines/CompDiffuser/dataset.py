import torch
import copy
import numpy as np
from typing import Dict
from envs_training.training_offline_methods.utils.pytorch_util import dict_apply
from envs_training.training_offline_methods.utils.replay_buffer import ReplayBuffer
from envs_training.training_offline_methods.utils.sampler import get_val_mask, downsample_mask
from trajectory_planner.planner_components.normalizer import LinearNormalizer
from skills.vocab import DEFAULT_SKILL_VOCAB

SKILL_TO_TOKEN = {name: i for i, name in enumerate(DEFAULT_SKILL_VOCAB)}
INVALID_TOKEN = -1


class Dataset(torch.utils.data.Dataset):
    """
    CompDiffuser training dataset

    A "full trajectory" = contiguous run of target_box_idx in the zarr (one box's
    NavigateTo + PushBoxToGoal + reverse-disengage, bounded by box_placed events
    in collector.py). Each full traj of length L is divided into K overlapping
    chunks per the paper: T = (L + (K-1)*h_o) / K, stride = T - h_o.
    K and h_o are hyperparams; chunk length T varies per segment.

    Each item is one of these K chunks, padded to t_max for batching. Padded
    positions are flagged via valid_len (model derives a key_padding_mask).

    State per timestep (world frame, 6D):
        [robot_x, robot_y, sin(theta), cos(theta), box_x, box_y]
    where box_x/box_y are for the segment's target box, theta for the robot.

    No env conditioning, just like in the paper. Start and goal of full traj are
    inpainted at inference (planner.py concern).

    Output:
        - traj: (t_max, 6) float32 -> chunk in WORLD frame, zero-padded after valid_len
        - valid_len: () int64 -> # of real frames (T) in this chunk
        - k_idx: () int64 -> chunk's position in K (0..K-1) -> 0 means first, K-1 means last
        - skill_token: (t_max,) int64 -> per-frame skill token (NavigateTo / PushBoxToGoal),
            INVALID for padded frames. lets the planner mask box loss during NavigateTo
    """
    def __init__(self,
                 zarr_path,
                 K,
                 h_o,
                 t_max=None,
                 seed=42,
                 val_ratio=0.0,
                 max_train_episodes=None):
        super().__init__()
        assert K >= 1
        assert h_o >= 0
        self.K = int(K)
        self.h_o = int(h_o)

        self.replay_buffer = ReplayBuffer.copy_from_path(
            zarr_path, keys=['all_poses', 'target_box_idx', 'skill_label'])

        val_mask = get_val_mask(
            n_episodes=self.replay_buffer.n_episodes,
            val_ratio=val_ratio,
            seed=seed)
        train_mask = ~val_mask
        train_mask = downsample_mask(
            mask=train_mask, max_n=max_train_episodes, seed=seed)

        valid_eps_mask = self._get_valid_episode_mask()
        self.train_mask = train_mask & valid_eps_mask
        self.val_mask = val_mask & valid_eps_mask

        self._segments, self._index = self._build_chunk_index(self.train_mask)

        # auto t_max = max chunk length across kept segments, or override
        max_T = max((seg['T'] for seg in self._segments), default=0)
        if t_max is None:
            self.t_max = int(max_T)
        else:
            assert t_max >= max_T, f"t_max={t_max} < max_T={max_T} in data"
            self.t_max = int(t_max)

        print(f"[Dataset]: {len(self._index)} chunks across {len(self._segments)} segments "
              f"(K={self.K}, h_o={self.h_o}, t_max={self.t_max})")

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set._segments, val_set._index = val_set._build_chunk_index(val_set.val_mask)
        max_T = max((seg['T'] for seg in val_set._segments), default=0)
        val_set.t_max = max(self.t_max, int(max_T))  # share t_max with train so shapes match
        print(f"[Dataset val]: {len(val_set._index)} chunks across {len(val_set._segments)} segments")
        return val_set

    def _get_valid_episode_mask(self, max_xy_delta: float = 1.0):
        """drop teleporting episodes (robot xy delta > threshold between frames)"""
        all_poses = self.replay_buffer['all_poses'][:]
        eps_ends = self.replay_buffer.episode_ends
        n_eps = len(eps_ends)
        valid = np.ones(n_eps, dtype=bool)

        ep_g_start = 0
        for ep_idx in range(n_eps):
            ep_g_end = int(eps_ends[ep_idx])
            ep_poses = all_poses[ep_g_start:ep_g_end]
            robot_deltas = ep_poses[1:, 0, :2] - ep_poses[:-1, 0, :2]
            if (np.abs(robot_deltas) > max_xy_delta).any():
                valid[ep_idx] = False
            ep_g_start = ep_g_end

        n_bad = (~valid).sum()
        print(f"[Episode filter]: removed {n_bad} teleporting episodes")
        return valid

    def _build_chunk_index(self, episode_mask):
        """
        find full-trajectory segments (contiguous target_box_idx, target_idx >= 0),
        compute T and stride per segment, drop segments with L < h_o + K (stride < 1),
        and emit K (segment_idx, k) entries per kept segment.

        return:
            - segments: list of dicts {g_start, g_end, target_col, T, stride}
            - index: (N, 2) int64 array of (segment_idx, k) entries
        """
        target_box_idx = self.replay_buffer['target_box_idx'][:].astype(np.int64)
        eps_ends = self.replay_buffer.episode_ends
        n_eps = len(eps_ends)

        segments = []
        index = []

        ep_g_start = 0
        for ep_idx in range(n_eps):
            ep_g_end = int(eps_ends[ep_idx])
            if not episode_mask[ep_idx]:
                ep_g_start = ep_g_end
                continue

            ep_target = target_box_idx[ep_g_start:ep_g_end]
            if len(ep_target) == 0:
                ep_g_start = ep_g_end
                continue

            change = np.where(np.diff(ep_target) != 0)[0] + 1
            bounds = np.concatenate([[0], change, [len(ep_target)]])

            for i in range(len(bounds) - 1):
                seg_l = bounds[i]
                seg_r = bounds[i+1]
                tgt = int(ep_target[seg_l])
                if tgt < 0:
                    continue
                L = seg_r - seg_l
                # need L >= h_o + K so stride = (L - h_o) // K >= 1
                if L < self.h_o + self.K:
                    continue

                stride = (L - self.h_o) // self.K
                T = stride + self.h_o

                seg_idx = len(segments)
                segments.append({
                    'g_start': ep_g_start + seg_l,
                    'g_end': ep_g_start + seg_r,
                    'target_col': tgt + 1,
                    'T': T,
                    'stride': stride,
                })
                for k in range(self.K):
                    index.append((seg_idx, k))

            ep_g_start = ep_g_end

        return segments, np.asarray(index, dtype=np.int64)

    def get_normalizer(self, mode='limits', n_samples_max=10000, **kwargs):
        """fit LinearNormalizer per-dim over the valid (non-padded) chunk frames"""
        n = min(len(self), n_samples_max)
        stride = max(1, len(self) // max(n, 1))
        all_traj = []
        for idx in range(0, len(self), stride):
            data = self._get_chunk(idx)
            all_traj.append(data['traj'][:data['valid_len']])  # drop pad
        all_traj = np.concatenate(all_traj, axis=0)

        labels = ['x', 'y', 'sin', 'cos', 'box_x', 'box_y']
        for i, ax in enumerate(labels):
            col = all_traj[:, i]
            print(f"  [dataset stats] traj.{ax}: min={col.min():.4f}, "
                  f"max={col.max():.4f}, mean={col.mean():.4f}, std={col.std():.4f}")

        normalizer = LinearNormalizer()
        normalizer.fit(data={'traj': all_traj}, last_n_dims=1, mode=mode, **kwargs)
        return normalizer

    def _get_chunk(self, idx: int) -> Dict[str, np.ndarray]:
        seg_idx, k = self._index[idx]
        seg = self._segments[int(seg_idx)]
        T = seg['T']
        stride = seg['stride']
        chunk_g_start = seg['g_start'] + int(k) * stride
        chunk_g_end = chunk_g_start + T

        all_poses = self.replay_buffer['all_poses'][chunk_g_start:chunk_g_end].astype(np.float32)
        robot_xy = all_poses[:, 0, :2]
        robot_th = all_poses[:, 0, 2]
        box_xy = all_poses[:, seg['target_col'], :2]

        chunk = np.stack([
            robot_xy[:, 0], robot_xy[:, 1],
            np.sin(robot_th), np.cos(robot_th),
            box_xy[:, 0], box_xy[:, 1],
        ], axis=-1).astype(np.float32)  # (T, 6)

        traj = np.zeros((self.t_max, 6), dtype=np.float32)
        traj[:T] = chunk

        # per-frame skill tokens (NavigateTo / PushBoxToGoal). pad slots get INVALID
        skill_labels = self.replay_buffer['skill_label'][chunk_g_start:chunk_g_end]
        skill_tokens = np.full(self.t_max, INVALID_TOKEN, dtype=np.int64)
        for i, lbl in enumerate(skill_labels):
            tok = SKILL_TO_TOKEN.get(str(lbl), INVALID_TOKEN)
            skill_tokens[i] = tok

        return {
            'traj': traj,
            'valid_len': np.array(T, dtype=np.int64),
            'k_idx': np.array(int(k), dtype=np.int64),
            'skill_token': skill_tokens,
        }

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return dict_apply(self._get_chunk(idx), torch.from_numpy)


if __name__ == "__main__":
    """
    Sanity check: print segment + chunk stats, plot a few sample full
    trajectories with their K chunk boundaries marked

    Example:
        python -m baselines.CompDiffuser.dataset \
            --zarr data/training_episodes/combined_mark_390_418_427.zarr \
            --K 4 --h_o 4 --n-samples 6
    """
    import argparse
    import os
    import yaml
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser()
    parser.add_argument("--zarr", type=str, required=True)
    parser.add_argument("--config", type=str,
                        default="envs_training/training_offline_methods/config.yaml")
    parser.add_argument("--K", type=int, default=4)
    parser.add_argument("--h_o", type=int, default=4)
    parser.add_argument("--n-samples", type=int, default=6)
    parser.add_argument("--save-path", type=str, default="compdiff_chunks.png")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-seed", type=int, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    hw = float(cfg["arena"]["width"]) / 2
    hh = float(cfg["arena"]["height"]) / 2
    t = float(cfg["arena"]["wall_thickness"])

    ds = Dataset(zarr_path=args.zarr, K=args.K, h_o=args.h_o,
                 seed=args.seed, val_ratio=0.0)

    sample_seed = (args.sample_seed if args.sample_seed is not None
                   else int.from_bytes(os.urandom(4), "big"))
    rng = np.random.default_rng(sample_seed)
    n = min(args.n_samples, len(ds._segments))
    seg_idxs = rng.choice(len(ds._segments), size=n, replace=False)
    print(f"[sample_seed] {sample_seed}  (sampling {n} segments)")

    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3))
    if n == 1:
        axes = [axes]

    for ax, si in zip(axes, seg_idxs):
        seg = ds._segments[int(si)]
        L = seg['g_end'] - seg['g_start']
        T = seg['T']
        stride = seg['stride']
        all_poses = ds.replay_buffer['all_poses'][seg['g_start']:seg['g_end']].astype(np.float32)
        rx = all_poses[:, 0, 0]; ry = all_poses[:, 0, 1]
        bx = all_poses[:, seg['target_col'], 0]; by = all_poses[:, seg['target_col'], 1]

        ax.plot(rx, ry, 'b-', lw=1.5, label='robot')
        ax.plot(bx, by, 'r--', lw=1.0, label='box')

        # K chunk boundaries -> chunk_k spans [k*stride, k*stride + T) so the
        # interesting boundary positions are k*stride for k=1..K-1 and the end k*stride+T
        b_idxs = [k * stride for k in range(1, ds.K)] + [(ds.K - 1) * stride + T - 1]
        b_idxs = [i for i in b_idxs if 0 <= i < L]
        ax.scatter(rx[b_idxs], ry[b_idxs], c='b', marker='o', s=30, zorder=5,
                   edgecolors='k', linewidths=0.5, label='chunk boundary')
        ax.scatter(bx[b_idxs], by[b_idxs], c='r', marker='o', s=30, zorder=5,
                   edgecolors='k', linewidths=0.5)

        ax.scatter(rx[0], ry[0], c='lime', marker='*', s=140, zorder=6,
                   edgecolors='k', linewidths=0.6, label='q_s')
        ax.scatter(rx[-1], ry[-1], c='magenta', marker='*', s=140, zorder=6,
                   edgecolors='k', linewidths=0.6, label='q_g')
        ax.scatter(bx[0], by[0], c='lime', marker='*', s=140, zorder=6,
                   edgecolors='k', linewidths=0.6)
        ax.scatter(bx[-1], by[-1], c='magenta', marker='*', s=140, zorder=6,
                   edgecolors='k', linewidths=0.6)

        ax.set_xlim(-hw - t, hw + t)
        ax.set_ylim(-hh - t, hh + t)
        ax.axhline(-hh, color='k', lw=0.5); ax.axhline(hh, color='k', lw=0.5)
        ax.axvline(-hw, color='k', lw=0.5); ax.axvline(hw, color='k', lw=0.5)
        ax.set_aspect('equal')
        ax.set_title(f"seg={int(si)} L={L} T={T} stride={stride}", fontsize=8)
        ax.legend(fontsize=6, loc='best')

    fig.suptitle(f"CompDiffuser segments (K={ds.K}, h_o={ds.h_o})", fontsize=9)
    fig.tight_layout()
    fig.savefig(args.save_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f"[saved] {args.save_path}")
