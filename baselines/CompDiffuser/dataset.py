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
    Fixed-horizon sub-chunk sampler for CompDiffuser.

    Each item is one sub-chunk of length horizon from a segment 
        - Segment: the full traj of 1 box to its goal
        - Segments shorter than horizon are dropped 
        - Within a kept segment sub-chunks are enumerated by stride so a long segment makes multiple sub-chunks
            - gives like a different view of the push -> some chunks are navigateTo only and other chunks have the 
            transition from navigateTo and pushBoxToGoal and lastly some chunks are pushBoxToGoal only 

    State per timestep (world frame, 6D):
        [robot_x, robot_y, sin(theta), cos(theta), box_x, box_y]

    Output per item:
        - traj: (horizon, 6) float32 -> sub-chunk in WORLD frame
        - skill_token: (horizon,) int64 -> per-frame skill token (NavigateTo / PushBoxToGoal)
        - is_at_seg_start: () bool -> sub-chunk's first frame == segment's first frame
        - is_at_seg_end: () bool -> sub-chunk's last frame == segment's last frame
    """
    def __init__(self,
                 zarr_path,
                 horizon,
                 h_o,
                 stride=None,
                 seed=42,
                 val_ratio=0.0,
                 max_train_episodes=None):
        super().__init__()
        assert horizon > h_o, f"horizon ({horizon}) must be > h_o ({h_o})"
        self.horizon = int(horizon)
        self.h_o = int(h_o)
        self.t_max = self.horizon  # alias for downstream model code
        self.stride = int(stride) if stride is not None else max(1, self.horizon // 4)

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

        self._segments = self._build_segments(self.train_mask)
        self._index = self._build_window_index(self._segments)

        print(f"[Dataset]: {len(self._index)} sub-chunks across {len(self._segments)} segments "
              f"(horizon={self.horizon}, h_o={self.h_o}, stride={self.stride})")

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set._segments = val_set._build_segments(val_set.val_mask)
        val_set._index = val_set._build_window_index(val_set._segments)
        print(f"[Dataset val]: {len(val_set._index)} sub-chunks across "
              f"{len(val_set._segments)} segments")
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

    def _build_segments(self, episode_mask):
        """
        Identify contiguous target_box_idx runs (one box's full delivery) with
        L >= horizon. Drop segments shorter than horizon.
        """
        target_box_idx = self.replay_buffer['target_box_idx'][:].astype(np.int64)
        eps_ends = self.replay_buffer.episode_ends
        n_eps = len(eps_ends)

        segments = []
        ep_g_start = 0
        n_dropped_short = 0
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
                if L < self.horizon:
                    n_dropped_short += 1
                    continue
                segments.append({
                    'g_start': ep_g_start + seg_l,
                    'g_end': ep_g_start + seg_r,
                    'target_col': tgt + 1,
                    'L': L,
                })

            ep_g_start = ep_g_end

        if n_dropped_short > 0:
            print(f"[Segment filter]: dropped {n_dropped_short} segments shorter than horizon={self.horizon}")
        return segments

    def _build_window_index(self, segments):
        """
        Enumerate (seg_idx, start_offset) for fixed-horizon sub-chunks for stride
        """
        index = []
        
        for seg_idx, seg in enumerate(segments):
            L = seg['L']
            last_offset = L - self.horizon
            offsets = list(range(0, last_offset + 1, self.stride))
            
            if offsets and offsets[-1] != last_offset:
                offsets.append(last_offset)
            elif not offsets:
                offsets = [last_offset]  # L == horizon edge case
            
            for offset in offsets:
                index.append((seg_idx, offset))
        return np.asarray(index, dtype=np.int64)

    def get_normalizer(self, mode='limits', n_samples_max=10000, **kwargs):
        """fit LinearNormalizer per-dim over a stride-sampled subset of sub-chunks"""
        n = min(len(self), n_samples_max)
        stride = max(1, len(self) // max(n, 1))
        all_traj = []
        for idx in range(0, len(self), stride):
            data = self._get_chunk(idx)
            all_traj.append(data['traj'])  # no padding now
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
        seg_idx, offset = self._index[idx]
        seg = self._segments[int(seg_idx)]
        chunk_g_start = seg['g_start'] + int(offset)
        chunk_g_end = chunk_g_start + self.horizon

        all_poses = self.replay_buffer['all_poses'][chunk_g_start:chunk_g_end].astype(np.float32)
        robot_xy = all_poses[:, 0, :2]
        robot_th = all_poses[:, 0, 2]
        box_xy = all_poses[:, seg['target_col'], :2]

        chunk = np.stack([
            robot_xy[:, 0], robot_xy[:, 1],
            np.sin(robot_th), np.cos(robot_th),
            box_xy[:, 0], box_xy[:, 1],
        ], axis=-1).astype(np.float32)  # (horizon, 6)

        skill_labels = self.replay_buffer['skill_label'][chunk_g_start:chunk_g_end]
        skill_tokens = np.full(self.horizon, INVALID_TOKEN, dtype=np.int64)
        for i, lbl in enumerate(skill_labels):
            tok = SKILL_TO_TOKEN.get(str(lbl), INVALID_TOKEN)
            skill_tokens[i] = tok

        is_at_seg_start = (int(offset) == 0)
        is_at_seg_end = (int(offset) + self.horizon == int(seg['L']))

        return {
            'traj': chunk,
            'skill_token': skill_tokens,
            'is_at_seg_start': np.array(is_at_seg_start, dtype=np.bool_),
            'is_at_seg_end': np.array(is_at_seg_end, dtype=np.bool_),
        }

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return dict_apply(self._get_chunk(idx), torch.from_numpy)


if __name__ == "__main__":
    """
    Sanity check: print segment + sub-chunk stats, plot a few sample sub-chunks.

    Example:
        python -m baselines.CompDiffuser.dataset \
            --zarr data/training_episodes/combined_mark_390_418_427.zarr \
            --horizon 16 --h_o 4 --n-samples 6
    """
    import argparse
    import os
    import yaml
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser()
    parser.add_argument("--zarr", type=str, required=True)
    parser.add_argument("--config", type=str,
                        default="envs_training/training_offline_methods/config.yaml")
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--h_o", type=int, default=8)
    parser.add_argument("--stride", type=int, default=None)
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

    ds = Dataset(zarr_path=args.zarr, horizon=args.horizon, h_o=args.h_o,
                 stride=args.stride, seed=args.seed, val_ratio=0.0)

    sample_seed = (args.sample_seed if args.sample_seed is not None
                   else int.from_bytes(os.urandom(4), "big"))
    rng = np.random.default_rng(sample_seed)
    n = min(args.n_samples, len(ds))
    idxs = rng.choice(len(ds), size=n, replace=False)
    print(f"[sample_seed] {sample_seed}  (sampling {n} sub-chunks)")

    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3))
    if n == 1:
        axes = [axes]

    for ax, sub_idx in zip(axes, idxs):
        data = ds._get_chunk(int(sub_idx))
        chunk = data['traj']
        rx, ry = chunk[:, 0], chunk[:, 1]
        bx, by = chunk[:, 4], chunk[:, 5]

        ax.plot(rx, ry, 'b-', lw=1.5, label='robot')
        ax.plot(bx, by, 'r--', lw=1.0, label='box')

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
        seg_align = []
        if data['is_at_seg_start'].item(): seg_align.append('seg_start')
        if data['is_at_seg_end'].item(): seg_align.append('seg_end')
        align_str = ','.join(seg_align) if seg_align else 'mid'
        ax.set_title(f"idx={int(sub_idx)} [{align_str}]", fontsize=8)
        ax.legend(fontsize=6, loc='best')

    fig.suptitle(f"CompDiffuser sub-chunks (horizon={ds.horizon}, h_o={ds.h_o})", fontsize=9)
    fig.tight_layout()
    fig.savefig(args.save_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f"[saved] {args.save_path}")
