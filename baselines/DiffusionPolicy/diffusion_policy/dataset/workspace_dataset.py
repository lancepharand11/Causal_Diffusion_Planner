import torch
import copy
import numpy as np
from einops import rearrange
from pathlib import Path
from diffusion_policy.dataset.base_dataset import *
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.sampler import (
    SequenceSampler, get_val_mask, downsample_mask
)
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.common.normalize_util import get_image_range_normalizer


class WorkspaceDataset(BaseImageDataset):
    """
    Read zarr data and put in form for training
    """
    def __init__(self,
                 zarr_path,
                 horizon=1,
                 pad_before=0,
                 pad_after=0,
                 seed=42,
                 val_ratio=0.0,
                 max_train_episodes=None
                 ):
    
        super().__init__()
        self.replay_buffer = ReplayBuffer.copy_from_path(
            zarr_path, keys=['rgb', 'all_poses'])
        val_mask = get_val_mask(
            n_episodes=self.replay_buffer.n_episodes, 
            val_ratio=val_ratio,
            seed=seed)
        train_mask = ~val_mask
        train_mask = downsample_mask(
            mask=train_mask, 
            max_n=max_train_episodes, 
            seed=seed)

        self.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer, 
            sequence_length=horizon,
            pad_before=pad_before, 
            pad_after=pad_after,
            episode_mask=train_mask)
        self.train_mask = train_mask
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer, 
            sequence_length=self.horizon,
            pad_before=self.pad_before, 
            pad_after=self.pad_after,
            episode_mask=~self.train_mask
            )
        val_set.train_mask = ~self.train_mask
        return val_set

    def get_normalizer(self, mode='limits', **kwargs):
        act_arr = self.replay_buffer['all_poses'][:, 0, :]  # (N, 3) robot pose only

        normalizer = LinearNormalizer()
        normalizer.fit(data={'robot_pose': act_arr}, last_n_dims=1, mode=mode, **kwargs)
        normalizer['image'] = get_image_range_normalizer()
        return normalizer

    def __len__(self) -> int:
        return len(self.sampler)

    def _sample_to_data(self, sample):
        # agent_pos = sample['state'][:,:2].astype(np.float32) # (agent_posx2, block_posex3)
        # image = np.moveaxis(sample['img'],-1,1)/255
        print("sample shape:", sample['rgb'].shape)
        image = rearrange(sample['rgb'].astype(np.float32) / 255.0, "t h w c -> t c h w")
        robot_pose = sample['all_poses'][:, 0, :].astype(np.float32)  # (T, 3) robot pose only

        data = {
            'obs': {
                'image': image, # T, 4, H, W
                # 'agent_pos': agent_pos, # T, 2
            },
            'robot_pose': robot_pose
        }
        return data
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.sampler.sample_sequence(idx)
        data = self._sample_to_data(sample)
        torch_data = dict_apply(data, torch.from_numpy)
        return torch_data


def test():
    import os
    zarr_path = os.path.expanduser('data_combined/merged.zarr')
    dataset = WorkspaceDataset(zarr_path, horizon=4, val_ratio=0.1)
    first = dataset[0]
    normalizer = dataset.get_normalizer()
    print(first['obs']['image'].shape, first['robot_pose'].shape)

    nactions = normalizer['robot_pose'].normalize(dataset.replay_buffer['all_poses'][:, 0, :])
    diff = np.diff(nactions, axis=0)
    dists = np.linalg.norm(np.diff(nactions, axis=0), axis=-1)
    
    print(1)


if __name__ == "__main__":
    test()
