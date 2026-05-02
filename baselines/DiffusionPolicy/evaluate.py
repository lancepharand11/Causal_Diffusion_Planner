import os
import numpy as np

import torch
import gymnasium as gym
from pathlib import Path
from collections import deque
from dataclasses import dataclass
from einops import rearrange, reduce

@dataclass
class EvalConfig:
    zarr_path: Path = Path("data/area_clearing/replay.zarr")
    horizon: int = 16
    n_obs_steps: int = 4
    n_action_steps: int = 8
    obs_as_global_cond: bool = True
    scheduler_steps: int = 100
    scheduler_beta_schedule: str = "squaredcos_cap_v2"
    seed: int = 42

def evaluate(cls, 
    model_path: str,
    num_eps: int, 
    trained_DDP : bool,
    env_type="area-clearing-v0", 
    config=None,
    eval_cfg=EvalConfig(),
    ):
        
    assert eval_cfg.n_action_steps <= eval_cfg.horizon - (eval_cfg.n_obs_steps - 1), "Need to follow: n_action_steps <= horizon - (n_obs_steps - 1)"
    
    # set seeds
    np.random.seed(eval_cfg.seed)
    torch.manual_seed(eval_cfg.seed)
    torch.cuda.manual_seed_all(eval_cfg.seed)   
    
    # config env
    env = gym.make(env_type, config)
    env = env.unwrapped
        
    # load policy
    policy, _ = cls.from_checkpoint(model_path, eval_cfg, trained_DDP=trained_DDP)
    
    def count_params(module : torch.nn.Module):
        total = sum(p.numel() for p in module.parameters() if p.requires_grad)
        return total
    
    print(f"Total number of params (Encoder + UNet): {count_params(policy.model) + count_params(policy.obs_encoder)}")
    
    # put policy in eval mode
    policy.model.eval()
    policy.obs_encoder.eval()
    policy.ema_model.eval()
        
    # metric = TaskDrivenMetric(alg_name="Diffusion_Policy", robot_mass=env.cfg.agent.mass)
    rewards_list = []
    
    # need to collect To observations first
    To = policy.n_obs_steps
    obs_buffer = deque(maxlen=To)
    
    for eps in range(num_eps):
        print(f"Episode #{eps + 1}")
        obs, info = env.reset(eval_cfg.seed)
        # metric.reset(info)
            
        done = truncated = False
        eps_reward = 0.0 
        
        # ! Just append the first obs To times (may need to change this?)
        # ! maybe do random walks To times in the beginning? 
        for _ in range(To):
            obs_buffer.append(obs)
            
        while True:
            obs_stack = np.stack(obs_buffer, axis=0)  # shape: (To, H, W, C)
            obs_stack = torch.from_numpy(obs_stack).to(device=policy.device)
            obs_stack = rearrange(obs_stack, "t h w c -> t c h w")
            obs_stack = obs_stack / 255.0  # preprocessing step done in area_clearing_dataset
            obs_stack = obs_stack[None, ...]  # add batch axis since it's expected 
            
            # NOTE: normalizing is handled within policy, so no need to do it here 
            obs_dict = {"image" : obs_stack}
            
            with torch.no_grad():            
                action_dict = policy.act(obs_dict=obs_dict)
                action = action_dict['action'][0][0]
            
            action = action.detach().cpu().numpy()

            obs, reward, terminate, trunc, info = env.step(action)
            # metric.update(info=info, reward=reward, eps_complete=(terminate or trunc))
            
            eps_reward += reward
            done = terminate
            truncated = trunc
            env.render()
            # add new obs to buffer
            obs_buffer.append(obs)
            
            if done or truncated:
                obs_buffer.clear()
                rewards_list.append(eps_reward)
                break
        
    env.close()
    # metric.plot_scores(save_fig_dir=os.path.expanduser("~/BenchNPIN/benchnpin/baselines/area_clearing/diffusion_policy"))
    return
    # return metric.success_rates, metric.efficiency_scores, metric.effort_scores, metric.rewards, "Diffusion Policy"

# if __name__ == "__main__":
#     evaluate()