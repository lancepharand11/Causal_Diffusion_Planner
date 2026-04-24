from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple


# shared by both sequential and interleave diffusion 
@dataclass
class EvalConfig:
    horizon : int = 6  # n_obs_steps + n_future_steps
    n_obs_steps : int = 2
    num_train_timesteps : int = 1000  # ! IMP: should match training
    num_inference_steps : int = 200
    scheduler_beta_schedule : str = "squaredcos_cap_v2"
    ddim_eta : float = 0.0
    guidance_start_frac : float = 0.5  # used in interleave only 
    grad_max_norm : float = 1.0  # per-sample gradient clipping
    n_refine_steps : int = 5  # post-hoc refinement iterations, used in sequential only 
    refine_t_frac : float = 0.1  # noise level for refinement Tweedie, used in sequential only 
    seed : int = 42
