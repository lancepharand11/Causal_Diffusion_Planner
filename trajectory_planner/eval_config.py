from dataclasses import dataclass
from typing import Optional


@dataclass
class EvalConfig:
    """Inference-time / sampling-side knobs shared by both planners."""
    num_inference_steps: int = 50
    ddim_eta: float = 0.0
    # grad_max_norm: float = 0.2  # per-sample gradient clipping for guidance
    guidance_scale: float = 0.15  # used as backup if c_i not set. originally: zeta' for DPS gradient-norm normalization
    # ! IMP: skip the guidance update when total cost is below this threshold.
    # avoids amplifying numerical-noise direction to a unit vector via DPS
    # normalization when the costs are effectively satisfied.
    cost_tol: float = 5e-4
    seed: int = 42
    # ! must match TrainConfig.goal_exclusion_radius of the checkpoint, or the static map
    # differs between train and eval. on the base config so `joint` gets it too
    goal_exclusion_radius: float = 0.1
    # override the checkpoint's no_scene_encoder flag at eval time. None -> use whatever
    # was saved in the checkpoint's model_cfg (or ModelConfig default for legacy ckpts)
    no_scene_encoder: Optional[bool] = False
    # print per-step guidance diagnostics ([push-diag], [guide-diag])
    debug: bool = False


@dataclass
class SequentialEvalConfig(EvalConfig):
    n_refine_steps: int = 5  # post-hoc refinement iterations
    refine_t_frac: float = 0.15  # noise level for refinement Tweedie

    # user set tuning weights
    c_place: Optional[float] = 0.1  # assym overshoot cost on last box position 
    c_pred: Optional[float] = 0.05  # predictive overshoot (if current "velo" continued, would there be overshot?)
    c_coll_b: Optional[float] = 0.2  # box vs placed boxes 
    c_coll_r: Optional[float] = 0.2  # robot vs placed boxes (direct under both methods)
    c_retreat: Optional[float] = 0.2  # robot away from current target box (gated by m_retreat)

    # ******** guidance cost knobs (see energy_functions.py for spec) ********
    # geometry / SDF
    local_map_width: float = 1.0
    goal_exclusion_radius: float = 0.1
    d_margin: float = 0.0  # ! made it 0 since we already dilate the C space 
    # collision (C_coll)
    omega_c: float = 3.0

    # placement (C_place)
    r_g: float = 0.210
    alpha: float = 10.0
    w_under: float = 0.2
    delta: float = 0.1
    # mode indicators
    # both c's here are cos(angle)
    c_align: float = 0.866  # 30 deg
    c_head: float = 0.866
    r_contact: float = 0.2
    r_placed: float = 0.02 + 0.01  # ! = goal tolerance
    # retreat (C_retreat)
    r_clear: float = 0.2


@dataclass
class InterleaveEvalConfig(EvalConfig):
    # 'mpgd': grad wrt x_0, Phase A no_grad, MPGD Eq.8 rescale
    # 'dps': grad wrt x_t (the noisy sample, Phase A WITH grad), then standard
    #         scheduler.step followed by subtracting the gradient. eps_theta
    #         re-smooths every step naturally, so guidance_end_frac is not used
    guidance_method: str = 'dps'

    # guidance window. Active for t in [end_t, start_t) under MPGD
    #   -> for DPS only the start gate is used (end_frac is ignored)
    guidance_start_frac: float = 0.14
    guidance_end_frac: float = 0.0

    # user set tuning weights
    c_place: Optional[float] = 0.1  # assym overshoot cost on last box position 
    c_pred: Optional[float] = 0.05  # predictive overshoot (if current "velo" continued, would there be overshot?)
    c_coll_b: Optional[float] = 0.2  # box vs placed boxes 
    c_coll_r: Optional[float] = 0.2  # robot vs placed boxes (direct under both methods)
    c_retreat: Optional[float] = 0.2  # robot away from current target box (gated by m_retreat)

    # ******** guidance cost knobs (see energy_functions.py for spec) ********
    # geometry / SDF
    local_map_width: float = 1.0
    goal_exclusion_radius: float = 0.1
    d_margin: float = 0.0  # ! made it 0 since we already dilate the C space 
    # collision (C_coll)
    omega_c: float = 3.0

    # placement (C_place)
    r_g: float = 0.2
    alpha: float = 10.0
    w_under: float = 0.2
    delta: float = 0.1
    # mode indicators
    # both c's here are cos(angle)
    c_align: float = 0.866  # 30 deg
    c_head: float = 0.866
    r_contact: float = 0.2
    r_placed: float = 0.02 + 0.01  # ! = goal tolerance
    # retreat (C_retreat)
    r_clear: float = 0.2
