from dataclasses import dataclass


@dataclass
class EvalConfig:
    """Inference-time / sampling-side knobs shared by both planners."""
    num_inference_steps: int = 50
    ddim_eta: float = 0.0
    grad_max_norm: float = 0.02  # per-sample gradient clipping for guidance
    guidance_scale: float = 6.0
    seed: int = 42


@dataclass
class SequentialEvalConfig(EvalConfig):
    n_refine_steps: int = 5  # post-hoc refinement iterations
    refine_t_frac: float = 0.1  # noise level for refinement Tweedie


@dataclass
class InterleaveEvalConfig(EvalConfig):
    guidance_start_frac: float = 0.25  # only guide once t < frac * T_train
