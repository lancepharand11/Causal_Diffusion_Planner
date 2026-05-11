from dataclasses import dataclass


@dataclass
class EvalConfig:
    """Inference-time params"""
    num_inference_steps: int = 100  # DDIM scheduler
    ddim_eta: float = 0.0
    # initial-noise temperature 
    var_temp: float = 1.0
    cfg_scale: float = 0.0
    seed: int = 42
