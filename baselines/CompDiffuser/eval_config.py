from dataclasses import dataclass


@dataclass
class EvalConfig:
    """Inference-time params"""
    num_inference_steps: int = 200  # DDPM scheduler
    seed: int = 42
