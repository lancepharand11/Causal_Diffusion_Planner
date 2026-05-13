"""
U-shape multi-box test environment for the causal diffusion planner.

Env: 8 fixed goal slots in a U (left arm 3x1, bottom row 2, right arm 3x1, open top). 
8 boxes w/ random spawn positions every episode.
"""

from envs_test.multi_box_test_env import MultiBoxTestEnv, run_from_args


class UShapeTestEnv(MultiBoxTestEnv):
    DEFAULT_TEST_CFG = "u_shape_config.yaml"
    CAPTION = "U-Shape Test"
    ENV_LABEL = "U-Shape"


if __name__ == "__main__":
    run_from_args(UShapeTestEnv)
    
    
    """
     python envs_test/U_shape_env.py --model_type interleave \
                        --ckpt_path multi_box_planner_ckpts/20260505-2327_4_ddim/epoch_0100.pt \
                        --apply_guidance \
                        --guidance_method dps \
                        --debug_plot_no_guidance \
                        --goal_tolerance 0.02 \
                        --trained_ddp \
                        --render \
                        --seed 8
    """
