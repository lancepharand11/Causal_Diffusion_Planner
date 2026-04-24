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
