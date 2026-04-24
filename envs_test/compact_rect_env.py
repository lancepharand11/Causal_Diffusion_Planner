"""
Compact 2x3 rectangle multi-box test environment

Env: 6 fixed goal slots in a 2-wide x 3-tall block, all adjacent
6 boxes w/ random positions every episode
"""

from envs_test.multi_box_test_env import MultiBoxTestEnv, run_from_args


class CompactRectTestEnv(MultiBoxTestEnv):
    DEFAULT_TEST_CFG = "compact_rect_config.yaml"
    CAPTION = "Compact Rect Test"
    ENV_LABEL = "Compact-Rect"


if __name__ == "__main__":
    run_from_args(CompactRectTestEnv)
