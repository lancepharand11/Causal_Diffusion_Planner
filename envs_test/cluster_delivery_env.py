"""
Spread-clusters multi-box test environment for the causal diffusion planner

Env: 6 fixed goal slots in three 2x1 clusters spread across the arena with a large 
static obstacle in the center. 6 boxes, random positions every episode
"""

from envs_test.multi_box_test_env import MultiBoxTestEnv, run_from_args


class ClusterDeliveryTestEnv(MultiBoxTestEnv):
    DEFAULT_TEST_CFG = "cluster_delivery_config.yaml"
    CAPTION = "Cluster Delivery Test"
    ENV_LABEL = "Cluster-Delivery"


if __name__ == "__main__":
    run_from_args(ClusterDeliveryTestEnv)
