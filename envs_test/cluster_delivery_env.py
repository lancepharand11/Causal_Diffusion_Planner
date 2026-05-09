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


    """
     python envs_test/cluster_delivery_env.py --model_type  interleave \
                        --ckpt_path multi_box_planner_ckpts/20260505-2327_4_ddim/epoch_0100.pt \
                        --apply_guidance \
                        --debug_plot_no_guidance \
                        --goal_tolerance 0.02 \
                        --trained_ddp \
                        --render \
                        --seed 8
    """
    
    """
    python envs_test/cluster_delivery_env.py --model_type  interleave \
                        --ckpt_path multi_box_planner_ckpts/20260505-2327_4_ddim/epoch_0100.pt \
                        --goal_tolerance 0.02 \
                        --trained_ddp \
                        --render \
                        --seed 8
    """
    