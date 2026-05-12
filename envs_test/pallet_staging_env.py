"""
Warehouse pallet staging test environment for the causal diffusion planner.

Env: 6 single goal slots arranged around a large central static obstacle —
"chairs around the dinner table". 6 boxes, random positions every episode.

Tests overshoot: each goal sits only 0.03m from the central obstacle wall, so
any push that overshoots the goal pins the box against the obstacle.
"""

from envs_test.multi_box_test_env import MultiBoxTestEnv, run_from_args


class PalletStagingTestEnv(MultiBoxTestEnv):
    DEFAULT_TEST_CFG = "pallet_staging_config.yaml"
    CAPTION = "Pallet Staging Test"
    ENV_LABEL = "Pallet-Staging"


if __name__ == "__main__":
    run_from_args(PalletStagingTestEnv)


    """
    python envs_test/pallet_staging_env.py --model_type interleave \
                        --ckpt_path multi_box_planner_ckpts/20260505-2327_4_ddim/epoch_0100.pt \
                        --apply_guidance \
                        --guidance_method dps \
                        --debug_plot_no_guidance \
                        --goal_tolerance 0.02 \
                        --trained_ddp \
                        --render \
                        --seed 8
    """

    """
    python envs_test/pallet_staging_env.py --model_type interleave \
                        --ckpt_path multi_box_planner_ckpts/20260505-2327_4_ddim/epoch_0100.pt \
                        --goal_tolerance 0.02 \
                        --trained_ddp \
                        --render \
                        --seed 8
    """

    """
    python envs_test/pallet_staging_env.py --model_type compdiffuser \
                        --ckpt_path baselines/CompDiffuser/checkpoints_compdiffuser/20260510-2001_K4_ho4/epoch_0130.pt \
                        --goal_tolerance 0.02 \
                        --trained_ddp \
                        --n_comp 2 --b_s 40 --top_n 10 --probe_b_s 4 --cfg_scale 2.0 \
                        --render \
                        --seed 8
    """
