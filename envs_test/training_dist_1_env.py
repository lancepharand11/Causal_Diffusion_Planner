from envs_test.multi_box_test_env import MultiBoxTestEnv, run_from_args


class TrainingDist1TestEnv(MultiBoxTestEnv):
    DEFAULT_TEST_CFG = "training_dist_1_config.yaml"
    CAPTION = "Training Dist 1 Test"
    ENV_LABEL = "Training-Dist-1"


if __name__ == "__main__":
    run_from_args(TrainingDist1TestEnv)
