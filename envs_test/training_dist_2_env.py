from envs_test.multi_box_test_env import MultiBoxTestEnv, run_from_args


class TrainingDist2TestEnv(MultiBoxTestEnv):
    DEFAULT_TEST_CFG = "training_dist_2_config.yaml"
    CAPTION = "Training Dist 2 Test"
    ENV_LABEL = "Training-Dist-2"


if __name__ == "__main__":
    run_from_args(TrainingDist2TestEnv)
