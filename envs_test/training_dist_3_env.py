from envs_test.multi_box_test_env import MultiBoxTestEnv, run_from_args


class TrainingDist3TestEnv(MultiBoxTestEnv):
    DEFAULT_TEST_CFG = "training_dist_3_config.yaml"
    CAPTION = "Training Dist 3 Test"
    ENV_LABEL = "Training-Dist-3"


if __name__ == "__main__":
    run_from_args(TrainingDist3TestEnv)
