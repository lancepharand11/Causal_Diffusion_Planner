import gymnasium as gym


gym.register(
    id="box-pushing-sam-v0",
    entry_point="envs_training.training_SAM_policy.env:BoxPushSAMEnv",
)
