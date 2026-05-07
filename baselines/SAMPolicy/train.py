"""
SAM training entry point. Invoked from train_script.sh on the cluster:
    python baselines/SAMPolicy/train.py --job_id ${SLURM_JOB_ID}
"""

import argparse

from baselines.SAMPolicy.policy import BoxPushSAM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job_id", required=True,
                        help="SLURM job id; used to namespace the checkpoint dir")
    parser.add_argument("--config_file", default=None,
                        help="path to env config yaml; defaults to training_SAM_policy/config.yaml")
    parser.add_argument("--model_name", default="sam_model",
                        help="name prefix for saved model + checkpoint files")
    args = parser.parse_args()

    policy = BoxPushSAM(model_name=args.model_name, cfg=args.config_file)
    policy.train(job_id=args.job_id)


if __name__ == "__main__":
    main()
