#!/bin/bash
#SBATCH --job-name=diffusion_policy_baseline
#SBATCH --nodes=1
#SBATCH --tasks-per-node=2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=48:00:00
#SBATCH --mail-user=l2pharan@uwaterloo.ca
#SBATCH --mail-type=ALL

# from: https://github.com/PrincetonUniversity/multi_gpu_training/tree/main/02_pytorch_ddp
# the 3 variables below are used to create the DDP process group
# NOTE: 3rd var MASTER_PORT was just set as a random number in the training.py script
export WORLD_SIZE=$(($SLURM_NNODES * $SLURM_NTASKS_PER_NODE))
echo "WORLD_SIZE="$WORLD_SIZE

# master_addr=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_ADDR=$(hostname)
echo "MASTER_ADDR="$MASTER_ADDR

# which gpu node was used
echo "Running on host" $(hostname)
echo "Job ID: ${SLURM_JOB_ID}"
echo "Submit dir: ${SLURM_SUBMIT_DIR}"

REPO_ROOT="$SLURM_SUBMIT_DIR"   # project root (submit from Temporal_diffusion/)
PKG_DIR="$SLURM_SUBMIT_DIR/baselines/DiffusionPolicy"

cd $SLURM_SUBMIT_DIR

# ! Don't purge on killarney
# module purge
module load python/3.10
module load gcc opencv

# create the virtual env on each node
# from: https://docs.alliancecan.ca/wiki/Python#Installing_packages
srun --ntasks=$SLURM_NNODES --tasks-per-node=1 bash << 'EOF'
virtualenv --no-download "$SLURM_TMPDIR/env"
source "$SLURM_TMPDIR/env/bin/activate"

pip install --no-index --upgrade pip
pip install --no-index "setuptools<82"
# Pre-install torch/torchvision BEFORE requirements.txt -> requirements.txt leaves them
# unpinned so pip would otherwise grab torch 2.12 (CUDA 13.x, needs driver 580+) and
# silently fall back to CPU. Pin to 2.6 -> CUDA <= 12.6, works on driver 570 (CUDA 12.8)
pip install --no-index "torch==2.6.0+computecanada" "torchvision==0.21.0+computecanada"
pip install --no-index -r trajectory_planner/requirements.txt
# pip install --no-index --force-reinstall "setuptools<82"

# transfer data to the compute node's local storage, recommended from alliance docs
# ! IMP: zarr must have next_push_goal precomputed -> run preprocess_next_push_goal.py once
DATA_SRC="/home/lancep11/projects/aip-sl2smith/lancep11/training_Causal_Planner/data/training_episodes/combined_final_500.zarr"
DATA_DST="$SLURM_TMPDIR/replay.zarr"
rsync -a "$DATA_SRC/" "$DATA_DST/"
EOF

# activate only on main node, from alliance docs
# module load gcc opencv
source $SLURM_TMPDIR/env/bin/activate
# python -c "import cv2; print('cv2', cv2.__version__)"
export ZARR_PATH="$SLURM_TMPDIR/replay.zarr"

# pip check || { echo "Dependency problems"; exit 1; }
pip check || echo "WARN: pip check reported issues"

# torch / CUDA sanity -> a CPU fallback here means a 48h job trains at ~0 throughput
echo "=== torch CUDA check ==="
python3 -c "import sys, torch; print('python:', sys.version.split()[0]); print('torch:', torch.__version__); print('torch.version.cuda:', torch.version.cuda); print('cuda.is_available:', torch.cuda.is_available()); print('cuda.device_count:', torch.cuda.device_count())"
echo "======================="

# create output directories
# RUN_DIR="$PKG_DIR/logs/diffusion_policy"
# CKPT_DIR="$PKG_DIR/checkpoints/diffusion_policy"
RUN_DIR="$SCRATCH/runs_diffusion_policy"
CKPT_DIR="$SCRATCH/checkpoints_diffusion_policy"

mkdir -p "$RUN_DIR" "$CKPT_DIR"

# for imports (DP training.py imports trajectory_planner.* for the segmented map helpers
# and BoxPoseMixerEncoder, so the repo root needs to be on PYTHONPATH alongside PKG_DIR)
export PYTHONPATH="$REPO_ROOT:$PKG_DIR:$PYTHONPATH"

TRAIN_SCRIPT="$PKG_DIR/training.py"
ENV_CFG="$REPO_ROOT/envs_training/training_offline_methods/config.yaml"

# checks
ls -l "$TRAIN_SCRIPT" || { echo "Missing training.py"; exit 1; }
ls -ld "$ZARR_PATH" || { echo "Missing Zarr at $ZARR_PATH"; exit 1; }
ls -l "$ENV_CFG" || { echo "Missing env config at $ENV_CFG"; exit 1; }

# launch training
# ! k_nearest and epochs match trajectory_planner (5 / 1000). DP's argparse defaults are
# 3 / 500, which would give the baseline less conditioning and half the training budget
srun python3 -u "$TRAIN_SCRIPT" \
    --zarr_path "$ZARR_PATH" \
    --env_config_path "$ENV_CFG" \
    --log_dir "$RUN_DIR" \
    --ckpt_dir "$CKPT_DIR" \
    --train_DDP \
    --no_image_obs \
    --pin_memory \
    --k_nearest 5 \
    --epochs 1000

echo "Done"
