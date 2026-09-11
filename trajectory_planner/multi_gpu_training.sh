#!/bin/bash
# For training on the killarney cluster
#SBATCH --job-name=causal_diffusion_planner
#SBATCH --nodes=1
#SBATCH --tasks-per-node=2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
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

# dump GPU state -> catches "CUDA initialization: NVIDIA driver too old"
# silently falling back to CPU (catastrophic for a multi-GPU DDP training job
# that would burn 48h of allocation getting <1% throughput).
echo "=== nvidia-smi ==="
nvidia-smi || echo "nvidia-smi not available / no GPU visible"
echo "=================="

REPO_ROOT="$SLURM_SUBMIT_DIR"  # project root (submit from Temporal_diffusion/)
PKG_DIR="$SLURM_SUBMIT_DIR"

cd $SLURM_SUBMIT_DIR

# ! Don't purge on killarney
# module purge
# NOTE: gcc/opencv force python/3.10 -> python/3.11 (the CC ML wheelhouse,
# including pymunk 6.11.1, torch, etc., is built for 3.11; the 3.10 wheelhouse
# is missing most of what we need). So we accept the swap and pin torch in the
# heredoc below to a wheel built against CUDA <= 12.8 (driver 570.148 max).
module load python/3.10
module load gcc opencv

# create the virtual env on each node
# from: https://docs.alliancecan.ca/wiki/Python#Installing_packages
srun --ntasks=$SLURM_NNODES --tasks-per-node=1 bash << 'EOF'
virtualenv --no-download "$SLURM_TMPDIR/env"
source "$SLURM_TMPDIR/env/bin/activate"

pip install --no-index --upgrade pip
pip install --no-index "setuptools<82"
# Pre-install torch/torchvision BEFORE requirements.txt -> requirements.txt
# leaves them unpinned so pip would otherwise grab torch 2.12 (CUDA 13.x, needs
# driver 580+). Pin to 2.6 here -> built against CUDA <= 12.6, works on driver
# 570 (CUDA 12.8). Bump only after confirming the new wheel's CUDA tag is <= 12.8.
pip install --no-index "torch==2.6.0+computecanada" "torchvision==0.21.0+computecanada"
pip install --no-index -r trajectory_planner/requirements.txt
# pip install --no-index --force-reinstall "setuptools<82"

# transfer data to the compute node's local storage, recommended from alliance docs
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

# torch / CUDA sanity -> driver 570.148 supports up to CUDA 12.8.
# If torch.version.cuda > 12.8, the wheel was built for a newer driver and
# falls back to CPU (would silently waste the 2-GPU allocation).
echo "=== torch CUDA check ==="
python3 -c "import sys, torch; print('python:', sys.version.split()[0]); print('torch:', torch.__version__); print('torch.version.cuda:', torch.version.cuda); print('cuda.is_available:', torch.cuda.is_available()); print('cuda.device_count:', torch.cuda.device_count())"
echo "======================="

# create output directories 
# RUN_DIR="$PKG_DIR/trajectory_planner/runs_temporal_diff_planner"
# CKPT_DIR="$PKG_DIR/trajectory_planner/checkpoints_temporal_diff_planner"
RUN_DIR="$SCRATCH/runs/causal_diffusion"
CKPT_DIR="$SCRATCH/checkpoints/causal_diffusion"

mkdir -p "$RUN_DIR" "$CKPT_DIR"

# for imports
export PYTHONPATH="$REPO_ROOT:$PYTHONPATH"

# ! IMP: Use the train script of the correct policy to be trained
TRAIN_SCRIPT="$PKG_DIR/trajectory_planner/training_two_phase_diffusion.py"
# TRAIN_SCRIPT="$PKG_DIR/trajectory_planner/training_joint_diffusion.py"


# checks
ls -l "$TRAIN_SCRIPT" || { echo "Missing training.py"; exit 1; }
ls -ld "$ZARR_PATH" || { echo "Missing Zarr at $ZARR_PATH"; exit 1; }

# ! NOTE: need to include --interleaved \
# launch training
srun python3 -u "$TRAIN_SCRIPT" \
    --interleaved \
    --zarr_path "$ZARR_PATH" \
    --log_dir "$RUN_DIR" \
    --ckpt_dir "$CKPT_DIR" \
    --train_DDP

echo "Done"
