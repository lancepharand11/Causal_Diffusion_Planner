#!/bin/bash
# For training the pusht planners on the killarney cluster
#SBATCH --job-name=pusht_planner
#SBATCH --nodes=1
#SBATCH --tasks-per-node=2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=30:00:00
#SBATCH --mail-user=l2pharan@uwaterloo.ca
#SBATCH --mail-type=ALL

# from: https://github.com/PrincetonUniversity/multi_gpu_training/tree/main/02_pytorch_ddp
# the 3 variables below are used to create the DDP process group
# NOTE: 3rd var MASTER_PORT was just set as a random number in the training.py script
export WORLD_SIZE=$(($SLURM_NNODES * $SLURM_NTASKS_PER_NODE))
echo "WORLD_SIZE="$WORLD_SIZE

export MASTER_ADDR=$(hostname)
echo "MASTER_ADDR="$MASTER_ADDR

# which gpu node was used
echo "Running on host" $(hostname)
echo "Job ID: ${SLURM_JOB_ID}"
echo "Submit dir: ${SLURM_SUBMIT_DIR}"

# dump GPU state -> catches "CUDA initialization: NVIDIA driver too old"
# silently falling back to CPU
echo "=== nvidia-smi ==="
nvidia-smi || echo "nvidia-smi not available / no GPU visible"
echo "=================="

REPO_ROOT="$SLURM_SUBMIT_DIR"  # project root (submit from Causal_Diffusion_Planner/)
PKG_DIR="$SLURM_SUBMIT_DIR"

# ! which planner to train -> interleave or joint
PLANNER="interleave"

cd $SLURM_SUBMIT_DIR

# ! Don't purge on killarney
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
# leaves them unpinned so pip would otherwise grab a CUDA 13.x wheel (needs
# driver 580+). Pin to 2.6 -> built against CUDA <= 12.6, works on driver 570.
pip install --no-index "torch==2.6.0+computecanada" "torchvision==0.21.0+computecanada"

# ! everything in here is in the CC wheelhouse -> plain --no-index, no $HOME/wheels.
# lerobot + gym_pusht are deliberately NOT dependencies of the training path: they
# only build the npz (pusht/dump_pusht_data.py), which is run locally
pip install --no-index -r pusht/requirements.txt

EOF

# activate only on main node, from alliance docs
source $SLURM_TMPDIR/env/bin/activate

# ! lives in the repo (2 MB, read once at startup) -> no point staging it to $SLURM_TMPDIR.
# Regenerate with: python -m pusht.dump_pusht_data --out pusht/data/pusht_data.npz
NPZ_PATH="$REPO_ROOT/pusht/data/pusht_data.npz"

pip check || echo "WARN: pip check reported issues"

# torch / CUDA sanity -> driver 570.148 supports up to CUDA 12.8.
echo "=== torch CUDA check ==="
python3 -c "import sys, torch; print('python:', sys.version.split()[0]); print('torch:', torch.__version__); print('torch.version.cuda:', torch.version.cuda); print('cuda.is_available:', torch.cuda.is_available()); print('cuda.device_count:', torch.cuda.device_count())"
echo "======================="

# create output directories
RUN_DIR="$SCRATCH/runs/pusht_diffusion/$PLANNER"
CKPT_DIR="$SCRATCH/checkpoints/pusht_diffusion/$PLANNER"

mkdir -p "$RUN_DIR" "$CKPT_DIR"

# for imports
export PYTHONPATH="$REPO_ROOT:$PYTHONPATH"

TRAIN_SCRIPT="$PKG_DIR/pusht/train_pusht_diff.py"

# checks
ls -l "$TRAIN_SCRIPT" || { echo "Missing train_pusht_diff.py"; exit 1; }
ls -l "$NPZ_PATH" || { echo "Missing pusht data at $NPZ_PATH"; exit 1; }

# launch training
srun python3 -u "$TRAIN_SCRIPT" \
    --planner "$PLANNER" \
    --npz_path "$NPZ_PATH" \
    --log_dir "$RUN_DIR" \
    --ckpt_dir "$CKPT_DIR" \
    --gate_robot_cond \
    --train_DDP

echo "Done"
