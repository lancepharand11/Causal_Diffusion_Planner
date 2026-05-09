#!/bin/bash
# For training CompDiffuser on the killarney cluster
#SBATCH --job-name=compdiffuser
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

REPO_ROOT="$SLURM_SUBMIT_DIR"  # project root (submit from Causal_Diffusion_Planner/)
PKG_DIR="$SLURM_SUBMIT_DIR"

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
pip install --no-index -r trajectory_planner/requirements.txt
# pip install --no-index --force-reinstall "setuptools<82"

# transfer data to the compute node's local storage, recommended from alliance docs
DATA_SRC="/home/lancep11/projects/aip-sl2smith/lancep11/Causal_Diffusion_Planner/data/training_episodes/combined_mark_390_418_427.zarr"
DATA_DST="$SLURM_TMPDIR/replay.zarr"
rsync -a "$DATA_SRC/" "$DATA_DST/"
EOF

# activate only on main node, from alliance docs
source $SLURM_TMPDIR/env/bin/activate
export ZARR_PATH="$SLURM_TMPDIR/replay.zarr"

pip check || echo "WARN: pip check reported issues"

# CompDiffuser run output dirs (separate from the trajectory_planner ones)
RUN_DIR="$PKG_DIR/baselines/CompDiffuser/runs_compdiffuser"
CKPT_DIR="$PKG_DIR/baselines/CompDiffuser/checkpoints_compdiffuser"

mkdir -p "$RUN_DIR" "$CKPT_DIR"

# for imports
export PYTHONPATH="$REPO_ROOT:$PYTHONPATH"

# ! IMP: Use the train script of the correct policy to be trained
TRAIN_SCRIPT="$PKG_DIR/baselines/CompDiffuser/train_planner.py"

# checks
ls -l "$TRAIN_SCRIPT" || { echo "Missing train_planner.py"; exit 1; }
ls -ld "$ZARR_PATH" || { echo "Missing Zarr at $ZARR_PATH"; exit 1; }

# launch training
srun python3 -u "$TRAIN_SCRIPT" \
    --zarr_path "$ZARR_PATH" \
    --train_DDP \
    --log_dir "$RUN_DIR" \
    --ckpt_dir "$CKPT_DIR"

echo "Done"
