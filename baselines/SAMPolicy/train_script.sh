#!/bin/bash
# SAM baseline training on the killarney cluster
#SBATCH --job-name=sam_baseline
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --mail-user=l2pharan@uwaterloo.ca
#SBATCH --mail-type=ALL


echo "Running on host" $(hostname)
echo "Job ID: ${SLURM_JOB_ID}"
echo "Submit dir: ${SLURM_SUBMIT_DIR}"

REPO_ROOT="$SLURM_SUBMIT_DIR"   # submit from project root
cd $SLURM_SUBMIT_DIR

# ! Don't purge on killarney
# module purge
module load python/3.10
module load gcc opencv

export LKH_DIR="$HOME/projects/aip-sl2smith/lancep11/Causal_Diffusion_Planner/LKH-3.0.6"
export PATH="$LKH_DIR:$PATH"
command -v LKH >/dev/null || { echo "LKH not on PATH (looked in $LKH_DIR)"; ls -la "$LKH_DIR" 2>&1; exit 1; }
echo "LKH found at: $(command -v LKH)"

# create the virtual env on the compute node
# from: https://docs.alliancecan.ca/wiki/Python#Installing_packages
virtualenv --no-download "$SLURM_TMPDIR/env"
source "$SLURM_TMPDIR/env/bin/activate"

pip install --no-index --upgrade pip
pip install --no-index "setuptools<82"
pip install --no-index --find-links="$HOME/wheels" -r baselines/SAMPolicy/requirements.txt
pip install --no-index --find-links="$HOME/wheels" lkh tsplib95

pip install --no-deps "$REPO_ROOT/spfa"   # local source install, bypasses the index

pip check || echo "WARN: pip check reported issues"

# # output dirs
# SAM_DIR="$REPO_ROOT/baselines/SAMPolicy"
# mkdir -p "$SAM_DIR/checkpoint/${SLURM_JOB_ID}"
# mkdir -p "$SAM_DIR/output_logs"
# mkdir -p "$SAM_DIR/models"
SAM_DIR="$REPO_ROOT/baselines/SAMPolicy"           # code path (read-only, /project OK)
SAM_OUT="$SCRATCH/runs/sam/${SLURM_JOB_ID}"        # everything writable goes here
mkdir -p "$SAM_OUT/checkpoint" "$SAM_OUT/output_logs" "$SAM_OUT/models"


# imports
export PYTHONPATH="$REPO_ROOT:$PYTHONPATH"

TRAIN_SCRIPT="$SAM_DIR/train.py"
ls -l "$TRAIN_SCRIPT" || { echo "Missing $TRAIN_SCRIPT"; exit 1; }

# launch training
python3 -u "$TRAIN_SCRIPT" \
    --job_id "${SLURM_JOB_ID}" \
    --out_dir "$SAM_OUT"

echo "Done"
