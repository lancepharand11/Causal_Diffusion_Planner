#!/bin/bash
#SBATCH --job-name=eval_compdiff
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=48:00:00
#SBATCH --mail-user=l2pharan@uwaterloo.ca
#SBATCH --mail-type=ALL

echo "Running on host" $(hostname)
echo "Job ID: ${SLURM_JOB_ID}"
echo "Submit dir: ${SLURM_SUBMIT_DIR}"

REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"

module load python/3.10
module load gcc opencv

# LKH for TSP assignment
export LKH_DIR="$HOME/projects/aip-sl2smith/lancep11/Causal_Diffusion_Planner/LKH-3.0.6"
export PATH="$LKH_DIR:$PATH"
command -v LKH >/dev/null || { echo "LKH not on PATH (looked in $LKH_DIR)"; exit 1; }

virtualenv --no-download "$SLURM_TMPDIR/env"
source "$SLURM_TMPDIR/env/bin/activate"
pip install --no-index --upgrade pip
pip install --no-index "setuptools<82"
pip install --no-index -r trajectory_planner/requirements.txt
pip install --no-index --find-links="$HOME/wheels" lkh tsplib95
pip install --no-deps "$REPO_ROOT/spfa"
pip check || echo "WARN: pip check reported issues"

export PYTHONPATH="$REPO_ROOT:$PYTHONPATH"

# ! update this
CKPT="baselines/CompDiffuser/checkpoints_compdiffuser/20260513-2241_horizon16_ho4/epoch_0130.pt"

TOLERANCES=(0.01 0.02 0.03 0.04)

# CompDiffuser sampling knobs (from cluster_delivery_env.py example).
# Adjust if you have a better config for the deployed checkpoint.
N_COMP=2
B_S=40
TOP_N=10
PROBE_B_S=4
CFG_SCALE=2.0

N_EPISODES=75
SEED=42

EVAL_ROOT="$SCRATCH/eval/compdiff_hor16/${SLURM_JOB_ID}"
ENV_SCRIPTS=(
    "envs_test/cluster_delivery_env.py"
    "envs_test/pallet_staging_env.py"
    "envs_test/U_shape_env.py"
)

[ -z "$CKPT" ] && { echo "Set CKPT in the script (TODO/IMP)"; exit 1; }
ls -l "$CKPT" || { echo "Missing ckpt: $CKPT"; exit 1; }

for env_script in "${ENV_SCRIPTS[@]}"; do
    env_name=$(basename "$env_script" .py)
    out_dir="$EVAL_ROOT/${env_name}"
    mkdir -p "$out_dir"
    for tol in "${TOLERANCES[@]}"; do
        echo "=== env=$env_name tol=$tol ==="
        python3 -u "$env_script" \
            --model_type compdiffuser \
            --ckpt_path "$CKPT" \
            --trained_ddp \
            --n_episodes "$N_EPISODES" \
            --goal_tolerance "$tol" \
            --seed "$SEED" \
            --assignment tsp \
            --n_comp "$N_COMP" \
            --b_s "$B_S" \
            --top_n "$TOP_N" \
            --probe_b_s "$PROBE_B_S" \
            --cfg_scale "$CFG_SCALE" \
            --eval_out_dir "$out_dir" \
            || echo "WARN: env=$env_name tol=$tol failed; continuing"
    done
done

echo "Done. Eval outputs under: $EVAL_ROOT"
