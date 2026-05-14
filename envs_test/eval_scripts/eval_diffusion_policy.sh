#!/bin/bash
# Eval Diffusion Policy across (env x tolerance) on killarney.
#SBATCH --job-name=eval_dp
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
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
# lkh / tsplib95 are not in trajectory_planner/requirements.txt -> needed by
# tsp_planner.solve_tsp for the --assignment tsp path
pip install --no-index --find-links="$HOME/wheels" lkh tsplib95
pip install --no-deps "$REPO_ROOT/spfa"
pip check || echo "WARN: pip check reported issues"

export PYTHONPATH="$REPO_ROOT:$PYTHONPATH"

# ===== fill these in =====
# TODO/IMP: path to the Diffusion Policy checkpoint (.pt). e.g.:
#   baselines/DiffusionPolicy/checkpoints/20260513-1106/epoch_0040.pt
CKPT=""
# TODO/IMP: 4 equally-spaced tolerance values (min..max, meters)
TOLERANCES=(0.01 0.02 0.03 0.04)
# =========================

N_EPISODES=75
SEED=42

EVAL_ROOT="$SCRATCH/eval/diffusion_policy/${SLURM_JOB_ID}"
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
            --model_type "Diffusion Policy" \
            --ckpt_path "$CKPT" \
            --trained_ddp \
            --n_episodes "$N_EPISODES" \
            --goal_tolerance "$tol" \
            --seed "$SEED" \
            --assignment tsp \
            --eval_out_dir "$out_dir" \
            || echo "WARN: env=$env_name tol=$tol failed; continuing"
    done
done

echo "Done. Eval outputs under: $EVAL_ROOT"
