#!/bin/bash
#SBATCH --job-name=eval_cem
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --mail-user=l2pharan@uwaterloo.ca
#SBATCH --mail-type=ALL


echo "Running on host" $(hostname)
echo "Job ID: ${SLURM_JOB_ID}"
echo "Submit dir: ${SLURM_SUBMIT_DIR}"

REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"

# NOTE: gcc/opencv force python/3.10 -> python/3.11 (the CC ML wheelhouse,
# including pymunk 6.11.1, torch, etc., is built for 3.11; the 3.10 wheelhouse
# is missing most of what we need). So we accept the swap.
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

pip install --no-index "torch==2.6.0+computecanada" "torchvision==0.21.0+computecanada"
pip install --no-index -r trajectory_planner/requirements.txt
pip install --no-index --find-links="$HOME/wheels" lkh tsplib95
# ! spfa is REQUIRED for --cem_nav_mode guide -- the guide policy picks the target
# pose and SPFA routes to it around obstacles.
# spfa builds in-place which writes into the shared source tree. A stale
# build/ from a prior python version (e.g. 3.10 -> 3.11) makes bdist_wheel
# fail with "[Errno 17] File exists: .../spfa-0.0.1.dist-info". Copy to
# $SLURM_TMPDIR per-job so builds are isolated and stale artifacts can't bleed
# across runs (also parallel-safe vs multiple jobs racing on $REPO_ROOT/spfa).
cp -r "$REPO_ROOT/spfa" "$SLURM_TMPDIR/spfa_src"
rm -rf "$SLURM_TMPDIR/spfa_src/build" "$SLURM_TMPDIR/spfa_src/spfa.egg-info" "$SLURM_TMPDIR/spfa_src"/*.so
pip install --no-deps "$SLURM_TMPDIR/spfa_src"
pip check || echo "WARN: pip check reported issues"

echo "=== env check ==="
python3 -c "import sys, torch, pymunk, spfa; print('python:', sys.version.split()[0]); print('torch:', torch.__version__, '(CPU only, no GPU needed)'); print('pymunk:', pymunk.version); print('spfa: ok')"
echo "================="

export PYTHONPATH="$REPO_ROOT:$PYTHONPATH"

TOLERANCES=(0.04 0.02)
SEEDS=(42 1000 2000)

N_EPISODES=50

NAV_MODE=guide

# rollouts per plan = N_SAMPLES * N_ITERS
N_SAMPLES=64
N_ITERS=5
N_ELITE=6

# OLD: single EVAL_ROOT for all seeds; now set per-seed inside the loop below
# EVAL_ROOT="$SCRATCH/eval/cem/${NAV_MODE}/${SLURM_JOB_ID}"

ENV_SCRIPTS=(
    "envs_test/pallet_staging_env.py"
    "envs_test/cluster_delivery_env.py"
    "envs_test/U_shape_env.py"
)

for seed in "${SEEDS[@]}"; do
    EVAL_ROOT="$SCRATCH/eval/cem/${NAV_MODE}/${SLURM_JOB_ID}_seed${seed}"
    for env_script in "${ENV_SCRIPTS[@]}"; do
        env_name=$(basename "$env_script" .py)
        out_dir="$EVAL_ROOT/${env_name}"
        mkdir -p "$out_dir"
        for tol in "${TOLERANCES[@]}"; do
            echo "=== seed=$seed env=$env_name tol=$tol nav=$NAV_MODE N=$N_SAMPLES it=$N_ITERS ==="
            python3 -u "$env_script" \
                --model_type cem \
                --n_episodes "$N_EPISODES" \
                --goal_tolerance "$tol" \
                --assignment tsp \
                --cem_n_samples "$N_SAMPLES" \
                --cem_n_iters "$N_ITERS" \
                --cem_n_elite "$N_ELITE" \
                --cem_nav_mode "$NAV_MODE" \
                --seed "$seed" \
                --eval_out_dir "$out_dir" \
                || echo "WARN: seed=$seed env=$env_name tol=$tol failed; continuing"
        done
    done
done

echo "Done. Eval outputs under: $SCRATCH/eval/cem/${NAV_MODE}/${SLURM_JOB_ID}_seed*"
