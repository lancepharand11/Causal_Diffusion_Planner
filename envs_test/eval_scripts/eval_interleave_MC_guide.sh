#!/bin/bash
#SBATCH --job-name=eval_interleave_MC_guide
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
# one array task per seed -> 300 episodes each (3 envs x 2 tols x 50 ep)
#SBATCH --array=0-2
#SBATCH --time=48:00:00
#SBATCH --mail-user=l2pharan@uwaterloo.ca
#SBATCH --mail-type=ALL

echo "Running on host" $(hostname)
echo "Job ID: ${SLURM_JOB_ID}"
echo "Submit dir: ${SLURM_SUBMIT_DIR}"

# dump GPU state -> catches "CUDA initialization: NVIDIA driver too old"
# silently falling back to CPU (which drops diffusion sampling to ~1 plan / many min)
echo "=== nvidia-smi ==="
nvidia-smi || echo "nvidia-smi not available / no GPU visible"
echo "=================="

REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"

# NOTE: gcc/opencv force python/3.10 -> python/3.11 (the CC ML wheelhouse,
# including pymunk 6.11.1, torch, etc., is built for 3.11; the 3.10 wheelhouse
# is missing most of what we need). So we accept the swap and pin torch below
# to a wheel built against CUDA <= 12.8 (driver 570.148 max).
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
# spfa builds in-place which writes into the shared source tree. A stale
# build/ from a prior python version (e.g. 3.10 -> 3.11) makes bdist_wheel
# fail with "[Errno 17] File exists: .../spfa-0.0.1.dist-info". Copy to
# $SLURM_TMPDIR per-job so builds are isolated and stale artifacts can't bleed
# across runs (also parallel-safe vs multiple jobs racing on $REPO_ROOT/spfa).
cp -r "$REPO_ROOT/spfa" "$SLURM_TMPDIR/spfa_src"
rm -rf "$SLURM_TMPDIR/spfa_src/build" "$SLURM_TMPDIR/spfa_src/spfa.egg-info" "$SLURM_TMPDIR/spfa_src"/*.so
pip install --no-deps "$SLURM_TMPDIR/spfa_src"
pip check || echo "WARN: pip check reported issues"

# torch / CUDA sanity -> driver 570.148 supports up to CUDA 12.8.
# If torch.version.cuda > 12.8, the wheel was built for a newer driver and
# falls back to CPU (massively slows diffusion sampling -> looks like a hang).
echo "=== torch CUDA check ==="
python3 -c "import sys, torch; print('python:', sys.version.split()[0]); print('torch:', torch.__version__); print('torch.version.cuda:', torch.version.cuda); print('cuda.is_available:', torch.cuda.is_available()); print('cuda.device_count:', torch.cuda.device_count())"
echo "======================="

export PYTHONPATH="$REPO_ROOT:$PYTHONPATH"

# ! update this.
# ! IMP: interleave_MC_guide pins the object EVALUATION timestep away from the robot's,
#   which is an independent-timestep query of phase B -> the ckpt MUST be trained with
#   indep_phase_t=True. A tied-timestep ckpt only warns, then runs off-distribution.
CKPT="multi_box_planner_ckpts/indep_t_v_pred_no_gate/epoch_0050.pt"

TOLERANCES=(0.04 0.02)

N_EPISODES=50
SEEDS=(42 1000 2000)

T_EVAL_FRAC=0.4
# K: re-noised object evaluations per guided step (one batched phase B pass of K rows)
N_COST_SAMPLES=8
# Boltzmann temperature, 'adaptive' mode -> scale-free. tune on the printed ESS/spread
BOLTZMANN_LAMBDA=1.0

# ! no --plan_batch_size here: best_of_n and apply_guidance are mutually exclusive in
#   this planner (it raises), and K above is the guidance ensemble, a different axis
#   from the risk-aware best-of-N in interleave

ENV_SCRIPTS=(
    "envs_test/cluster_delivery_env.py"
    "envs_test/pallet_staging_env.py"
    "envs_test/U_shape_env.py"
)

# ENV_SCRIPTS=(
#     "envs_test/training_dist_1_env.py"
#     "envs_test/training_dist_2_env.py"
#     "envs_test/training_dist_3_env.py"
# )


[ -z "$CKPT" ] && { echo "Set CKPT in the script (TODO/IMP)"; exit 1; }
ls -l "$CKPT" || { echo "Missing ckpt: $CKPT"; exit 1; }


# parallel jobs over the seeds
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
seed="${SEEDS[$TASK_ID]}"
[ -z "$seed" ] && { echo "No seed at array index $TASK_ID (SEEDS has ${#SEEDS[@]})"; exit 1; }
echo "Array task $TASK_ID -> seed $seed, obj_eval_t_frac $T_EVAL_FRAC"

# ! group the tasks under the PARENT array id, not the per-task job id, so all 3
# seeds land under one run. falls back to SLURM_JOB_ID when run outside an array
RUN_ID="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"
# frac in the path so submissions at different t_eval stay separable
EVAL_ROOT="$SCRATCH/eval/interleave_MC_guide/${RUN_ID}_seed${seed}_tfrac${T_EVAL_FRAC}"

for env_script in "${ENV_SCRIPTS[@]}"; do
    env_name=$(basename "$env_script" .py)
    out_dir="$EVAL_ROOT/${env_name}"
    mkdir -p "$out_dir"
    for tol in "${TOLERANCES[@]}"; do
        echo "=== seed=$seed env=$env_name tol=$tol t_frac=$T_EVAL_FRAC K=$N_COST_SAMPLES ==="
        python3 -u "$env_script" \
            --model_type interleave_MC_guide \
            --ckpt_path "$CKPT" \
            --trained_ddp \
            --apply_guidance \
            --guidance_method dps \
            --n_cost_samples "$N_COST_SAMPLES" \
            --obj_eval_t_frac "$T_EVAL_FRAC" \
            --boltzmann_lambda "$BOLTZMANN_LAMBDA" \
            --n_episodes "$N_EPISODES" \
            --goal_tolerance "$tol" \
            --seed "$seed" \
            --assignment tsp \
            --eval_out_dir "$out_dir" \
            --deterministic \
            || echo "WARN: seed=$seed env=$env_name tol=$tol t_frac=$T_EVAL_FRAC failed; continuing"
    done
done

echo "Done. Eval outputs under: $EVAL_ROOT"
