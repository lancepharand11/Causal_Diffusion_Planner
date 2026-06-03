#!/bin/bash
#SBATCH --job-name=eval_compdiff
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=40:00:00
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
# Pre-install torch/torchvision BEFORE requirements.txt -> requirements.txt
# leaves them unpinned so pip would otherwise grab torch 2.12 (CUDA 13.x, needs
# driver 580+). Pin to 2.6 here -> built against CUDA <= 12.6, works on driver
# 570 (CUDA 12.8). Bump only after confirming the new wheel's CUDA tag is <= 12.8.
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

# ! update this
CKPT="baselines/CompDiffuser/checkpoints_compdiffuser/20260513-1136_horizon10_ho4/epoch_0130.pt"

TOLERANCES=(0.04 0.02)

# CompDiffuser sampling knobs (from cluster_delivery_env.py example).
# Adjust if you have a better config for the deployed checkpoint.
N_COMP=2
B_S=40
TOP_N=10
PROBE_B_S=4
CFG_SCALE=2.0

N_EPISODES=50
SEED=42

EVAL_ROOT="$SCRATCH/eval/compdiff_hor10/${SLURM_JOB_ID}"
# OLD: 3 hand-designed fixed-layout test envs -> swapped for the 3 envs whose
# goal layouts are sampled from BoxPushTrainingEnv (collector.py distribution).
# ENV_SCRIPTS=(
#     "envs_test/cluster_delivery_env.py"
#     "envs_test/pallet_staging_env.py"
#     "envs_test/U_shape_env.py"
# )
# OLD: started as envs 1-3 (mixed cluster/singleton) -> narrowed to env 4 only
# (single all-singleton sample) -> now envs 4, 5, 6 (all-singleton variants
# spanning loose/tight spacing, w/ and w/o central obstacle).
# ENV_SCRIPTS=(
#     "envs_test/training_dist_1_env.py"
#     "envs_test/training_dist_3_env.py"
#     "envs_test/training_dist_3_env.py"
# )

# OLD: envs 4, 5, 6 (all-singleton variants) -> swapped for env 7 only
# (loosest in-distribution layout, high-success reference for results table).
# ENV_SCRIPTS=(
#     "envs_test/training_dist_4_env.py"
#     "envs_test/training_dist_5_env.py"
#     "envs_test/training_dist_2_env.py"
# )
ENV_SCRIPTS=(
    "envs_test/training_dist_3_env.py"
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
            --assignment greedy \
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
