#!/bin/bash
#SBATCH --job-name=exp_plan_spread_int
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=18:00:00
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

# LKH for TSP assignment -> the experiment runs --assignment tsp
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

# headless node -> no SDL display. --render is NEVER passed below, this is just
# so the pygame import in the env module can't try to open one.
export SDL_VIDEODRIVER=dummy

# ! update this
CKPT="multi_box_planner_ckpts/20260512-1130_4_ddim_int_seq/epoch_0080.pt"

TOLERANCES=(0.02)

N_EPISODES=50
N_SAMPLES=50
SEED=42

ENVS=(
    "pallet_staging"
)

DRIVER="guided"

EVAL_ROOT="$SCRATCH/eval/plan_spread/interleave/${SLURM_JOB_ID}"

[ -z "$CKPT" ] && { echo "Set CKPT in the script (TODO/IMP)"; exit 1; }
ls -l "$CKPT" || { echo "Missing ckpt: $CKPT"; exit 1; }

for env_name in "${ENVS[@]}"; do
    out_dir="$EVAL_ROOT/${env_name}/${DRIVER}_driver"
    mkdir -p "$out_dir"
    for tol in "${TOLERANCES[@]}"; do
        echo "=== env=$env_name driver=$DRIVER tol=$tol ==="
        python3 -u envs_test/exp_repeated_states.py \
            --model_family interleave \
            --ckpt_path "$CKPT" \
            --trained_ddp \
            --env "$env_name" \
            --driver "$DRIVER" \
            --n_episodes "$N_EPISODES" \
            --n_samples "$N_SAMPLES" \
            --goal_tolerance "$tol" \
            --seed "$SEED" \
            --assignment tsp \
            --out_dir "$out_dir" \
            || echo "WARN: env=$env_name driver=$DRIVER tol=$tol failed; continuing"
    done
done

echo "Done. Plan-spread outputs under: $EVAL_ROOT"
