#!/bin/bash
#SBATCH --job-name=eval_pusht_interleave
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --mail-user=l2pharan@uwaterloo.ca
#SBATCH --mail-type=ALL

echo "Running on host" $(hostname)
echo "Job ID: ${SLURM_JOB_ID}"
echo "Submit dir: ${SLURM_SUBMIT_DIR}"

# dump GPU state -> catches "CUDA initialization: NVIDIA driver too old" silently
# falling back to CPU (which drops diffusion sampling to ~1 plan / many min)
echo "=== nvidia-smi ==="
nvidia-smi || echo "nvidia-smi not available / no GPU visible"
echo "=================="

REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"

# ! Don't purge on killarney
module load python/3.10
module load gcc opencv

virtualenv --no-download "$SLURM_TMPDIR/env"
source "$SLURM_TMPDIR/env/bin/activate"
pip install --no-index --upgrade pip
pip install --no-index "setuptools<82"

# Pin torch BEFORE requirements.txt -> it leaves torch unpinned so pip would otherwise
# grab a CUDA 13.x wheel (needs driver 580+). 2.6 is built against CUDA <= 12.6
pip install --no-index "torch==2.6.0+computecanada" "torchvision==0.21.0+computecanada"
pip install --no-index -r pusht/requirements.txt
pip install --no-index --no-deps --find-links="$HOME/wheels" gym-pusht
pip check || echo "WARN: pip check reported issues"

# torch / CUDA sanity -> driver 570.148 supports up to CUDA 12.8.
# If torch.version.cuda > 12.8 the wheel falls back to CPU and this looks like a hang.
echo "=== torch CUDA check ==="
python3 -c "import sys, torch; print('python:', sys.version.split()[0]); print('torch:', torch.__version__); print('torch.version.cuda:', torch.version.cuda); print('cuda.is_available:', torch.cuda.is_available()); print('cuda.device_count:', torch.cuda.device_count())"
python3 -c "import gymnasium, gym_pusht; print('gym_pusht OK')" || { echo "gym_pusht missing"; exit 1; }
echo "======================="

export PYTHONPATH="$REPO_ROOT:$PYTHONPATH"

PLANNER="interleave"

# ! update this
CKPT="pusht/pusht_diffusion/interleave/v_pred_gate/epoch_0089.pt"

# need this for the goal
NPZ_PATH="$REPO_ROOT/pusht/data/pusht_data.npz"

BATCH_SIZES=(1 8 16 32)
SEEDS=(42 1000 2000)
N_EPISODES=25

# current default is 100 DDIM
DDIM_STEPS=50

[ -z "$CKPT" ] && { echo "Set CKPT in the script (TODO/IMP)"; exit 1; }
ls -l "$CKPT" || { echo "Missing ckpt: $CKPT"; exit 1; }
ls -l "$NPZ_PATH" || { echo "Missing pusht data at $NPZ_PATH"; exit 1; }


EVAL_ROOT="$SCRATCH/eval/pusht/${PLANNER}/ddim${DDIM_STEPS}/${SLURM_JOB_ID}"

for b in "${BATCH_SIZES[@]}"; do
    out_dir="$EVAL_ROOT/b${b}"
    mkdir -p "$out_dir"
    for seed in "${SEEDS[@]}"; do
        echo "=== planner=$PLANNER batch_size=$b seed=$seed ddim_steps=$DDIM_STEPS ==="
        python3 -u -m pusht.eval_env \
            --planner_type "$PLANNER" \
            --ckpt_path "$CKPT" \
            --npz_path "$NPZ_PATH" \
            --trained_DDP true \
            --num_inference_steps "$DDIM_STEPS" \
            --batch_size "$b" \
            --num_episodes "$N_EPISODES" \
            --seed "$seed" \
            --deterministic true \
            --out_dir "$out_dir" \
            || echo "WARN: batch_size=$b seed=$seed failed; continuing"
    done
done

# stats are offline: python -m pusht.eval.post_process <EVAL_ROOT>
echo "Done. Eval outputs under: $EVAL_ROOT"
