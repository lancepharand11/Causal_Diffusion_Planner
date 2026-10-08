# Causal Diffusion Planner

Code for **"Non-Prehensile Multi-Object Placement with Mobile Robots via Diffusion-Based Trajectory Planning"**, currently under review for **ICRA 2027**.

This repo trains and evaluates a diffusion-based trajectory planner for nonprehensile multi-box pushing with a mobile robot. It's composed of:

- A **TSP-based assignment** layer ([tsp_planner/](tsp_planner/)) that orders box-to-goal subtasks using the LKH solver.
- A **diffusion trajectory planner** ([trajectory_planner/](trajectory_planner/)) with overshoot-aware guidance for each push subtask.
- A suite of **mobile-robot pushing environments** ([envs_test/](envs_test/), [envs_training/](envs_training/)) for data collection and evaluation.
- **Baselines** ([baselines/](baselines/)): CompDiffuser, Diffusion Policy, and SAM (Spatial Action Maps).
    - NOTE: CompDiff and SAM were dropped from the main results table due to lack of success on this task


## Robot Demo Videos

[link to dropbox folder, includes both Causal w/ MC DPS and Diffusion Policy Demo (10x speed up on the edited videos)](https://www.dropbox.com/scl/fo/u7ozxmopjmk785rc9pb2i/AFc8tYMznBDi4fgUNvluT40?rlkey=6kzhqw54pwrkoyahsm3qom5eq&st=n4ahfn3j&dl=0)
- Our Causal Factorization w/ MC DPS guidance leads to quicker and more confident box placements by the robot. With Diffusion Policy, the robot takes longer to recognize that a box has been placed and when to retreat. Our guidance also leads to better pushing approaches by the robot.
- NOTE: There is no finetuning done to either of the deployed planners.


## Installation

The repo targets **Python 3.10+**. Works on linux and Mac confirmed, havent tested on windows.

### 1. Clone

```bash
git clone <repo-url> Causal_Diffusion_Planner
cd Causal_Diffusion_Planner
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip "setuptools<82"
```

### 3. Install Python dependencies

Install PyTorch first (pick the build that matches your CUDA driver — see [pytorch.org](https://pytorch.org/get-started/locally/)):

```bash
pip install torch torchvision
```

Then install the rest:

```bash
pip install -r requirements.txt
pip install -r trajectory_planner/requirements.txt
pip install -e .
```

### 4. Install the SPFA shortest-path module

```bash
git clone https://github.com/IvanIZ/spfa.git
cd spfa
pip install -e .
cd ..
```

### 5. Install the LKH TSP solver

The planner solves a TSP problem using the LKH solver. This requires the LKH solver to be installed on your computer. Follow the instructions here: https://pypi.org/project/lkh/

To test the planner, run:

```bash
python tsp_planner/test_planner.py
```


## Training

The diffusion planner is trained from teleop demonstrations stored as a Zarr dataset.

**Collect data** (manual teleop, arrow keys + Q/E):

```bash
python envs_training/training_offline_methods/collector.py
```

**Train the planner** (single GPU):

```bash
python trajectory_planner/training_two_phase_diffusion.py \
    --zarr_path /path/to/replay.zarr \
    --log_dir runs/ \
    --ckpt_dir checkpoints/
```

For multi-GPU DDP training on a SLURM cluster, see [trajectory_planner/multi_gpu_training.sh](trajectory_planner/multi_gpu_training.sh).


## Evaluation

Each evaluation environment is a standalone script under [envs_test/](envs_test/). The shell scripts under [envs_test/eval_scripts/](envs_test/eval_scripts/) show the full usage for each method (interleave, joint, CompDiffuser, Diffusion Policy, SAM). NOTE: interleave = Causal Factorization. A typical run:

```bash
python envs_test/training_dist_1_env.py \
    --model_type interleave \
    --ckpt_path /path/to/checkpoint.pt \
    --n_episodes 50 \
    --goal_tolerance 0.04 \
    --seed 42 \
    --assignment greedy \
    --eval_out_dir eval_results/
```


## Model weights 

[link to dropbox folder](https://www.dropbox.com/scl/fo/hwp6ucaujujjeqz0fept7/AEbWt3Nx-mUoEX3IWpRW-wQ?rlkey=ex5jbul8ikofde5kuwfofq2e1&st=ip6zxhai&dl=0)
this only includes the models with success in these tasks

## Raw experiment logs

[link to dropbox folder](https://www.dropbox.com/scl/fo/uaywbzqiwkr5k0fm5hbt2/ACL0HdrJ4SC9jhAuHUoeiUQ?rlkey=ihm0cjq13svrqfmoax4qrf8l4&st=ilk73hlv&dl=0)
this only includes the models with success in these tasks
